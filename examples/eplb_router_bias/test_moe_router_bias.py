"""Tests for the router-bias plugin. Run with ``pytest examples/eplb_router_bias``.

They need torch only: when vllm / vllm-ascend are not importable, stand-ins replace the
two modules the plugin touches. ``test_real_signature`` checks the real method whenever
vllm-ascend is installed.
"""

import importlib
import inspect
import logging
import sys
import types

import moe_router_bias as mrb
import pytest
import torch

E = 8  # experts in the fake MoE layer


class FakeRoutedExperts:
    """Mimics ``AscendRoutedExperts._select_experts``: top-2 over the logits it receives."""

    def __init__(self, layer_name="model.layers.3.mlp.experts", ep_size=4):
        self.layer_name = layer_name
        self.moe_config = types.SimpleNamespace(ep_size=ep_size)
        self.seen = None

    def _select_experts(self, hidden_states, router_logits, enable_force_load_balance, input_ids=None):
        self.seen = router_logits
        weights, ids = torch.topk(router_logits, 2, dim=-1)
        return weights, ids


@pytest.fixture
def plugin(monkeypatch):
    """The plugin module freshly imported, with FakeRoutedExperts as the patch target."""
    original = FakeRoutedExperts._select_experts
    routed = types.ModuleType("vllm_ascend.ops.fused_moe.routed_experts")
    routed.AscendRoutedExperts = FakeRoutedExperts
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.fused_moe.routed_experts", routed)
    try:
        importlib.import_module("vllm.logger")
    except ImportError:
        logger_mod = types.ModuleType("vllm.logger")
        logger_mod.init_logger = logging.getLogger
        monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
        monkeypatch.setitem(sys.modules, "vllm.logger", logger_mod)
    yield importlib.reload(mrb)
    FakeRoutedExperts._select_experts = original


def call(layer, logits, **kw):
    return layer._select_experts(hidden_states=None, router_logits=logits, enable_force_load_balance=False, **kw)


def test_parse_accepts_minimal_and_full():
    assert mrb.parse('{"experts": [1, 0, 1], "offset": 2}') == mrb.Bias(experts=(0, 1), offset=2.0)
    bias = mrb.parse('{"experts": [0], "offset": 0, "layers": [3], "report_steps": 5}')
    assert bias.layers == frozenset({3}) and bias.report_steps == 5 and bias.offset == 0.0


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        "[1, 2]",
        '{"offset": 1}',
        '{"experts": [], "offset": 1}',
        '{"experts": [-1], "offset": 1}',
        '{"experts": [0], "offset": "1"}',
        '{"experts": [0], "offset": true}',
        '{"experts": [0], "offset": NaN}',
        '{"experts": [0], "offset": 1, "layers": "3"}',
        '{"experts": [0], "offset": 1, "report_steps": -1}',
        '{"experts": [0], "offset": 1, "strength": 2}',
    ],
)
def test_parse_rejects(raw):
    with pytest.raises(ValueError):
        mrb.parse(raw)


def test_layer_index():
    assert mrb.layer_index("model.layers.12.mlp.experts") == 12
    assert mrb.layer_index("model.language_model.layers.0.block_sparse_moe") == 0
    assert mrb.layer_index("lm_head") is None
    assert mrb.layer_index("") is None


def test_unset_does_nothing(plugin, monkeypatch):
    monkeypatch.delenv(mrb.ENV_VAR, raising=False)
    before = FakeRoutedExperts._select_experts
    plugin.register()
    assert FakeRoutedExperts._select_experts is before


def test_offset_added_to_chosen_experts_only(plugin, monkeypatch):
    monkeypatch.setenv(mrb.ENV_VAR, '{"experts": [0, 5], "offset": 1.5}')
    plugin.register()
    layer = FakeRoutedExperts()
    logits = torch.zeros(4, E)
    call(layer, logits)
    expected = torch.zeros(E)
    expected[[0, 5]] = 1.5
    assert torch.equal(layer.seen, expected.expand(4, E))
    assert torch.equal(logits, torch.zeros(4, E)), "the caller's tensor must not be modified in place"


def test_offset_moves_selection(plugin, monkeypatch):
    monkeypatch.setenv(mrb.ENV_VAR, '{"experts": [6, 7], "offset": 10}')
    plugin.register()
    logits = torch.randn(64, E)
    _, ids = call(FakeRoutedExperts(), logits)
    assert set(ids.flatten().tolist()) == {6, 7}


def test_zero_offset_is_the_control(plugin, monkeypatch):
    monkeypatch.setenv(mrb.ENV_VAR, '{"experts": [0], "offset": 0}')
    plugin.register()
    assert getattr(FakeRoutedExperts._select_experts, mrb._SENTINEL)
    layer = FakeRoutedExperts()
    logits = torch.randn(4, E)
    call(layer, logits)
    assert torch.equal(layer.seen, logits)


def test_layers_restrict_the_bias(plugin, monkeypatch):
    monkeypatch.setenv(mrb.ENV_VAR, '{"experts": [0], "offset": 3, "layers": [3]}')
    plugin.register()
    hot, cold = FakeRoutedExperts("model.layers.3.mlp.experts"), FakeRoutedExperts("model.layers.4.mlp.experts")
    call(hot, torch.zeros(2, E))
    call(cold, torch.zeros(2, E))
    assert hot.seen[0, 0] == 3 and torch.equal(cold.seen, torch.zeros(2, E))


def test_register_twice_patches_once(plugin, monkeypatch):
    monkeypatch.setenv(mrb.ENV_VAR, '{"experts": [0], "offset": 1}')
    plugin.register()
    plugin.register()
    layer = FakeRoutedExperts()
    call(layer, torch.zeros(1, E))
    assert layer.seen[0, 0] == 1


def test_expert_out_of_range(plugin, monkeypatch):
    monkeypatch.setenv(mrb.ENV_VAR, f'{{"experts": [{E}], "offset": 1}}')
    plugin.register()
    with pytest.raises(ValueError, match="out of range"):
        call(FakeRoutedExperts(), torch.zeros(1, E))


def test_positional_logits_refused(plugin, monkeypatch):
    monkeypatch.setenv(mrb.ENV_VAR, '{"experts": [0], "offset": 1}')
    plugin.register()
    with pytest.raises(TypeError, match="router_logits"):
        FakeRoutedExperts()._select_experts(None, torch.zeros(1, E), False)


def test_report_windows(plugin, monkeypatch, caplog):
    monkeypatch.setenv(mrb.ENV_VAR, '{"experts": [0, 1], "offset": 100, "report_steps": 2}')
    plugin.register()
    layers = [FakeRoutedExperts(f"model.layers.{i}.mlp.experts", ep_size=4) for i in (1, 2)]
    caplog.set_level(logging.WARNING)
    for _ in range(3):  # three forwards: the first window closes when the third begins
        for layer in layers:
            call(layer, torch.zeros(10, E))
    # A profiling pass must not be counted.
    layers[0]._select_experts(hidden_states=None, router_logits=torch.zeros(10, E), enable_force_load_balance=True)
    reports = [r.getMessage() for r in caplog.records if "report" in r.getMessage()]
    assert len(reports) == 2, reports
    # Experts 0 and 1 take every token: rank 0 of 4 carries all the load, 4x the mean.
    assert all("2/8 experts received tokens" in r and "busiest rank 4.000x" in r for r in reports)
    assert "window 1 (2 forwards): layer 1" in reports[0]


def test_real_signature():
    """When vllm-ascend is installed, the method the plugin wraps still takes router_logits."""
    try:
        from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
    except Exception as exc:  # not installed, or no NPU stack in this environment
        pytest.skip(f"vllm-ascend not importable: {exc}")
    params = inspect.signature(AscendRoutedExperts._select_experts).parameters
    assert "router_logits" in params and "enable_force_load_balance" in params
