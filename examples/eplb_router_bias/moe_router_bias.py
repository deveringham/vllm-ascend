"""Inject a graded expert-load skew into a vllm-ascend server, for calibrating EPLB.

A constant offset is added to the router logits of chosen experts before top-k
selection, so those experts win more often by an amount set by the offset. The
router is otherwise untouched: routing still depends on the input, and every
expert keeps receiving tokens as long as the offset is moderate. Load is
measured at the experts, so the skew survives EPLB rearrangement (EPLB moves
experts between ranks; the same experts stay hot).

It is a vLLM general plugin. Install it next to vllm-ascend (``pip install -e
examples/eplb_router_bias``) and configure it with one environment variable,
set for the server process::

    MOE_ROUTER_BIAS = '{"experts": [0, 1], "offset": 1.0}'

Keys:

- ``experts``: logical expert ids to favour (required).
- ``offset``: logit offset added to those experts (required). ``0`` installs the
  plugin without changing routing, the control arm (see below).
- ``layers``: model layer indices (as in ``model.layers.<i>``) to bias; all MoE
  layers when omitted.
- ``report_steps``: every N forward passes, log per layer how many experts
  received tokens and the busiest-rank load over the mean rank load under
  contiguous placement (valid with EPLB off), counted on one process. The first
  window includes start-up warm-up passes; read the later ones. Counting adds a
  device op per layer per step and a host sync per window, so use it in a
  separate run to check a level, not in the runs whose latency you compare, and
  with ``enforce_eager`` so that it is not captured into a graph.

With the variable unset the plugin does nothing.

The wrapper itself costs a tensor add per MoE layer per step, so serve the
no-skew level with ``"offset": 0`` rather than without the plugin: otherwise the
comparison measures the skew and the instrument together.

The offset also shifts the top-k combine weights, so model outputs change, and
a strong offset changes them enough that some answers end early. Hold output
length fixed (``ignore_eos``) when comparing levels, or shorter answers will
look like a latency effect.

Requires vllm-ascend with ``AscendRoutedExperts`` (0.30 and later), where every
MoE layer selects experts through ``AscendRoutedExperts._select_experts``.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

ENV_VAR = "MOE_ROUTER_BIAS"
_SENTINEL = "_moe_router_bias"


@dataclass(frozen=True)
class Bias:
    experts: tuple[int, ...]
    offset: float
    layers: frozenset[int] | None = None
    report_steps: int = 0

    def applies_to(self, layer: int | None) -> bool:
        return self.layers is None or layer in self.layers


def parse(raw: str) -> Bias:
    """Decode and validate the environment variable's JSON value."""
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{ENV_VAR} is not valid JSON: {exc}") from None
    if not isinstance(value, dict):
        raise ValueError(f"{ENV_VAR} must be a JSON object, got {raw!r}")
    unknown = set(value) - {"experts", "offset", "layers", "report_steps"}
    if unknown:
        raise ValueError(f"{ENV_VAR}: unknown keys {sorted(unknown)}")
    experts = value.get("experts")
    if not isinstance(experts, list) or not experts or not all(isinstance(e, int) and e >= 0 for e in experts):
        raise ValueError(f"{ENV_VAR}: 'experts' must be a non-empty list of non-negative integers")
    offset = value.get("offset")
    if isinstance(offset, bool) or not isinstance(offset, (int, float)) or not math.isfinite(offset):
        raise ValueError(f"{ENV_VAR}: 'offset' must be a finite number")
    layers = value.get("layers")
    if layers is not None and (not isinstance(layers, list) or not all(isinstance(i, int) and i >= 0 for i in layers)):
        raise ValueError(f"{ENV_VAR}: 'layers' must be a list of non-negative integers")
    report_steps = value.get("report_steps", 0)
    if isinstance(report_steps, bool) or not isinstance(report_steps, int) or report_steps < 0:
        raise ValueError(f"{ENV_VAR}: 'report_steps' must be a non-negative integer")
    return Bias(
        experts=tuple(sorted(set(experts))),
        offset=float(offset),
        layers=frozenset(layers) if layers is not None else None,
        report_steps=report_steps,
    )


def layer_index(layer_name: str) -> int | None:
    """``"model.layers.3.mlp.experts"`` -> 3."""
    parts = (layer_name or "").split(".")
    for i, part in enumerate(parts[:-1]):
        if part == "layers" and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


class _Reporter:
    """Counts selected experts per layer and logs every ``steps`` forwards.

    A forward pass is recognised by the layer index not increasing, since layers run in
    order. Only one process counts: under expert parallelism every rank selects for the
    same tokens or its own share, and one rank's view is enough to read the skew.
    """

    def __init__(self, steps: int):
        self.steps = steps
        self.step = 0
        self.last_layer = -1
        self.counts: dict[int, object] = {}
        self.ranks: dict[int, int] = {}
        self.active: bool | None = None  # decided at the first forward, when distributed is up
        self.windows = 0

    def _decide(self) -> bool:
        import torch.distributed as dist

        return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0

    def observe(self, layer: int | None, topk_ids, n_experts: int, n_ranks: int) -> None:
        if self.active is None:
            self.active = self._decide()
        if not self.active or layer is None:
            return
        if layer <= self.last_layer:
            self.step += 1
            if self.step % self.steps == 0:
                self.windows += 1
                self._log()
                self.counts.clear()
        self.last_layer = layer
        import torch

        counts = torch.bincount(topk_ids.flatten().to(torch.int64), minlength=n_experts)[:n_experts]
        total = self.counts.get(layer)
        self.counts[layer] = counts if total is None else total + counts
        self.ranks[layer] = n_ranks

    def _log(self) -> None:
        logger = _logger()
        for layer in sorted(self.counts):
            counts = self.counts[layer].cpu().tolist()
            n_experts, n_ranks = len(counts), self.ranks[layer]
            live = sum(1 for c in counts if c)
            line = f"layer {layer}: {live}/{n_experts} experts received tokens"
            if n_ranks > 1 and n_experts % n_ranks == 0 and sum(counts):
                per_rank = n_experts // n_ranks
                loads = [sum(counts[r * per_rank : (r + 1) * per_rank]) for r in range(n_ranks)]
                line += f", busiest rank {max(loads) / (sum(loads) / n_ranks):.3f}x the mean (contiguous placement)"
            logger.warning("router bias report, window %d (%d forwards): %s", self.windows, self.steps, line)


def _logger():
    from vllm.logger import init_logger

    return init_logger("vllm.moe_router_bias")


def _wrap(method, bias: Bias):
    cache: dict = {}
    reporter = _Reporter(bias.report_steps) if bias.report_steps else None

    def select_experts(self, *args, **kwargs):
        logits = kwargs.get("router_logits")
        if logits is None:
            raise TypeError(
                "AscendRoutedExperts._select_experts was called without router_logits as a keyword; "
                "moe_router_bias does not match this vllm-ascend version"
            )
        layer = layer_index(getattr(self, "layer_name", ""))
        n_experts = logits.shape[-1]
        if bias.applies_to(layer):
            key = (logits.device, logits.dtype, n_experts)
            vector = cache.get(key)
            if vector is None:
                if max(bias.experts) >= n_experts:
                    raise ValueError(f"{ENV_VAR}: expert {max(bias.experts)} is out of range for {n_experts} experts")
                import torch

                values = [bias.offset if e in bias.experts else 0.0 for e in range(n_experts)]
                vector = cache[key] = torch.tensor(values, dtype=logits.dtype, device=logits.device)
            kwargs["router_logits"] = logits + vector
        out = method(self, *args, **kwargs)
        # The profiling pass routes randomly on purpose (enable_force_load_balance); not traffic.
        if reporter is not None and reporter.active is not False and not kwargs.get("enable_force_load_balance"):
            n_ranks = getattr(getattr(self, "moe_config", None), "ep_size", 1) or 1
            reporter.observe(layer, out[1], n_experts, n_ranks)
        return out

    select_experts.__wrapped__ = method
    setattr(select_experts, _SENTINEL, True)
    return select_experts


def register() -> None:
    """vLLM general-plugin entry point: patch expert selection if ``MOE_ROUTER_BIAS`` is set."""
    raw = os.environ.get(ENV_VAR)
    if not raw:
        return
    bias = parse(raw)
    try:
        from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
    except ImportError as exc:
        # Failing loudly: a calibration run that silently serves without the skew
        # would record every level as free.
        raise RuntimeError(f"{ENV_VAR} is set but vllm-ascend has no AscendRoutedExperts ({exc})") from exc
    method = AscendRoutedExperts._select_experts
    if getattr(method, _SENTINEL, False):
        return  # vLLM can load general plugins more than once per process
    AscendRoutedExperts._select_experts = _wrap(method, bias)
    where = "every MoE layer" if bias.layers is None else f"layers {sorted(bias.layers)}"
    _logger().warning(
        "moe_router_bias active (pid %d): offset %s on experts %s, %s",
        os.getpid(),
        bias.offset,
        list(bias.experts),
        where,
    )
