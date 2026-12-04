# Injecting expert-load skew to calibrate EPLB

To set STAIR's thresholds from what imbalance costs, you need to serve your
deployment at known, graded levels of expert-load skew. Natural traffic rarely
spans enough of a range. This vLLM general plugin adds a constant offset to the
router logits of experts you choose, before top-k selection, so those experts
win more often by an amount set by the offset.

- Routing still depends on the input, and every expert keeps receiving tokens
  as long as the offset is moderate.
- The skew is on experts, not ranks, so it survives EPLB rearrangement.

## Install

```bash
pip install -e examples/eplb_router_bias
```

vLLM loads the plugin in every engine and worker process. It does nothing
unless `MOE_ROUTER_BIAS` is set for the server.

## Configure

```bash
MOE_ROUTER_BIAS='{"experts": [0, 1], "offset": 1.0}' \
  vllm serve <model> --enable-expert-parallel ...
```

| Key | Required | Meaning |
| --- | --- | --- |
| `experts` | yes | Logical expert ids to favour. |
| `offset` | yes | Logit offset added to those experts. `0` installs the plugin without changing routing. |
| `layers` | no | Model layer indices (`model.layers.<i>`) to bias. All MoE layers when omitted. |
| `report_steps` | no | Every N forward passes, log per layer how many experts received tokens and the busiest rank's load over the mean rank load (contiguous placement, so EPLB off). |

## Measuring with it

- **Serve the no-skew level with `"offset": 0`, not without the plugin.** The
  wrapper adds a tensor add per MoE layer per step; leaving it out of one level
  measures the skew and the instrument together.
- **Hold output length fixed** (for example `ignore_eos` in the benchmark
  client). The offset shifts the top-k combine weights too, so outputs change,
  and a strong offset makes some answers end early. Shorter answers then look
  like a latency effect.
- **Check each level before measuring it**, in a separate short run with
  `report_steps` set and `--enforce-eager`. Every expert should still receive
  tokens; an offset that leaves only a few experts live changes the active
  expert count as well as the skew. Read the windows after the first, which
  includes start-up passes. Do not compare latency from a reporting run:
  counting adds work on every step.
- **Calibrate offsets per model.** The same offset produces different skew on
  different routers. Raise it in small steps and use the report to place the
  levels.
- Interleave levels and repeat each at least three times: the repeat-to-repeat
  spread is the noise floor the onset is read against.

## Scope

- Requires vllm-ascend with `AscendRoutedExperts` (0.30 or later): every MoE
  layer selects experts through `AscendRoutedExperts._select_experts`, which
  the plugin wraps. It refuses to start if that class is missing, so a
  calibration cannot silently run without the skew.
- Tested with the unit tests here against vllm-ascend 0.32.0rc1 and `main`.
  The same mechanism produced the skew in the STAIR measurements on 4x Ascend
  910B3 (Atlas A2) with Mixtral-8x7B and DeepSeek-V2-Lite.

```bash
pytest examples/eplb_router_bias
```
