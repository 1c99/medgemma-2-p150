# Performance: MedGemma 2 on Tenstorrent p150a

Speed of this port on one Tenstorrent p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16,
Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`). The model card (`tt-model.yaml`, `card.performance`) gives the
three headline rows; this page gives the full tables. File names on this page are relative to
[`packaging/evidence/p150/wavefive-r7-9700x/`](../packaging/evidence/p150/wavefive-r7-9700x/). The `fast` column is
from `serve/bench.fast.image_first_token.json` (vision tower, time to first token) and
`fast/decode_trace.medgemma2.bfp4-experts.*.json` (prefill: median of `prefill_seconds_warm`; decode: the
`text_question` trace).

## Precision profiles

The default profile is `accurate`.

- `fast`: the 128 experts of every layer (22.8B of the 25.8B parameters) in bfloat4_b; attention and dense MLP weights in bfloat8_b; router, LM head and embedding in bf16.
- `accurate`: every matmul weight (experts, attention, dense MLP) in bfloat8_b; router, LM head and embedding in bf16; the MoE prefill, the dense attention and shared-MLP matmuls, the one-token RMSNorms, the LM head and decode attention at HiFi4 with fp32 accumulation (`code/tt_medgemma2/tt/accurate.py`; upstream leaves those ops at their HiFi2 or 16-bit
  accumulation defaults, which `fast` keeps). The `accurate` speed column below was measured with this change
  (2026-12-18); the last section of this page compares it with the earlier settings.

## Speed on the p150a

Speed on the p150 (warm, batch 1, decode traced with one trace per request; medians, wall clock on the host
including reading the 262k logits back; no other job ran on the host or the card during these runs). The `accurate`
column is the 2026-12-18 measurement of the current `accurate` row (`accurate-fix-2026-12-18/`: `bench.*` and the
`text_question` decode trace); `fast`, which that change did not touch, is the earlier measurement.

| profile, batch 1 | fast (p150) | accurate (p150) |
| --- | --- | --- |
| Vision tower and its host inputs, one image of 10080 patches, Python API stage (ms) | 1250 | 1274 |
| Prefill, 36-token text prompt (ms) | 457 | 459 |
| Prefill, 1119-token VQA-RAD prompt with its image (ms) | 2330 | 2710 |
| Decode, one token (ms; tok/s) | 23.1; 43.3 | 24.2; 41.3 |
| Time to first token, Python `model(...)`, VQA-RAD sample (ms) | 3608 | 4015 |

Both profiles run the same bf16 vision tower (five calls each: 1248 to 1250 ms `fast`, 1271 to 1277 ms `accurate`,
measured on different days). Decode is 1.1 ms per token faster in `fast` (23.1 against 24.2 ms over 63 traced
steps). Before the 2026-12-18 `accurate` change the gap was 0.7 ms (23.1 against 23.8 ms), the experts in bfloat4_b
against bfloat8_b: the expert matmuls read half the bytes but take 4.3 of the 22.2 ms of device kernel time
(`perf/decode_device_ops.bfp4-experts.round3.json`: `step.kernel_ms` and its two `SparseMatmul` rows), so `fast`
mainly saves device DRAM.

## `accurate` row of 2026-12-18: measured cost

The `accurate` column above is the row of `c6bccda` (MoE prefill with fp32 accumulation, dense matmuls at HiFi4 +
fp32). It was measured against the earlier row in the same session, same N as the card
(`packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/`, earlier row under `old/`):

| row | earlier row | 2026-12-18 row |
|---|---|---|
| Decode, one token, traced, median of 63 steps (ms) | 24.01, 23.96 | 24.23, 24.12 |
| Prefill, 36-token text prompt (ms) | 458 | 459 |
| Prefill, 1119-token VQA-RAD prompt with its image, p50 of 5 (ms) | 2342 | 2710 |
| Time to first token, Python `model(...)`, VQA-RAD sample, p50 of 5 (ms) | 3640 | 4015 |

The long-prompt prefill cost (+16%) is the MoE prefill with fp32 accumulation. `fast` is unchanged.

