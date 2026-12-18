# Precision drift of the `accurate` profile: localisation and fix (WAVEFIVE p150a, 2026-12-18)

The clean-room v2 result of 2026-12-17 (`../cleanroom-v2/results.json`, port commit `11f49be`: **FAIL, 29 of 64
rows**) is this port's v2 result and stays as measured. This folder holds the evidence for the `accurate` row changed
in `c6bccda` (branch `precision-fix`). The post-fix v2 measurement is a separate file
(`../cleanroom-v2/results.2026-12-18-fix.json`, see `../cleanroom-v2/NOTE.md`).

## Method
- **Samples.** Held-out rows of v2 that failed while bf16 CPU agreed with fp32 on every token: `heldout`
  text_long and cxr_describe (MedGemma 2 weights) and `heldout-gemma4` text_long (the Gemma-4 stand-in). They are
  scored v2 samples. The gate splits (`gate`, `gate-gemma4`) were not used to choose anything.
- **CPU side** (`code/scripts/rootcause_cpu.py`, canonical host environment of GATES_V2_PREREG section 5): the v2
  ref_fp32 answer teacher-forced through the same streamed transformers model as the v2 references, in fp32, in bf16
  (the v2 ref_bf16 with its kernel choice; its step logits equal the committed ref_bf16 bit for bit) and in bf16 with
  every layer fed the fp32 output of the layer before ("layer-local"). The tensors stay off the repo.
- **Device side** (`code/scripts/rootcause_device.py`, eager decode, the production API session): per row of
  `tt/accurate.py`, each layer alone on the fp32 input, the served prefill with every layer read back, and prefill plus
  KV decode of the ref_fp32 answer against the v2 ref_fp32 step logits. `code/scripts/rootcause_table.py` makes the
  tables below from `*.jsonl` here.
- **Error of a hidden state:** `||dev - fp32|| / ||fp32||` over the prompt rows (or the last prompt row), without
  residual channels that carry more than 5% of the fp32 energy. Logits: 1 - PCC (the v2 similarity metric), KL(fp32 ||
  dev), top-1 against the ref_fp32 tokens. Every number is the mean over the three samples.

## Rows, one change at a time (mean of 3 samples)
"old" is the 2026-12-17 code (every field off), "prepared" is `2b4cf2d` (norms, decode per-head norms, LM head,
decode SDPA), "final" is `c6bccda`.

| row | prefill L29 last-row err dev / bf16 | layer-local ratio dev/bf16 mean (max) | first-step 1-PCC dev / bf16 | max-step 1-PCC dev / bf16 | mean KL dev / bf16 | top-1 = fp32 |
|---|---|---|---|---|---|---|
| old | 0.0556 / 0.0212 (2.62x) | 1.89 (2.75) | 0.00212 / 0.00050 (4.2x) | 0.00838 / 0.00507 (1.7x) | 0.0037 / 0.0011 | 96/96 |
| prepared (`2b4cf2d`) | 0.0556 / 0.0212 (2.62x) | 1.89 (2.75) | 0.00197 / 0.00050 (3.9x) | 0.00832 / 0.00507 (1.6x) | 0.0031 / 0.0011 | 96/96 |
| prepared + dense | 0.0554 / 0.0212 (2.61x) | 1.67 (2.55) | 0.00193 / 0.00050 (3.8x) | 0.00717 / 0.00507 (1.4x) | 0.0026 / 0.0011 | 96/96 |
| prepared + moe_prefill_fp32 | 0.0379 / 0.0212 (1.79x) | 1.41 (2.42) | 0.00114 / 0.00050 (2.3x) | 0.00822 / 0.00507 (1.6x) | 0.0023 / 0.0011 | 96/96 |
| prepared + dense + moe_prefill_fp32 | 0.0288 / 0.0212 (1.36x) | 1.11 (1.80) | 0.00065 / 0.00050 (1.3x) | 0.00672 / 0.00507 (1.3x) | 0.0010 / 0.0011 | 96/96 |
| + expert_decode (HiFi4) | 0.0288 / 0.0212 (1.36x) | 1.11 (1.80) | 0.00065 / 0.00050 (1.3x) | 0.00693 / 0.00507 (1.4x) | 0.0013 / 0.0011 | 96/96 |
| + GELU tanh form | 0.0319 / 0.0212 (1.50x) | 1.10 (1.80) | 0.00087 / 0.00050 (1.7x) | 0.00644 / 0.00507 (1.3x) | 0.0016 / 0.0011 | 96/96 |
| **final** = prepared + dense + moe_prefill_fp32 - head_norm | **0.0288 / 0.0212 (1.36x)** | **1.11 (1.80)** | **0.00065 / 0.00050 (1.3x)** | **0.00580 / 0.00507 (1.1x)** | **0.0008 / 0.0011** | 96/96 |
| final - sdpa_decode | 0.0288 / 0.0212 (1.36x) | 1.11 (1.80) | 0.00065 / 0.00050 (1.3x) | 0.00826 / 0.00507 (1.6x) | 0.0041 / 0.0011 | 96/96 |
| final - norm | 0.0288 / 0.0212 (1.36x) | 1.11 (1.80) | 0.00065 / 0.00050 (1.3x) | 0.01222 / 0.00507 (2.4x) | 0.0016 / 0.0011 | 96/96 |

Files: `medgemma2.knobs.jsonl`, `medgemma2.knobs2.jsonl`, `medgemma2.knobs3.jsonl`, `gemma4.knobs.jsonl`,
`gemma4.knobs3.jsonl` (`final - lm_head` was measured on the prepared row: removing the LM head field raised the
first-step error from 0.00146 to 0.00156 on the MedGemma 2 samples).

## Per layer (mean of 3 samples): old / prepared / final / bf16 CPU
| layer | prefill chain, all prompt rows | layer-local |
|---|---|---|
| 0 | 0.0291 / 0.0291 / 0.0239 / 0.0277 | 0.0151 / 0.0151 / 0.0077 / 0.0129 |
| 5 | 0.0542 / 0.0542 / 0.0451 / 0.0511 | 0.0117 / 0.0117 / 0.0073 / 0.0081 |
| 11 | 0.1332 / 0.1332 / 0.1165 / 0.1262 | 0.0159 / 0.0159 / 0.0094 / 0.0138 |
| 17 | 0.1905 / 0.1905 / 0.1628 / 0.1782 | 0.0243 / 0.0243 / 0.0130 / 0.0141 |
| 23 | 0.2513 / 0.2513 / 0.2180 / 0.2308 | 0.0220 / 0.0220 / 0.0111 / 0.0135 |
| 29 | 0.3094 / 0.3094 / 0.2758 / 0.2635 | 0.0841 / 0.0841 / 0.0601 / 0.0480 |

## Per op, text_long of both weight sources (`*.ops.jsonl`), each op on the fp32 layer input: old / final / bf16 CPU
| op | MedGemma 2 | Gemma-4 stand-in |
|---|---|---|
| L0 experts | 0.0618 / 0.0087 / 0.0065 | 0.0346 / 0.0099 / 0.0066 |
| L11 experts | 0.0624 / 0.0108 / 0.0098 | 0.0584 / 0.0130 / 0.0099 |
| L23 experts | 0.0521 / 0.0107 / 0.0098 | 0.0568 / 0.0129 / 0.0072 |
| L29 experts | 0.1380 / 0.0544 / 0.0392 | 0.1169 / 0.0702 / 0.0179 |
| L11 attention | 0.0188 / 0.0079 / 0.0044 | 0.0182 / 0.0075 / 0.0046 |
| L29 attention | 0.0258 / 0.0161 / 0.0059 | 0.0289 / 0.0197 / 0.0068 |
| L11 shared MLP | 0.0193 / 0.0101 / 0.0035 | 0.0286 / 0.0103 / 0.0051 |
| L29 shared MLP | 0.0295 / 0.0224 / 0.0055 | 0.0183 / 0.0112 / 0.0050 |

## Where the error entered
1. **MoE prefill without fp32 accumulation (the main source).** `moe_prefill.py` kept upstream's expert prefill
   config, HiFi4 with `fp32_dest_acc_en=False` (upstream turned it off over tt-metal #49068). Every layer's expert
   output alone was 5-10x bf16 CPU's error; with fp32 accumulation it is about 1x (L29 excepted, below). No sign of
   the corruption #49068 describes on this path (batched matmuls, 512-token chunks, a 1174-token prompt included)
   was seen by checks that are not part of this release (the earlier v1 gates).
2. **Dense matmuls at the matmul default.** QKV, o_proj and the shared-MLP projections in prefill ran HiFi2 with
   16-bit accumulation; the planned one-row decode shapes ran HiFi2 with fp32 accumulation. HiFi4 + fp32 for both
   halves the attention and shared-MLP op error and, together with item 1, brings the first-step logits to 1.3x.
3. **The prepared fields.** The LM head (first step) and the one-token norms and decode SDPA (decode steps) each
   help; removing either decode field raises the max-step error to 1.6-2.4x. **The decode per-head norms with fp32
   accumulation made decode worse** (max step 0.00672 with, 0.00580 without), as upstream's note in
   `attention/operations.py` says, so `head_norm` is off again.

The four tt_transformers defaults MedGemma-4B fixed do not exist here as such: the GELU is the exact erf form (the
tanh form the checkpoint names made prefill worse), activations and the KV cache are bf16, prefill norms were already
HiFi4 + fp32, and the LM head is covered by the prepared row.

## What is left
The attention and shared-MLP outputs stay 1.5-3x bf16 CPU's error with HiFi4 + fp32 compute, and so does the last
layer's expert output on the Gemma-4 weights (0.070 against 0.018). The compute of these ops has no default left at
a lower setting; what differs from the bf16 CPU reference is the bfloat8_b weights of every matmul (both profiles
quantize them, `tt/model.py` `PROFILES`). That was not changed or measured here: a bf16-weight row is a separate
memory and speed decision.

## Speed (`../bench.*`, `../old/`, `../decode_trace.*`; same N as the card)
| row | old | final | cost |
|---|---|---|---|
| decode, traced, 36-token prompt, median of 63 steps (ms) | 24.01, 23.96 | 24.23, 24.12 | +0.2 ms (+0.8%) |
| prefill, 36-token prompt, warm (ms) | 458 | 459 | +0.3% |
| prefill, 1119-token VQA-RAD prompt with image, `bench.py` p50 of 5 (ms) | 2342 | 2710 | +368 ms (+15.7%) |
| time to first token, VQA-RAD, Python `model(...)` p50 of 5 (ms) | 3646 | 4022 | +10.3% |
| 32-token answer, text_long, decode per token p50 of 5 (ms) | 28.08 | 28.20 | +0.4% |

The long-prompt prefill cost is the MoE prefill with fp32 accumulation (fp32 dest halves the matmul dest tiles).

## Checks on the final row (`c6bccda`, `..`)
- **trace == eager:** `test_trace_lifecycle_text_image_text` passed; `run_decode_trace.py` 63 of 63 replayed steps
  bitwise equal for text_question, vqa_rad_test_0000 and text_long.
- **Clean-room v2 post-fix measurement:** FAIL, 39 of 64 (`../../cleanroom-v2/NOTE.md`).
