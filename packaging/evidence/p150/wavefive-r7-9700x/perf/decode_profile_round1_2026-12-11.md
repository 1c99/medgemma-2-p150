# MedGemma 2 decode step profile after optimization round 1 (2026-12-11)

The same measurements as `decode_profile_2026-12-11.md`, on the committed code at `9cdb5ed` after the three kept
changes of round 1. WAVEFIVE test PC (`../platform.json`), tt-metal 18b718f8, prompt `text_question` (36 tokens),
batch 1, traced decode, both profiles. The numbers are in `decode_profile_round1_2026-12-11.json`. The per-run files
are `decode_host_split.<profile>.round1.json` and `decode_device_ops.<profile>.round1.{json,csv}`. The job scripts are
in `../jobs/opt_round1/` (`reprof.sh`, `round1_merge.py`).

| commit | change | decode per token, bfp8 `text_question`, traced |
|---|---|---|
| `bba214f` | expert gate and up sparse_matmul on 11x2 cores, `in0_block_w` 8 (upstream: 2 cores, 1) | 68.71 to 42.30 ms |
| `bce9300` | expert down sparse_matmul on 11x8 cores, `in0_block_w` 11 (upstream: 8 cores, 1) | 42.30 to 38.90 ms |
| `9cdb5ed` | decode logits read back as the batch row alone, row-major (`untilize_with_unpadding`) | 38.90 to 35.94 ms |

Each change ran the full run set before it was kept (`../jobs/opt_round1/verdict.py`): 350 of 353 frozen gates with
the same three teacher-forced top-1 misses, every negative control trips, e2e 32 of 32, traced decode equal to eager
decode bit for bit, N=100 MedQA and VQA-RAD answer agreement unchanged. The third change gives the same output values.

## Where one step goes, before and after (bfp8)

| part | before (ms) | after (ms) | source |
|---|---|---|---|
| production step (`Engine.decode` + host argmax), p50 of 62 | 68.85 | 35.78 (35.62 to 36.11) | host clock |
| device step, back-to-back replays, p50 of 5 x 16 | 65.12 | 35.48 | host clock |
| logits readback in the loop | 3.67 | 0.07 | host clock |
| profiled replay: kernel time + op-to-op gaps | 64.16 + 2.13 | 34.58 + 2.09 | device profiler |

bfp4-experts: production 35.62 ms, device 35.07 ms, kernel 34.15 + 2.08 ms gaps.

## Device ops in one step (bfp8, 2623 ops)

| category | before kernel ms | after kernel ms | after GB/s |
|---|---|---|---|
| expert matmul (sparse_matmul) | 38.03 | 8.39 | 180.8 |
| dense matmul (attention, shared MLP) | 8.19 | 8.21 | 214.9 |
| layout and reshard (+0.98 ms gaps) | 4.06 | 4.11 | |
| lm_head | 3.72 | 3.71 | 397.8 |
| eltwise and reduce | 3.71 | 3.70 | |
| norms | 2.33 | 2.33 | |
| attention (SDPA, KV update, head split/concat) | 1.42 | 1.42 | |
| router matmul | 1.07 | 1.07 | 20.2 |
| MoE routing (softmax, top-k, scatter) | 1.07 | 1.07 | |
| rotary | 0.58 | 0.58 | |

The one added op is the row untilize. Expert gate or up now takes 115.4 us per call on 22 cores (551.7 before), and
expert down 48.7 us on 88 cores (164.2 before).

## Roofline

Same byte count as before: the matmul weight operands of the profiled step, 4.778 GB per token in bfp8 and 4.065 GB
in bfp4-experts. 512 GB/s is the p150a specification. 397.8 GB/s is the lm_head GEMV in this step.

| profile | floor at 512 GB/s | device step | % of 512 GB/s roofline, device / end to end | before | achieved |
|---|---|---|---|---|---|
| bfp8 | 9.33 ms | 35.48 ms | 26.3% / 26.1% | 14.3% / 13.6% | 134.7 GB/s |
| bfp4-experts | 7.94 ms | 35.07 ms | 22.6% / 22.3% | 12.2% / 11.6% | 115.9 GB/s |

## The limiter now

No single op bounds the step. Expert and dense matmuls take 8.4 and 8.2 ms of the 34.6 ms kernel time. Layout ops
take 4.1 ms plus 1.0 ms of gaps. lm_head takes 3.7 ms and already streams at 398 GB/s. Eltwise takes 3.7 ms and
norms 2.3 ms. The 2623 ops leave 2.1 ms of op-to-op gaps. The two profiles differ by 0.4 ms. Gate and up still do not
follow their bytes (bfp4 114.6 us, bfp8 115.4 us), so they remain bound by synchronization. Expert down now does
(36.6 against 48.7 us).

## Next levers, ranked by expected saving per step

| # | lever | ms saved | basis |
|---|---|---|---|
| 1 | expert gate and up fused into one [E, 2816, 1408] weight on 11x4 (needs a new tensor cache), or separate gate/up at `in0_block_w` 22 (no cache change) | 1.8 to 4.0 | measured microbench: fused 117.4 us bfp8 / 94.6 us bfp4 per layer against 2 x 115 us; separate bw 22 84.6 us per call |
| 2 | dense GEMVs with N=2816 (o_proj, global o_proj, shared-MLP down), 4.49 ms at 135 to 140 GB/s: DRAM-sharded or deeper-K config | 2.0 to 3.0 | inferred: QKV GEMVs in this step reach 360 to 373 GB/s |
| 3 | expert post-processing on the 8 active experts instead of 128 slots | 2.0 to 3.5 | guess |
| 4 | fewer layout ops (632 interleaved/sharded conversions around the 88-core norms, 121 untilize, 120 transposes) | 1.0 to 2.0 | guess |
| 5 | single-core ops: 120 LayerNorms, MoE softmax, top-k and scatter, rotary | 1.0 to 2.0 | guess |
| 6 | router matmul on more cores or deeper K (4 cores, 35.7 us per call) | 0.5 to 0.8 | guess; router choices are gate-sensitive |
| 7 | not recommended: lm_head bf16 to bfp8 | 1.5 to 1.9 | inferred; it changes the logits the top-1 gates read |

Lever 1's `in0_block_w` 22 has NRMSE 0.0210 against fp32 on random data, against 0.0184 for the current 8 and
0.0232 for upstream, so it needs the full run set like the others.
