# MedGemma 2 decode step profile after optimization round 2 (2026-12-12)

The same measurements as `decode_profile_round1_2026-12-11.md`, on the committed code at `cb87211` after the three
kept changes of round 2. WAVEFIVE test PC (`../platform.json`), tt-metal 18b718f8, prompt `text_question` (36 tokens),
batch 1, traced decode, both profiles. The numbers are in `decode_profile_round2_2026-12-12.json`. The per-run files
are `decode_host_split.<profile>.round2.json` and `decode_device_ops.<profile>.round2.{json,csv}`. The job scripts are
in `../jobs/opt_round2/` (`reprof.sh`, `round2_merge.py`), the microbenchmarks and each change's runs in
`opt_round2/`.

| commit | change | decode per token, `text_question`, traced, bfp8 / bfp4-experts |
|---|---|---|
| `c2a9e2d` | expert decode forward in the package: the three sparse_matmuls with HiFi2 and fp32 dest accumulation (upstream: none passed, LoFi and 16-bit dest), gate and up with all 88 K tiles in one block | 35.7 to 32.6 ms / 35.5 to 31.9 ms |
| `11655bd` | one-row o_proj and shared-MLP matmuls on planned 1D configs (4 to 8 K tiles per block, 22 to 88 cores) with HiFi2 and fp32 dest accumulation (upstream: default config, 2 K tiles per block on 88 cores) | 32.6 to 29.2 ms / 31.9 to 28.6 ms |
| `cb87211` | router projection for one token on 4 cores with 44 K tiles per block (default: 2), same output bit for bit | 29.2 to 28.4 ms / 28.6 to 27.8 ms |

The before and after values are the medians of 63 traced steps, two runs each in the same session
(`opt_round2/base`, `L5`, `L6`, `L8`). Each change ran the full run set before it was kept
(`../jobs/opt_round2/verdict.py`, `opt_round2/<change>/verdict.txt`). The same 350 of 353 frozen gates pass, and the
same three teacher-forced top-1 misses have the same values. Every negative control trips. e2e passes, 32 of 32. Traced
decode equals eager decode bit for bit. N=100 MedQA and VQA-RAD answer agreement is unchanged (96 and 88 `accurate`,
93 and 82 `fast`). The verdict also compares each N=100 row with the evidence before round 1 (`6e3dee2`). The third
change gives the same outputs: all 22 stage reports and all 400 eval rows equal the run before it, apart from
timing fields.

Rejected without a model run. Keeping the expert outputs in their [1, E, 1, N] layout, instead of the upstream
transposes, makes one layer's expert forward slower: 369 against 293 us (`opt_round2/expert_post_grid.*.json`;
source in `../jobs/opt_round2/l7_expert_major/`). The elementwise ops then run on 128 padded tiles per row instead
of 4. No other grid beats the kept expert configs under fp32 accumulation (`opt_round2/sparse_matmul_grid.*.hifi2_fp32.json`).

## Why fp32 accumulation made the changes faster

With 16-bit dest accumulation the matmul error grows with the K block width. For expert gate/up against an fp32
matmul of the same weights it is 0.0232 at width 1, 0.0184 at 8 and 0.0325 at 88. That error bound the block width
round 1 could use. With fp32 dest accumulation the error is 0.0044 at every width, and every width gives the same
output bit for bit, at the same speed. The block width then only sets the per-block synchronization count. The dense
GEMVs show the same pattern (`opt_round2/dense_gemv_grid.bfp8.json`). Their error against fp32 falls from 0.009 to
0.015 to about 0.0047. Over round 2 the lowest decode-step PCC against the fp32 reference rose on all 8 prompt and profile
pairs, for example `accurate` `text_long` 0.98744 to 0.98930 and `fast` `cxr_describe` 0.97498 to 0.97509.

## Where one step goes, before and after (bfp8)

| part | round 1 (ms) | round 2 (ms) | source |
|---|---|---|---|
| production step (`Engine.decode` + host argmax), p50 of 62 | 35.78 | 28.54 (28.24 to 28.89) | host clock |
| device step, back-to-back replays, p50 of 5 x 16 | 35.48 | 28.10 | host clock |
| logits readback in the loop | 0.07 | 0.08 | host clock |
| profiled replay: kernel time + op-to-op gaps | 34.58 + 2.09 | 27.20 + 2.15 | device profiler |

bfp4-experts: production 27.89 ms, device 27.40 ms, kernel 26.54 + 2.12 ms gaps.

## Device ops in one step (bfp8, 2623 ops)

| category | round 1 kernel ms | round 2 kernel ms | round 2 GB/s |
|---|---|---|---|
| expert matmul (sparse_matmul) | 8.39 | 5.09 | 298 |
| dense matmul (attention, shared MLP) | 8.21 | 4.90 | 360 |
| layout and reshard (+1.00 ms gaps) | 4.11 | 4.09 | |
| lm_head | 3.71 | 3.71 | 398 |
| eltwise and reduce | 3.70 | 3.69 | |
| norms | 2.33 | 2.35 | |
| attention (SDPA, KV update, head split/concat) | 1.42 | 1.42 | |
| MoE routing (softmax, top-k, scatter) | 1.07 | 1.07 | |
| rotary | 0.58 | 0.58 | |
| router matmul | 1.07 | 0.30 | 71 |

Per call in the step: expert gate or up 60.5 us (bfp4 55.0), expert down 48.7 us (bfp4 36.9). The dense GEMVs run at
346 to 379 GB/s, the router projection at 10.1 us.

## Roofline

Same byte count as before: the matmul weight operands of the profiled step, 4.778 GB per token in bfp8 and 4.065 GB
in bfp4-experts. 512 GB/s is the p150a specification. 397.7 GB/s is the lm_head GEMV in this step.

| profile | floor at 512 GB/s | device step | % of 512 GB/s roofline, device / end to end | round 1 | achieved |
|---|---|---|---|---|---|
| bfp8 | 9.33 ms | 28.10 ms | 33.2% / 32.7% | 26.3% / 26.1% | 170.0 GB/s |
| bfp4-experts | 7.94 ms | 27.40 ms | 29.0% / 28.5% | 22.6% / 22.3% | 148.3 GB/s |

## The limiter now

No single op bounds the step. Of the 27.2 ms kernel time, the expert matmuls take 5.1 ms and the dense matmuls
4.9 ms, the dense ones at 346 to 379 GB/s. Layout ops take 4.1 ms plus 1.0 ms of gaps. lm_head takes 3.7 ms at
398 GB/s, eltwise 3.7 ms and norms 2.3 ms. 3.7 ms of the layout and eltwise time comes from the 128-expert output
layout of the sparse_matmuls. Before each call, sparse_matmul zero-fills its whole 128-expert output (`zeros_like` in
`sparse_matmul_device_operation.cpp`): three Unary ops per layer on the [128, 32, N] outputs, 10, 10 and 35 us,
1.65 ms in all. The four transposes per layer take another 2.05 ms. The repeat run of the `accurate` VQA-RAD stage
report equals the committed one apart from timing fields (`opt_round2/repeat.*.json`).

## Next levers, ranked by expected saving per step

| # | lever | ms saved | basis |
|---|---|---|---|
| 1 | expert matmuls with a compact output of the 8 routed slots: sparse_matmul skips its zero-fill when the caller supplies a [.., nnz, ..] output, and the transposes, GeGLU, routing mul and sum then run on 8 slots instead of 128 | 2.5 to 3.5 | inferred from the 1.65 ms of fills and 2.05 ms of transposes; the routing weights must follow the slot order |
| 2 | fewer layout ops around the norms: 181 InterleavedToSharded and 211 ShardedToInterleaved around 211 width-sharded LayerNorms (0.52 ms + 0.32 ms gaps), and 30 one-core LayerNorms on the residual (0.56 ms) | 0.8 to 1.5 | guess |
| 3 | expert gate and up fused into one [E, 2816, 1408] weight on 11x4 cores | 0.7 to 1.2 | measured microbenchmark: 116.8 us bfp8 / 94.8 us bfp4 per layer against 2 x 70.7 / 2 x 67.5 us; prefill must use the fused weight too |
| 4 | MoE routing tail: one-core top-k (24.7 us x 30), softmax, fill-pad, tilize and untilize | 0.5 to 1.0 | guess; router choices are gate-sensitive |
| 5 | lm_head DRAM-sharded | 0.1 to 0.3 | inferred: 398 GB/s now, the DRAM-sharded 8192 x 2816 GEMV reached 432 GB/s |
| 6 | not recommended: lm_head bf16 to bfp8 | 1.5 to 1.9 | inferred; it changes the logits the top-1 gates read |
