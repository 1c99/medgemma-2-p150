# MedGemma 2 decode step profile after optimization round 3 (2026-12-12)

The same measurements as `decode_profile_round2_2026-12-12.md`, on the committed code at `9840a75` after the three
kept changes of round 3. WAVEFIVE test PC (`../platform.json`), tt-metal 18b718f8, prompt `text_question` (36 tokens),
batch 1, traced decode, both profiles. The numbers are in `decode_profile_round3_2026-12-12.json`. The per-run files
are `decode_host_split.<profile>.round3.json` and `decode_device_ops.<profile>.round3.{json,csv}`. The job scripts are
in `../jobs/opt_round3/` (`reprof.sh`, `round3_merge.py`, `decision.tsv`), the microbenchmarks and each change's runs
in `opt_round3/`.

| commit | change | decode per token, `text_question`, traced, bfp8 / bfp4-experts |
|---|---|---|
| `055eb9d` | expert decode on the 8 routed experts: the router returns the top-8 ids and weights for one token, and the three sparse_matmuls run indexed (`indices=`) into compact 8-slot outputs; no 128-expert zero-fill, no transposes, GeGLU, routing multiply and sum on 8 slots | 28.3 to 25.5 ms / 27.7 to 24.7 ms |
| `4b2837b` | the decoder layer keeps its residual width-sharded between its seven decode norms and adds on the sharded tensors; same outputs bit for bit | 25.5 to 25.0 ms / 24.7 to 24.2 ms |
| `9840a75` | router decode: top 8 of the fp32 scores and a softmax over the 8 (the same function as softmax then renormalized top 8), the router norm on the sharded residual | 25.0 to 23.9 ms / 24.2 to 23.3 ms |

The before and after values are the means of two medians of 63 traced steps in the same session (`opt_round3/base`,
`L9`, `L10`, `L11`). Each change ran the full run set before it was kept (`../jobs/opt_round3/verdict.py`,
`opt_round3/<change>/verdict.txt`). The same 350 of 353 frozen gates pass, and the same three teacher-forced top-1
misses have the same values. Every negative control trips. e2e passes, 32 of 32. Traced decode equals eager decode bit
for bit. Every prefill run of the stage reports equals the run before each change. N=100 MedQA agreement is unchanged
(96 `accurate`, 93 `fast`); VQA-RAD answer agreement went 88 to 89 to 89 to 88 `accurate` and stayed 82 `fast`. The
verdict also compares each N=100 row with the evidence before round 1 (`6e3dee2`). The second change gives the same
outputs: all 18 stage reports, the 4 decode traces' tokens and all 400 eval rows equal the run before it, apart from
timing fields (`../jobs/opt_round3/same_as_head.py`; before the contract, `opt_round3/L10/layer_probe.bfp8.layer.json`).

Microbenchmarks. One layer's MoE decode tail from the router probabilities to the expert output: 389.6 to 285.9 us
(bfp8), 366.8 to 263.1 us (bfp4), the error against an fp32 host computation unchanged or lower on 4 seeds
(`opt_round3/expert_slots.*.json`). Router tail: 59.4 to 37.9 us; on 200 random score rows the new tail matches an
fp64 reference's ids and order in 200, the old one the id set in 198 and the order in 191, with the same bf16 weight
error (0.0061 relative). Router norm: 19.5 us plain on one core against 14.7 us sharded with its conversion, max error
against fp32 0.062 against 0.032 (`opt_round3/router_tail.json`).

Rejected without a model run. The logits softcap (three elementwise ops over the 32-row, 262144-wide tile, 0.27 ms of
the step) after taking the row out: 477 us row-major and 525 us as a one-row tile, against 330 us now. One fused
`unary_chain` softcap: 155 us, but 230508 of the 262144 logits change by up to 0.25 and the max error against fp32
rises from 0.195 to 0.230 (`opt_round3/softcap_probe*.log`, `../jobs/opt_round3/softcap_probe.py`).

## Where one step goes, before and after (bfp8)

| part | round 2 (ms) | round 3 (ms) | source |
|---|---|---|---|
| production step (`Engine.decode` + host argmax), p50 of 62 | 28.54 | 24.19 | host clock |
| device step, back-to-back replays, p50 of 5 x 16 | 28.10 | 23.68 | host clock |
| logits readback in the loop | 0.08 | 0.09 | host clock |
| profiled replay: kernel time + op-to-op gaps | 27.20 + 2.15 | 22.83 + 1.90 | device profiler |

bfp4-experts: production 23.39 ms, device 22.97 ms, kernel 22.18 + 1.84 ms gaps.

## Device ops in one step (bfp8, 2233 ops, 2623 in round 2)

| category | round 2 kernel ms | round 3 kernel ms | round 3 GB/s |
|---|---|---|---|
| expert matmul (sparse_matmul) | 5.09 | 4.98 | 305 |
| dense matmul (attention, shared MLP) | 4.90 | 4.89 | 361 |
| lm_head | 3.71 | 3.73 | 396 |
| norms | 2.35 | 1.95 | |
| eltwise and reduce | 3.69 | 1.82 | |
| layout and reshard (+ gaps: 1.00 round 2, 0.70 round 3) | 4.09 | 1.73 | |
| attention (SDPA, KV update, head split/concat) | 1.42 | 1.42 | |
| MoE routing (softmax, top-k, scatter) | 1.07 | 0.92 | |
| rotary | 0.58 | 0.58 | |
| other (the one-core gather of the per-expert scale) | 0 | 0.53 | |
| router matmul | 0.30 | 0.29 | 75 |

Per call in the step: expert gate or up 58.7 us (bfp4 53.5), expert down 48.5 us (bfp4 36.8). `profile_summary.py` now
counts an indexed sparse_matmul's weight bytes from its ids operand (8 experts), as it counted `nnz` before.

## Roofline

Same byte count as before: the matmul weight operands of the profiled step, 4.778 GB per token in bfp8 and 4.065 GB
in bfp4-experts. 512 GB/s is the p150a specification. 396.3 GB/s is the lm_head GEMV in this step.

| profile | floor at 512 GB/s | device step | % of 512 GB/s roofline, device / end to end | round 2 | achieved |
|---|---|---|---|---|---|
| bfp8 | 9.33 ms | 23.68 ms | 39.4% / 38.6% | 33.2% / 32.7% | 201.8 GB/s |
| bfp4-experts | 7.94 ms | 22.97 ms | 34.6% / 33.9% | 29.0% / 28.5% | 176.9 GB/s |

## The limiter now

No single op bounds the step. Of the 22.8 ms kernel time, the matmuls take 13.9 ms (expert 5.0 at 287 to 347 GB/s,
dense 4.9 at 346 to 367 GB/s, lm_head 3.7 at 396 GB/s, router 0.3). The rest is many small ops: norms 1.95 ms,
eltwise 1.8 ms, layout 1.7 ms, attention 1.4 ms, routing 0.9 ms, rotary 0.6 ms, and 1.9 ms of op-to-op gaps over
2233 ops. The 634 one-core ops take 4.0 ms of kernel time and 0.9 ms of gaps: the router top-k (24.7 us per layer), the gather of the
per-expert scale (14.5 us), the attention head split (14.6 us), the q/k/v norms and their conversions, rotary and the
paged cache update. The repeat run of the `accurate` VQA-RAD stage report equals the committed one apart from timing
fields (`opt_round3/repeat.*.json`).

## Next levers, ranked by expected saving per step

| # | lever | ms saved | basis |
|---|---|---|---|
| 1 | expert gate and up fused into one [E, 2816, 1408] weight, one indexed sparse_matmul on 11x4 cores | 0.7 to 1.2 | measured microbenchmark in round 2 (116.8 against 2 x 70.7 us per layer, bfp8); a new tensor cache, and prefill must use the fused weight too or the expert weights double in DRAM |
| 2 | attention one-core ops: head split, q/k/v norms and their height-sharded conversions, rotary, paged cache update | 0.5 to 1.0 | guess; about 2.2 ms of the step with gaps |
| 3 | per-expert scale without the one-core gather (an embedding lookup of the ids) | 0.2 to 0.4 | guess, from the 0.48 ms the gather takes with its gaps |
| 4 | router top-k off one core | 0.3 to 0.6 | guess, from the 0.79 ms it takes with its gaps; it must keep the fp32 ids |
| 5 | residual kept sharded across layer boundaries | 0.1 to 0.3 | inferred: 30 conversions each way at about 4 us with gaps; same outputs |
| 6 | lm_head one-row or DRAM-sharded config (3.73 ms at 396 GB/s) | 0.1 to 0.3 | inferred from the 432 GB/s DRAM-sharded GEMV of round 2; a second 1.48 GB copy may not fit beside the cache; changes the logits the top-1 gates read |
