# MedGemma 2 decode step profile on the p150a (2026-12-11)

WAVEFIVE test PC (`../platform.json`), tt-metal 18b718f8, repo at 6e3dee2. Prompt `text_question` (36 tokens),
batch 1, traced decode, both profiles. The numbers are in `decode_profile_2026-12-11.json`. The per-run files sit next
to it.

| file | content |
|---|---|
| `decode_host_split.<profile>.json` | host phases of 62 replayed steps, back-to-back replay time, readback alone (`code/scripts/decode_profile.py`) |
| `decode_device_ops.<profile>.json` | one profiled replay split by op category, every distinct matmul, DRAM roofline (`code/scripts/profile_summary.py --between start stop`) |
| `decode_device_ops.<profile>.csv` | the 2622 ops of that replay, one row each |
| `sparse_matmul_grid.<dtype>.json` | expert sparse_matmul under upstream, wider and deeper-K program configs (`code/scripts/sparse_matmul_grid.py`) |

No model code, gate or threshold changed in this run.

## Where one step goes (bfp8)

| part | ms | source |
|---|---|---|
| production step (`Engine.decode` + host argmax), p50 of 62 | 68.85 (68.42 to 69.35) | host clock |
| device step, back-to-back replays, p50 of 5 x 16 | 65.12 (65.11 to 65.13) | host clock |
| logits readback (`to_torch` of [1, 1, 1, 262144] bf16, TILE, DRAM) | 3.34 alone, 3.67 in the loop | host clock |
| host inputs, H2D copies, enqueue, fp32 cast, argmax | 0.16 + 0.03 + 0.01 + 0.08 + 0.14 | host clock |
| profiled replay: kernel time + op-to-op gaps | 64.16 + 2.13 = 66.29 | device profiler |

The device runs 94.6% of the step. The readback is 4.9%. The host's own work is 0.6%. The profiler adds 1.2 ms
(66.29 against 65.12).

bfp4-experts: production 68.62, device 64.83, readback 3.44, profiled kernel 63.98 + gaps 2.17. The two profiles
are within 0.3 ms of each other.

## Device ops in one step (bfp8, 2622 ops)

| category | ops | kernel ms | gap ms | share | weight GB | GB/s |
|---|---|---|---|---|---|---|
| expert matmul (sparse_matmul) | 90 | 38.03 | 0.06 | 59.3% | 1.517 | 39.9 |
| dense matmul (attention, shared MLP) | 120 | 8.19 | 0.15 | 12.8% | 1.764 | 215.4 |
| layout and reshard | 1113 | 4.06 | 0.97 | 6.3% | | |
| lm_head matmul | 1 | 3.72 | 0.00 | 5.8% | 1.476 | 397.4 |
| eltwise and reduce | 633 | 3.71 | 0.27 | 5.8% | | |
| norms | 331 | 2.33 | 0.25 | 3.6% | | |
| attention (SDPA, KV update, head split/concat) | 150 | 1.42 | 0.20 | 2.2% | | |
| router matmul | 30 | 1.07 | 0.02 | 1.7% | 0.022 | 20.2 |
| MoE routing (softmax, top-k, scatter) | 90 | 1.07 | 0.13 | 1.7% | | |
| rotary (incl. cos/sin lookup) | 64 | 0.58 | 0.09 | 0.9% | | |
| total | 2622 | 64.16 | 2.13 | | 4.778 | |

Every op runs on the device inside the trace. Routing, top-k and the expert choice need no host round trip. The
op-to-op gaps add up to 2.13 ms, about 0.8 us per op.

Matmuls by shape (bfp8):

| op | K x N | weight | cores (grid) | in0_block_w | calls | us/call | GB/s |
|---|---|---|---|---|---|---|---|
| expert gate or up | 2816 x 704, 8 of 128 experts | bfp8 | 2 (2x1) | 1 | 60 | 551.7 | 30.5 |
| expert down | 704 x 2816, 8 of 128 experts | bfp8 | 8 (8x1) | 1 | 30 | 164.2 | 102.6 |
| lm_head | 2816 x 262144 | bf16 | 110 | 2 | 1 | 3715.1 | 397.4 |
| sliding o_proj | 4096 x 2816 | bfp8 | 88 | 2 | 25 | 88.4 | 138.7 |
| sliding QKV | 2816 x 8192 | bfp8 | 86 | 2 | 25 | 67.5 | 362.9 |
| shared-MLP gate+up | 2816 x 4224 | bfp8 | 66 | 2 | 30 | 53.5 | 236.3 |
| shared-MLP down | 2112 x 2816 | bfp8 | 88 | 2 | 30 | 46.7 | 135.3 |
| router | 2816 x 128 | bf16, HiFi4, fp32 out | 4 | 2 | 30 | 35.7 | 20.2 |
| global o_proj | 8192 x 2816 | bfp8 | 88 | 2 | 5 | 174.5 | 140.5 |
| global QKV | 2816 x 10240 | bfp8 | 107 | 2 | 5 | 82.6 | 370.7 |

## The limiter

The expert gate and up projections take 33.1 ms of the 64.2 ms kernel time. Upstream
`experts/decode.py::_build_sparse_matmul_config` searches an 8x8 grid for a divisor of the 22 output tiles. Only 2
fits, so each call runs on 2 cores with `in0_block_w=1`: 88 K-blocks x 8 experts, each with an in0 multicast. The
microbenchmark (`sparse_matmul_grid.*.json`, a trace of 60 calls, 562.3 us/call against 551.7 in the model) shows
the bound:

| gate or up, bfp8 | us/call | equal to upstream | NRMSE vs fp32 |
|---|---|---|---|
| upstream (2x1, in0_block_w=1) | 562.3 | | 0.0232 |
| 11x2, in0_block_w=1 | 583.4 | yes | 0.0232 |
| 2x1, in0_block_w=8 | 380.6 | no | 0.0184 |
| 11x2, in0_block_w=8 | 128.9 | no | 0.0184 |
| 11x2, in0_block_w=22 | 84.6 | no | 0.0210 |
| fused gate+up, 11x4, in0_block_w=8 (one call for both) | 139.0 | | 0.0187 |

Eleven times the cores alone changes nothing (562 to 583 us). bfp4 weights change nothing either (558.4 us). The call
is bound by its per-K-block synchronization, not by DRAM bandwidth or core count. This is why the bfp4-experts profile
is no faster than bfp8. NRMSE is against an fp32 host matmul of the same dequantized weights on the 8 active experts,
so it isolates the arithmetic. A deeper K block lowers it, but the output is no longer bit-identical to the upstream
config.

Expert down, bfp8: 200.2 us upstream (8x1, in0_block_w=1), 270.3 us on 11x8, 85.3 us on 11x8 with in0_block_w=11
(NRMSE 0.0213 to 0.0185).

## Roofline

Weight bytes per token come from the profiled step: K x N x dtype bytes of every matmul weight operand, times 8 active
experts for sparse_matmul. bfp8 counts 1088 bytes per 1024 values and bfp4 576. KV-cache reads (36-token context) and
activations are left out.

| profile | GB/token | floor at 512 GB/s | floor at 397 GB/s | device step | % of 512 GB/s roofline (device / end to end) | achieved |
|---|---|---|---|---|---|---|
| bfp8 | 4.778 | 9.33 ms | 12.02 ms | 65.12 ms | 14.3% / 13.6% | 73.4 GB/s |
| bfp4-experts | 4.065 | 7.94 ms | 10.23 ms | 64.83 ms | 12.2% / 11.6% | 62.7 GB/s |

The 512 GB/s figure is the Tenstorrent p150a specification (32 GB GDDR6, 512 GB/s). The 397 GB/s figure is measured
in this step: the lm_head GEMV streams 1.476 GB of bf16 in 3.715 ms on 110 cores. Against 397 GB/s the device step
reaches 18.5% (bfp8) and 15.8% (bfp4-experts).

## Levers, ranked by expected saving per step

"Measured" means the saving comes from timing the changed op itself. "Inferred" means it comes from rates of other
ops in this step. "Guess" means only the cost is measured. Every lever except 5 and 6 changes numerics. Each one must
pass the full gate set (no new misses beyond the 3 known), e2e 32/32, trace==eager and N=100 agreement before it is
kept.

| # | lever | ms saved | basis |
|---|---|---|---|
| 1 | expert gate/up: in0_block_w 1 to 8 on 11x2, or fuse gate+up into one [E, 2816, 1408] weight on 11x4 | 25.4 (separate) to 28.9 (fused) | measured: 551.7 to 128.9 us x 60, or 1103 to 139 us x 30 |
| 2 | argmax on device inside the trace, read back one token id | 2.8 to 3.5 | measured: readback 3.34 to 3.67 + host cast and argmax 0.2; device argmax cost not measured |
| 3 | dense GEMVs with N=2816 (o_proj, global o_proj, shared-MLP down) and QKV: DRAM-sharded config (upstream `DramShardedLinear` is off because it needs `tp > 1 and not is_moe`) or deeper K blocks | 2.5 to 3.4 | inferred: 135 to 140 GB/s now (QKV 236), while this step's 2816 x 8192 and 2816 x 10240 GEMVs reach 363 to 371 |
| 4 | expert down: in0_block_w 1 to 11 on 11x8 | 2.4 to 2.8 | measured microbench 200.2 to 85.3 us, x 30 (164.2 us in the model) |
| 5 | expert post-processing on the 8 active experts instead of 128 slots (GeGLU, 3 transposes, routing mul and sum) | 2.0 to 3.5 | guess; costs 4.1 ms kernel over about 330 ops on [128, 32, 704 or 2816] tensors |
| 6 | fewer layout ops: 1113 layout/reshard ops (4.06 ms + 0.97 ms gaps), 211 interleaved/sharded pairs around the 88-core norms, 60 FillPad, 120 untilize | 1.0 to 2.0 | guess |
| 7 | fuse norm + rotary + QKV head split (331 norms 2.33 ms, 30 router norms on 1 core 0.56 ms; rotary 0.58 ms) | 0.5 to 1.0 | guess |
| 8 | router matmul (4 cores, 35.7 us/call): deeper K block | 0.5 to 0.8 | guess; the router gates are sensitive to it |
| 9 | host work (inputs, H2D, enqueue) | 0 to 0.2 | measured; nothing to gain |
| 10 | not recommended: lm_head bf16 to bfp8 | 1.5 to 1.9 | inferred; changes the logits the top-1 and teacher-logit gates read |

Levers 1 to 6 together could bring the device step from 65 ms to roughly 25 to 32 ms, about 31 to 40 tokens/s. That
figure is a guess: the savings are not measured together, and they need not add. After lever 1 the expert matmuls
still do not stream at DRAM speed: 16.8 MB in 128.9 us is 130 GB/s, and bfp4 is still no faster (128.4 us). The
fused 11x4 call at in0_block_w=22 is where bfp4 starts to pay off: 117.4 us at bfp8, 94.6 us at bfp4.
