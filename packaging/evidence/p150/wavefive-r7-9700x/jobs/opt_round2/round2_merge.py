"""Round-2 decode profile summary (run from ~/val/medgemma2/opt2/prof): the same measurements as
perf/decode_profile_round1_2026-12-11.json on the committed code after the three kept levers of round 2, with the
round-1 profile as 'before', and the repeat run of one stage report compared with the committed one."""
import json
import os
import shutil

E = os.path.expanduser("~/ports/medgemma-2-p150/packaging/evidence/p150/wavefive-r7-9700x")
P = E + "/perf"
L = lambda f: json.load(open(f))
before = L(P + "/decode_profile_round1_2026-12-11.json")
host = {p: L(f"out/decode_host_split.{p}.json") for p in ("bfp8", "bfp4-experts")}
ops = {p: L(f"out/decode_device_ops.{p}.json") for p in ("bfp8", "bfp4-experts")}
BEST = 397.7  # lm_head GEMV of this step, GB/s


def roof(p):
    gb = ops[p]["step"]["roofline"]["weight_gb_per_token"]
    dev = host[p]["back_to_back_replay_ms"]["p50_ms"]
    e2e = host[p]["production_step"]["p50_ms"]
    return {"weight_gb_per_token": gb, "spec_dram_gbps": 512, "min_step_ms_at_spec": round(1e3 * gb / 512, 3),
            "min_step_ms_at_measured_best": round(1e3 * gb / BEST, 3), "device_step_ms": dev,
            "end_to_end_step_ms": e2e, "achieved_gbps_device": round(gb / (dev / 1e3), 1),
            "achieved_gbps_end_to_end": round(gb / (e2e / 1e3), 1),
            "share_of_spec_roofline_device": round(1e3 * gb / 512 / dev, 4),
            "share_of_spec_roofline_end_to_end": round(1e3 * gb / 512 / e2e, 4),
            "share_of_measured_roofline_device": round(1e3 * gb / BEST / dev, 4)}


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not any(s in k for s in ("second", "_ms", "time"))}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


name = "text_stages.medgemma2.bfp8.vqa_rad_test_0000.json"
repeat_equal = strip(L(f"repeat/{name}")) == strip(L(f"{E}/{name}"))

levers = [
    {"rank": 1, "lever": "expert matmuls with a compact output of the 8 routed slots (sparse_matmul takes a caller-supplied [.., nnz, ..] output and then skips its zero-fill): no zero-fill of the 128-expert outputs, and the transposes, GeGLU, routing mul and sum run on 8 slots instead of 128",
     "expected_ms_saved": [2.5, 3.5], "basis": "inferred: the three zeros_like fills per layer take 1.65 ms (Unary ops on the [128, 32, N] outputs, 10 + 10 + 35 us) and the four transposes 2.05 ms; the routing weights must follow the same slot order",
     "accuracy": "same products and sums over the same 8 experts; the order of the final 8-way sum may change"},
    {"rank": 2, "lever": "fewer layout ops around the norms: 181 InterleavedToSharded and 211 ShardedToInterleaved around 211 width-sharded LayerNorms (0.52 ms kernel + 0.32 ms gaps), and 30 one-core LayerNorms on the [1, 2816] residual (0.56 ms)",
     "expected_ms_saved": [0.8, 1.5], "basis": "guess", "accuracy": "layout-only for the conversions; a norm on more cores reduces in another order"},
    {"rank": 3, "lever": "expert gate and up fused into one [E, 2816, 1408] weight, one sparse_matmul on 11x4 cores with fp32 accumulation",
     "expected_ms_saved": [0.7, 1.2], "basis": "measured microbench: 116.8 us bfp8 / 94.8 us bfp4 per layer against 2 x 70.7 / 2 x 67.5 us (perf/opt_round2/sparse_matmul_grid.*.hifi2_fp32.json)",
     "accuracy": "decode bit-equal per column is likely (fp32 accumulation); the prefill path must use the fused weight too, or the weights double in DRAM"},
    {"rank": 4, "lever": "MoE routing tail: one-core top-k (24.7 us x 30), softmax, fill-pad, tilize and untilize around the router",
     "expected_ms_saved": [0.5, 1.0], "basis": "guess; 1.07 ms routing ops plus about 0.6 ms of their layout ops", "accuracy": "router choices are gate-sensitive"},
    {"rank": 5, "lever": "lm_head DRAM-sharded (bf16 weights resharded at load)", "expected_ms_saved": [0.1, 0.3],
     "basis": "inferred: 398 GB/s now; the DRAM-sharded 8192 x 2816 GEMV reached 432 GB/s (dense_gemv_grid.bfp8.json)",
     "accuracy": "changes the K order of the logits the top-1 gates read"},
    {"rank": 6, "lever": "not recommended: lm_head bf16 to bfp8", "expected_ms_saved": [1.5, 1.9],
     "basis": "inferred: it already streams at 398 GB/s", "accuracy": "changes the logits the top-1 gates read"},
]
out = {"date": "2026-12-12", "platform": "wavefive-r7-9700x (../platform.json)", "tt_metal": "18b718f8",
       "repo_head_profiled": "cb87211", "sample": before["sample"], "how": before["how"],
       "kept_levers": ["c2a9e2d expert decode forward: HiFi2 fp32 accumulation, gate/up in one K block (11x2, 88)",
                       "11655bd one-row o_proj and shared-MLP GEMVs on planned 1D configs, HiFi2 fp32 accumulation",
                       "cb87211 router decode projection on 4 cores, 44 K tiles per block (same output)"],
       "rejected": ["expert outputs kept in the [1, E, 1, N] layout instead of the upstream transposes: 369 against 293 us per layer forward (perf/opt_round2/expert_post_grid.*.json)",
                    "other grids for the fp32-accumulated expert matmuls: none faster (sparse_matmul_grid.*.hifi2_fp32.json)"],
       "host_split": {p: {k: host[p][k] for k in ("host_split_synced", "production_step", "back_to_back_replay_ms", "readback_alone", "logits_device")} for p in host},
       "device_step": {p: ops[p]["step"] for p in ops}, "matmuls": {p: ops[p]["matmuls"] for p in ops},
       "roofline": {p: roof(p) for p in ops},
       "before": {p: {"production_step_p50_ms": before["host_split"][p]["production_step"]["p50_ms"],
                      "device_step_ms": before["host_split"][p]["back_to_back_replay_ms"]["p50_ms"],
                      "kernel_ms": before["device_step"][p]["kernel_ms"],
                      "share_of_spec_roofline_device": before["roofline"][p]["share_of_spec_roofline_device"],
                      "share_of_spec_roofline_end_to_end": before["roofline"][p]["share_of_spec_roofline_end_to_end"]} for p in ops},
       "repeat": {"report": name, "equal_to_committed_except_timing": repeat_equal},
       "limiter": "No single op bounds the step. Of 27.2 ms kernel time (bfp8): expert sparse_matmul 5.1 ms, dense matmul 4.9 ms (346 to 379 GB/s), layout ops 4.1 ms (+1.0 ms gaps), lm_head 3.7 ms (398 GB/s), eltwise 3.7 ms, norms 2.3 ms; 2623 ops leave 2.1 ms of op-to-op gaps. 3.7 ms of the layout and eltwise time is the 128-expert output layout: the zero-fill sparse_matmul does before each call (1.65 ms) and the four transposes (2.05 ms).",
       "levers_ranked": levers}
json.dump(out, open(P + "/decode_profile_round2_2026-12-12.json", "w"), indent=1)
for p in ops:
    for k in ("decode_host_split", "decode_device_ops"):
        shutil.copy(f"out/{k}.{p}.json", f"{P}/{k}.{p}.round2.json")
    shutil.copy(f"out/decode_device_ops.{p}.csv", f"{P}/decode_device_ops.{p}.round2.csv")
shutil.copy(f"repeat/{name}", f"{P}/opt_round2/repeat.{name}")
for p in out["roofline"]:
    print(p, out["roofline"][p], out["before"][p])
print("repeat equal", repeat_equal)
