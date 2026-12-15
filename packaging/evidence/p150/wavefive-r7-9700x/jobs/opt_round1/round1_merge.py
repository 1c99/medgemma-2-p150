"""Round-1 decode profile summary (run from ~/val/medgemma2/opt1/prof): the same measurements as
perf/decode_profile_2026-12-11.json on the committed code after the three kept levers, with that profile as 'before'."""
import json
import os
import shutil

E = os.path.expanduser("~/ports/medgemma-2-p150/packaging/evidence/p150/wavefive-r7-9700x")
P = E + "/perf"
L = lambda f: json.load(open(f))
before = L(P + "/decode_profile_2026-12-11.json")
host = {p: L(f"out/decode_host_split.{p}.json") for p in ("bfp8", "bfp4-experts")}
ops = {p: L(f"out/decode_device_ops.{p}.json") for p in ("bfp8", "bfp4-experts")}


def roof(p):
    gb = ops[p]["step"]["roofline"]["weight_gb_per_token"]
    dev = host[p]["back_to_back_replay_ms"]["p50_ms"]
    e2e = host[p]["production_step"]["p50_ms"]
    return {"weight_gb_per_token": gb, "spec_dram_gbps": 512, "min_step_ms_at_spec": round(1e3 * gb / 512, 3),
            "min_step_ms_at_measured_best": round(1e3 * gb / 397.4, 3), "device_step_ms": dev,
            "end_to_end_step_ms": e2e, "achieved_gbps_device": round(gb / (dev / 1e3), 1),
            "achieved_gbps_end_to_end": round(gb / (e2e / 1e3), 1),
            "share_of_spec_roofline_device": round(1e3 * gb / 512 / dev, 4),
            "share_of_spec_roofline_end_to_end": round(1e3 * gb / 512 / e2e, 4),
            "share_of_measured_roofline_device": round(1e3 * gb / 397.4 / dev, 4)}


levers = [
    {"rank": 1, "lever": "expert gate and up fused into one [E, 2816, 1408] weight, one sparse_matmul on 11x4 cores (in0_block_w 8 or 22); or, without a cache change, separate gate/up at in0_block_w 22",
     "expected_ms_saved": [1.8, 4.0], "basis": "measured microbench: fused 139.0 us (bw 8) or 117.4 us bfp8 / 94.6 us bfp4 (bw 22) per layer against 2 x 115 us now; separate bw 22 84.6 us per call against 115 us (x60)",
     "accuracy": "bw 22 NRMSE vs fp32 0.0210 against 0.0184 now (upstream 0.0232); the fused weight needs a new tensor cache"},
    {"rank": 2, "lever": "dense GEMVs with N=2816 (sliding and global o_proj, shared-MLP down): DRAM-sharded or deeper-K program config",
     "expected_ms_saved": [2.0, 3.0], "basis": "inferred: 135 to 140 GB/s (4.49 ms in all) while this step's 2816 x 8192 and 2816 x 10240 GEMVs reach 360 to 373 GB/s",
     "accuracy": "K accumulation order changes; full contract"},
    {"rank": 3, "lever": "expert post-processing on the 8 active experts instead of 128 slots (GeGLU, transposes, routing mul and sum)",
     "expected_ms_saved": [2.0, 3.5], "basis": "guess; these ops are in the eltwise (3.70 ms) and layout (4.11 ms) categories", "accuracy": "same math on fewer rows"},
    {"rank": 4, "lever": "fewer layout ops: 301 InterleavedToSharded and 331 ShardedToInterleaved around the 88-core norms, 121 untilize, 120 transposes (4.11 ms kernel + 0.98 ms gaps)",
     "expected_ms_saved": [1.0, 2.0], "basis": "guess", "accuracy": "layout-only, bit identical"},
    {"rank": 5, "lever": "single-core ops: 120 LayerNorms, MoE softmax/top-k/scatter (1.07 ms), rotary (0.58 ms), 90 attention ops on 1 core",
     "expected_ms_saved": [1.0, 2.0], "basis": "guess; 360 ops run on 1 core", "accuracy": "router path is gate-sensitive"},
    {"rank": 6, "lever": "router matmul (2816 x 128, 4 cores, 35.7 us/call): more cores or deeper K", "expected_ms_saved": [0.5, 0.8],
     "basis": "guess", "accuracy": "router choices are gate-sensitive"},
    {"rank": 7, "lever": "not recommended: lm_head bf16 to bfp8", "expected_ms_saved": [1.5, 1.9],
     "basis": "inferred: it already streams at 398 GB/s", "accuracy": "changes the logits the top-1 gates read"},
]
out = {"date": "2026-12-11", "platform": "wavefive-r7-9700x (../platform.json)", "tt_metal": "18b718f8",
       "repo_head_profiled": "9cdb5ed", "sample": before["sample"], "how": before["how"],
       "kept_levers": ["bba214f expert gate/up 11x2, in0_block_w 8", "bce9300 expert down 11x8, in0_block_w 11",
                       "9cdb5ed decode logits read back as one row-major row"],
       "host_split": {p: {k: host[p][k] for k in ("host_split_synced", "production_step", "back_to_back_replay_ms", "readback_alone", "logits_device")} for p in host},
       "device_step": {p: ops[p]["step"] for p in ops}, "matmuls": {p: ops[p]["matmuls"] for p in ops},
       "roofline": {p: roof(p) for p in ops},
       "before": {p: {"production_step_p50_ms": before["host_split"][p]["production_step"]["p50_ms"],
                      "device_step_ms": before["host_split"][p]["back_to_back_replay_ms"]["p50_ms"],
                      "kernel_ms": before["device_step"][p]["kernel_ms"],
                      "share_of_spec_roofline_device": before["roofline"][p]["share_of_spec_roofline_device"],
                      "share_of_spec_roofline_end_to_end": before["roofline"][p]["share_of_spec_roofline_end_to_end"]} for p in ops},
       "limiter": "No single op bounds the step any more. Of 34.6 ms kernel time (bfp8), expert sparse_matmul is 8.4 ms and dense matmul 8.2 ms, then layout ops 4.1 ms (+1.0 ms gaps), lm_head 3.7 ms (already at 398 GB/s), eltwise 3.7 ms and norms 2.3 ms; 2623 ops leave 2.1 ms of op-to-op gaps. Gate/up still does not track bytes (bfp4 114.6 us against bfp8 115.4 us), so it remains synchronization bound; expert down now does (36.6 against 48.7 us).",
       "levers_ranked": levers}
json.dump(out, open(P + "/decode_profile_round1_2026-12-11.json", "w"), indent=1)
for p in ops:
    for k in ("decode_host_split", "decode_device_ops"):
        shutil.copy(f"out/{k}.{p}.json", f"{P}/{k}.{p}.round1.json")
    shutil.copy(f"out/decode_device_ops.{p}.csv", f"{P}/decode_device_ops.{p}.round1.csv")
for p in out["roofline"]:
    print(p, out["roofline"][p], out["before"][p])
