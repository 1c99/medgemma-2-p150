"""Round-3 decode profile summary (run from ~/val/medgemma2/opt3/prof): the same measurements as
perf/decode_profile_round2_2026-12-12.json on the committed code after the three kept levers of round 3, with the
round-2 profile as 'before', and the repeat run of one stage report compared with the committed one."""
import json
import os
import shutil

E = os.path.expanduser("~/ports/medgemma-2-p150/packaging/evidence/p150/wavefive-r7-9700x")
P = E + "/perf"
L = lambda f: json.load(open(f))
before = L(P + "/decode_profile_round2_2026-12-12.json")
host = {p: L(f"out/decode_host_split.{p}.json") for p in ("bfp8", "bfp4-experts")}
ops = {p: L(f"out/decode_device_ops.{p}.json") for p in ("bfp8", "bfp4-experts")}
BEST = 396.3  # lm_head GEMV of this step, GB/s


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
    {"rank": 1, "lever": "expert gate and up fused into one [E, 2816, 1408] weight, one indexed sparse_matmul on 11x4 cores with fp32 accumulation",
     "expected_ms_saved": [0.7, 1.2], "basis": "measured microbench in round 2: 116.8 us bfp8 / 94.8 us bfp4 per layer against 2 x 70.7 / 2 x 67.5 us (perf/opt_round2/sparse_matmul_grid.*.hifi2_fp32.json); gate and up now take 3.52 ms of the step",
     "accuracy": "per-column bit-equal likely (fp32 accumulation); prefill must use the fused weight too or the expert weights double in DRAM; a new tensor cache"},
    {"rank": 2, "lever": "per-expert scale without the one-core gather: GatherCodegen on 1 core takes 14.5 us per layer (0.44 ms + 0.04 ms gaps per step); an embedding lookup of the ids, or the scale folded into the routing softmax",
     "expected_ms_saved": [0.2, 0.4], "basis": "guess, from the 0.48 ms the gather takes", "accuracy": "same bf16 products if the scale is looked up, not folded"},
    {"rank": 3, "lever": "attention one-core ops: NLPCreateQKVHeads (14.6 us), q/k/v norms with their height-sharded conversions, rotary (8.4 us x 2), paged cache update (10 us x 2) per layer",
     "expected_ms_saved": [0.5, 1.0], "basis": "guess; these ops and their op-to-op gaps take about 2.2 ms of the step", "accuracy": "layout-only for the conversions; multi-core norms reduce in another order"},
    {"rank": 4, "lever": "the router top-k: TopK on 1 core is 24.7 us per layer (0.74 ms per step) for 128 scores",
     "expected_ms_saved": [0.3, 0.6], "basis": "guess", "accuracy": "must keep the fp32 ids, which now match fp64 on 200 of 200 rows"},
    {"rank": 5, "lever": "the residual kept sharded across layers (layer output to the next layer input), and expert/MLP outputs written sharded",
     "expected_ms_saved": [0.1, 0.3], "basis": "inferred: 30 ShardedToInterleaved and 30 InterleavedToSharded at layer boundaries, about 4 us each with gaps", "accuracy": "bit-identical (layout only)"},
    {"rank": 6, "lever": "lm_head 1-row config or DRAM-sharded weight (3.73 ms at 396 GB/s)", "expected_ms_saved": [0.1, 0.3],
     "basis": "inferred: the DRAM-sharded 8192 x 2816 GEMV reached 432 GB/s (round 2 dense_gemv_grid.bfp8.json); a second 1.48 GB copy may not fit beside the cache",
     "accuracy": "changes the K order of the logits the top-1 gates read"},
]
out = {"date": "2026-12-12", "platform": "wavefive-r7-9700x (../platform.json)", "tt_metal": "18b718f8",
       "repo_head_profiled": "9840a75", "sample": before["sample"], "how": before["how"],
       "kept_levers": ["055eb9d expert decode on the 8 routed experts (indexed sparse_matmul, compact outputs, no transposes)",
                       "4b2837b decoder layer residual kept width-sharded between the decode norms (same outputs)",
                       "9840a75 router decode: top 8 of the fp32 scores with a softmax over the 8, norm on the sharded residual"],
       "rejected": ["logits softcap after taking the row (row-major 477 us, one-row tilize 525 us, against 330 us now), or one fused unary_chain (155 us, but 230508 of 262144 logits change by up to 0.25 with a higher max error against fp32, 0.230 against 0.195); no contract run (jobs/opt_round3/softcap_probe.py, perf/opt_round3/softcap_probe*.log)"],
       "host_split": {p: {k: host[p][k] for k in ("host_split_synced", "production_step", "back_to_back_replay_ms", "readback_alone", "logits_device")} for p in host},
       "device_step": {p: ops[p]["step"] for p in ops}, "matmuls": {p: ops[p]["matmuls"] for p in ops},
       "roofline": {p: roof(p) for p in ops},
       "before": {p: {"production_step_p50_ms": before["host_split"][p]["production_step"]["p50_ms"],
                      "device_step_ms": before["host_split"][p]["back_to_back_replay_ms"]["p50_ms"],
                      "kernel_ms": before["device_step"][p]["kernel_ms"],
                      "share_of_spec_roofline_device": before["roofline"][p]["share_of_spec_roofline_device"],
                      "share_of_spec_roofline_end_to_end": before["roofline"][p]["share_of_spec_roofline_end_to_end"]} for p in ops},
       "repeat": {"report": name, "equal_to_committed_except_timing": repeat_equal},
       "limiter": "No single op bounds the step. Of 22.8 ms kernel time (bfp8): expert sparse_matmul 5.0 ms (287 to 347 GB/s), dense matmul 4.9 ms (346 to 367 GB/s), lm_head 3.7 ms (396 GB/s), norms 1.95 ms, eltwise 1.8 ms, layout 1.7 ms (+0.7 ms gaps), attention 1.4 ms, routing 0.9 ms; 2233 ops leave 1.9 ms of op-to-op gaps. The 634 one-core ops (top-k, gather, the attention head ops, rotary, q/k norms) take 4.0 ms of kernel time and 0.9 ms of gaps.",
       "levers_ranked": levers}
json.dump(out, open(P + "/decode_profile_round3_2026-12-12.json", "w"), indent=1)
for p in ops:
    for k in ("decode_host_split", "decode_device_ops"):
        shutil.copy(f"out/{k}.{p}.json", f"{P}/{k}.{p}.round3.json")
    shutil.copy(f"out/decode_device_ops.{p}.csv", f"{P}/decode_device_ops.{p}.round3.csv")
shutil.copy(f"repeat/{name}", f"{P}/opt_round3/repeat.{name}")
for p in out["roofline"]:
    print(p, out["roofline"][p], out["before"][p])
print("repeat equal", repeat_equal)
