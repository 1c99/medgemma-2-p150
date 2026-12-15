"""The one-token router after its projection, on the p150: the time of each variant of the router norm and of the
top-k tail (one metal trace of --calls calls, replayed), and how often the variants agree on the expert ids and the
bf16 weights over --trials random score rows.

norm: the router's RMSNorm (no weight) on the [1, 1, 1, 2816] residual, plain (interleaved, as upstream for a norm
without weight) against width-sharded on the 11x8 grid of the layer norms plus the conversion back to interleaved.

tail: fp32 softmax over the 128 scores, top-k, sum and divide (the package router), against top-k of the scores and a
softmax over the k values (the same weights in exact arithmetic: softmax then renormalizing the top k equals a softmax
over the top-k scores).

  flock ~/.p150.lock python code/scripts/router_tail_bench.py --out router_tail.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

E, TOP_K, HIDDEN = 128, 8, 2816


def tail_softmax_topk(scores, ckc):
    import ttnn

    probs = ttnn.softmax(scores, dim=-1, compute_kernel_config=ckc, numeric_stable=True)
    values, indices = ttnn.topk(probs, k=TOP_K, dim=-1)
    values = ttnn.div(values, ttnn.sum(values, dim=-1, keepdim=True))
    return indices, ttnn.typecast(values, ttnn.bfloat16)


def tail_topk_softmax(scores, ckc):
    import ttnn

    values, indices = ttnn.topk(scores, k=TOP_K, dim=-1)
    weights = ttnn.softmax(values, dim=-1, compute_kernel_config=ckc, numeric_stable=True)
    return indices, ttnn.typecast(weights, ttnn.bfloat16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calls", type=int, default=30)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import ttnn

    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), trace_region_size=20_000_000)
    ckc = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)
    report = {"calls": a.calls, "trials": a.trials}
    try:
        def dev(t, dtype=ttnn.bfloat16):
            return ttnn.from_torch(t, device=mesh, dtype=dtype, layout=ttnn.TILE_LAYOUT)

        grid = ttnn.CoreGrid(x=11, y=8)
        memcfg = ttnn.create_sharded_memory_config(shape=(32, HIDDEN // 88), core_grid=grid,
                                                   strategy=ttnn.ShardStrategy.WIDTH,
                                                   orientation=ttnn.ShardOrientation.ROW_MAJOR,
                                                   use_height_and_width_as_shard_shape=True)
        pc = ttnn.LayerNormShardedMultiCoreProgramConfig(compute_with_storage_grid_size=[11, 8], subblock_w=1,
                                                         block_h=1, block_w=1, inplace=False)

        def norm_plain(x):
            return ttnn.rms_norm(x, epsilon=1e-6)

        def norm_sharded(x):
            sh = ttnn.to_memory_config(x, memcfg)
            out = ttnn.rms_norm(sh, epsilon=1e-6, program_config=pc)
            sh.deallocate(True)
            return ttnn.sharded_to_interleaved(out, ttnn.DRAM_MEMORY_CONFIG)

        def timed(fn, *args):
            fn(*args)
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            for _ in range(a.calls):
                fn(*args)
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            reps = []
            for _ in range(5):
                t = time.perf_counter()
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                reps.append(1e6 * (time.perf_counter() - t) / a.calls)
            ttnn.release_trace(mesh, trace)
            return round(sorted(reps)[2], 2)

        torch.manual_seed(0)
        x_host = (torch.randn(1, 1, 1, HIDDEN) * 3).to(torch.bfloat16)
        x = dev(x_host)
        plain, sharded = (ttnn.to_torch(f(x)).float().reshape(-1)[:HIDDEN] for f in (norm_plain, norm_sharded))
        ref = x_host.float().reshape(-1) * torch.rsqrt(x_host.float().pow(2).mean() + 1e-6)
        report["norm"] = {
            "plain_us": timed(norm_plain, x), "sharded_with_conversions_us": timed(norm_sharded, x),
            "plain_equals_sharded": bool(torch.equal(plain, sharded)),
            "max_abs_diff": float((plain - sharded).abs().max()),
            "plain_max_err_vs_fp32": float((plain - ref).abs().max()),
            "sharded_max_err_vs_fp32": float((sharded - ref).abs().max())}
        print(json.dumps(report["norm"]), flush=True)

        scores = dev(torch.randn(1, 1, 1, E), ttnn.float32)
        report["tail_us"] = {"softmax_topk_sum_div": timed(tail_softmax_topk, scores, ckc),
                             "topk_softmax_k": timed(tail_topk_softmax, scores, ckc)}
        print(json.dumps(report["tail_us"]), flush=True)

        names = ("softmax_topk_sum_div", "topk_softmax_k")
        agree = {n: {"same_id_set_as_fp64": 0, "same_order_as_fp64": 0, "weight_max_rel_err_vs_fp64": 0.0}
                 for n in names}
        same_ids = same_weights = 0
        for t in range(a.trials):
            torch.manual_seed(1000 + t)
            s_host = torch.randn(1, 1, 1, E) * 1.5
            s = dev(s_host, ttnn.float32)
            p64 = torch.softmax(s_host.double().reshape(-1), dim=-1)
            top = p64.topk(TOP_K)
            w64 = top.values / top.values.sum()
            got = {}
            for n, f in zip(names, (tail_softmax_topk, tail_topk_softmax)):
                i, w = (ttnn.to_torch(v).reshape(-1)[:TOP_K] for v in f(s, ckc))
                got[n] = (i.long(), w.float())
                agree[n]["same_id_set_as_fp64"] += set(i.long().tolist()) == set(top.indices.tolist())
                agree[n]["same_order_as_fp64"] += torch.equal(i.long(), top.indices)
                if torch.equal(i.long(), top.indices):
                    err = float(((w.double() - w64).abs() / w64).max())
                    agree[n]["weight_max_rel_err_vs_fp64"] = max(agree[n]["weight_max_rel_err_vs_fp64"], err)
            same_ids += torch.equal(got[names[0]][0], got[names[1]][0])
            same_weights += torch.equal(got[names[0]][0], got[names[1]][0]) and torch.equal(got[names[0]][1],
                                                                                             got[names[1]][1])
        report["agreement"] = {"variants_same_ids_in_order": same_ids, "variants_same_ids_and_bf16_weights": same_weights,
                               **agree}
        print(json.dumps(report["agreement"]), flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
