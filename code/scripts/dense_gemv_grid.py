"""Decode-shape dense matmuls (one token, bfloat8_b weights in interleaved DRAM, as the 26B-A4B decode step runs
them) under the default ttnn program config, 1D multicast configs on wider or narrower grids with deeper K blocks
(in0_block_w), and the upstream DRAM-sharded config: time per call (one metal trace of --calls calls, replayed),
whether the output equals the default config's bit for bit, and each config's error against an fp32 host matmul of
the same (dequantized) weights. Random weights; only the program config (and, for DRAM-sharded, the weight and
activation placement) changes between rows of one shape.

  flock ~/.p150.lock python code/scripts/dense_gemv_grid.py --out dense_gemv_grid.json
  flock ~/.p150.lock python code/scripts/dense_gemv_grid.py --router --out router_grid.json   # bf16 router
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

# (name, K, N): sliding o_proj, global o_proj, shared-MLP down, shared-MLP gate+up
SHAPES = [("o_proj_sliding", 4096, 2816), ("o_proj_global", 8192, 2816), ("shared_down", 2112, 2816),
          ("shared_gate_up", 2816, 4224)]
GRID_X = 11
# The compute kernel config ttnn.linear picks when it is given no program config (HiFi2, packer L1 accumulation,
# 16-bit dest: bit-equal to the default rows), and the same with fp32 dest accumulation.
COMPUTE = {"hifi2": False, "hifi2_fp32": True}


# --router: the MoE router projection as the package runs it (tt_medgemma2/tt/router.py): bf16 weights, fp32
# output, HiFi4 with fp32 dest accumulation and no packer L1 accumulation
ROUTER = ("router", 2816, 128)


def one_d(grid: tuple[int, int], k: int, n: int, in0_block_w: int):
    import ttnn

    cores, n_tiles = grid[0] * grid[1], n // 32
    if n_tiles % cores or (k // 32) % in0_block_w:
        raise ValueError((grid, k, n, in0_block_w))
    pcn = n_tiles // cores
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(*grid), in0_block_w=in0_block_w, out_subblock_h=1,
        out_subblock_w=max(w for w in (1, 2, 4) if pcn % w == 0), out_block_h=1, out_block_w=pcn, per_core_M=1,
        per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=True)


def nrmse(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got - ref).norm() / ref.norm())


def timed(mesh, call, calls: int) -> tuple[torch.Tensor, float]:
    import ttnn

    out = call()
    host = ttnn.to_torch(out).float()
    out.deallocate(True)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(calls):
        call().deallocate(True)
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    t = time.perf_counter()
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    us = 1e6 * (time.perf_counter() - t) / calls
    ttnn.release_trace(mesh, trace)
    return host, us


def router_rows(mesh, calls: int) -> list[dict]:
    import ttnn

    name, k, n = ROUTER
    xt, wt = torch.randn(1, 1, 1, k), torch.randn(1, 1, k, n) * 0.02
    x = ttnn.from_torch(xt, device=mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    w = ttnn.from_torch(wt, device=mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    fp32 = ttnn.to_torch(x).float().reshape(1, k) @ ttnn.to_torch(w).float().reshape(k, n)
    ckc = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)
    cases = [("package router (default program config)", None, None)]
    for cores in (4, 2, 1):
        for bw in (d for d in range(1, k // 32 + 1) if (k // 32) % d == 0 and d in (1, 2, 4, 8, 11, 22, 44, 88)):
            cases.append((f"1d {cores}x1 in0_block_w={bw}", one_d((cores, 1), k, n, bw), (cores, bw)))
    rows, ref = [], None
    for cname, pc, meta in cases:
        kw = {"program_config": pc} if pc is not None else {}
        try:
            host, us = timed(mesh, lambda: ttnn.linear(x, w, compute_kernel_config=ckc, dtype=ttnn.float32, **kw),
                             calls)
        except Exception as e:  # a config the op rejects is a result, not a crash of the sweep
            rows.append({"shape": name, "config": cname, "error": str(e).splitlines()[0][:200]})
            print(json.dumps(rows[-1]), flush=True)
            continue
        host = host.reshape(-1, n)[:1]
        row = {"shape": name, "k": k, "n": n, "config": cname, "us_per_call": round(us, 1),
               "nrmse_vs_fp32": round(nrmse(host, fp32), 8)}
        if meta:
            row["cores"], row["in0_block_w"] = meta
        if ref is None:
            ref = host
        else:
            row["equals_default"] = bool(torch.equal(host, ref))
            row["max_abs_diff_vs_default"] = float((host - ref).abs().max())
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calls", type=int, default=100)
    ap.add_argument("--router", action="store_true", help="sweep the router projection instead (see ROUTER)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import ttnn
    from models.demos.gemma4.tt import dram_sharded as ds

    torch.manual_seed(0)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), trace_region_size=20_000_000)
    report = {"dtype": "bf16" if a.router else "bfp8", "calls": a.calls, "rows": []}
    try:
        if a.router:
            report["rows"] = router_rows(mesh, a.calls)
        for name, k, n in [] if a.router else SHAPES:
            xt = torch.randn(1, 1, 1, k)
            wt = torch.randn(1, 1, k, n) * 0.02
            x = ttnn.from_torch(xt, device=mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            w = ttnn.from_torch(wt, device=mesh, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
            wq = ttnn.to_torch(w).float().reshape(k, n)
            fp32 = xt.reshape(1, k) @ wq
            cases = [("default", lambda: ttnn.linear(x, w), None)]
            kt = k // 32
            for cname, fp32_acc in COMPUTE.items():
                ckc = ttnn.init_device_compute_kernel_config(
                    mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                    fp32_dest_acc_en=fp32_acc, packer_l1_acc=True)
                cases.append((f"default grid {cname}", lambda ckc=ckc: ttnn.linear(x, w, compute_kernel_config=ckc),
                              None))
                for rows in (8, 4, 2, 1):
                    grid = (GRID_X, rows)
                    if (n // 32) % (GRID_X * rows):
                        continue
                    for bw in (d for d in range(2, 33) if kt % d == 0):
                        pc = one_d(grid, k, n, bw)
                        cases.append((f"1d {GRID_X}x{rows} in0_block_w={bw} {cname}",
                                      lambda pc=pc, ckc=ckc: ttnn.linear(x, w, program_config=pc,
                                                                         compute_kernel_config=ckc),
                                      (GRID_X * rows, bw)))
            if ds.can_dram_shard(k, n, dtype=ttnn.bfloat8_b):
                wd = ttnn.from_torch(wt, device=mesh, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
                                     memory_config=ds.weight_memcfg(k, n))
                act = ds.activation_memcfg(k, n)
                pc = ds.decode_progcfg(32, k, n, dtype=ttnn.bfloat8_b)

                def dram(pc=pc):
                    xs = ttnn.to_memory_config(x, act)
                    o = ttnn.linear(xs, wd, program_config=pc, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG)
                    xs.deallocate(True)
                    r = ttnn.to_memory_config(o, ttnn.DRAM_MEMORY_CONFIG)
                    o.deallocate(True)
                    return r

                cases.append((f"dram_sharded in0_block_w={pc.in0_block_w}", dram, (ds._decode_core_grid(k, n)[2], pc.in0_block_w)))
            ref = None
            for cname, call, meta in cases:
                try:
                    out = call()
                except Exception as e:  # a config the op rejects is a result, not a crash of the sweep
                    row = {"shape": name, "k": k, "n": n, "config": cname, "error": str(e).splitlines()[0][:200]}
                    report["rows"].append(row)
                    print(json.dumps(row), flush=True)
                    continue
                host = ttnn.to_torch(out).float().reshape(-1, n)[:1]
                out.deallocate(True)
                trace = ttnn.begin_trace_capture(mesh, cq_id=0)
                for _ in range(a.calls):
                    call().deallocate(True)
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                t = time.perf_counter()
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                us = 1e6 * (time.perf_counter() - t) / a.calls
                ttnn.release_trace(mesh, trace)
                row = {"shape": name, "k": k, "n": n, "config": cname, "us_per_call": round(us, 1),
                       "gb_per_s": round(k * n * 1.0625 / us / 1e3, 1), "nrmse_vs_fp32": round(nrmse(host, fp32), 6)}
                if meta:
                    row["cores"], row["in0_block_w"] = meta
                if ref is None:
                    ref = host
                else:
                    row["equals_default"] = bool(torch.equal(host, ref))
                    row["max_abs_diff_vs_default"] = float((host - ref).abs().max())
                report["rows"].append(row)
                print(json.dumps(row), flush=True)
            for t in (x, w):
                t.deallocate(True)
    finally:
        ttnn.close_mesh_device(mesh)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
