"""Decode-shape expert sparse_matmul on the p150 under the upstream program config, wider core grids and deeper K
blocks (in0_block_w): time per call (one metal trace of --calls calls, replayed, so host dispatch is not in it),
whether the output equals the upstream config's bit for bit, and each config's error against an fp32 host matmul of
the same (dequantized) weights over the 8 active experts. Random weights in the MoE shapes (128 experts, 8 active,
hidden 2816, expert width 704); only the program config changes between rows of one op.

  flock ~/.p150.lock python code/scripts/sparse_matmul_grid.py --out sparse_matmul_grid.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

E, TOP_K, HIDDEN, WIDTH = 128, 8, 2816, 704


def config(grid: tuple[int, int], n: int, in0_block_w: int = 1):
    import ttnn

    cores = grid[0] * grid[1]
    tiles = n // 32
    if tiles % cores:
        raise ValueError(f"{tiles} tiles over {cores} cores")
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(*grid), in0_block_w=in0_block_w, out_subblock_h=1,
        out_subblock_w=1, out_block_h=1, out_block_w=tiles // cores, per_core_M=1, per_core_N=tiles // cores,
        fuse_batch=False, fused_activation=None, mcast_in0=True)


# name -> (math fidelity, fp32_dest_acc_en, packer_l1_acc); "default" passes no compute kernel config
COMPUTE = {"default": None, "hifi2_fp32": ("HiFi2", True, True), "lofi_fp32": ("LoFi", True, True),
           "hifi2": ("HiFi2", False, True)}


def compute_config(mesh, name: str):
    import ttnn

    if COMPUTE[name] is None:
        return None
    fidelity, fp32, l1 = COMPUTE[name]
    return ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=getattr(ttnn.MathFidelity, fidelity),
                                                  math_approx_mode=False, fp32_dest_acc_en=fp32, packer_l1_acc=l1)


def upstream_grid(n: int) -> tuple[int, int]:
    from models.demos.gemma4.tt.experts.decode import _build_sparse_matmul_config

    g = _build_sparse_matmul_config(1, n).compute_with_storage_grid_size
    return int(g.x), int(g.y)


def nrmse(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got - ref).norm() / ref.norm())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calls", type=int, default=60)
    ap.add_argument("--dtype", default="bfp8", choices=("bfp8", "bfp4"))
    ap.add_argument("--compute", default="default", choices=sorted(COMPUTE),
                    help="compute kernel config of every row (default: none passed, as upstream)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import ttnn
    from models.demos.gemma4.tt.experts.decode import _build_sparse_matmul_config

    torch.manual_seed(0)
    wdtype = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[a.dtype]
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), trace_region_size=20_000_000)
    report = {"dtype": a.dtype, "compute": a.compute, "calls": a.calls, "rows": []}
    ckc = compute_config(mesh, a.compute)
    try:
        g = mesh.compute_with_storage_grid_size()
        report["device_grid"] = [int(g.x), int(g.y)]

        def dev(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
            return ttnn.from_torch(t, device=mesh, dtype=dtype, layout=layout)

        dense = torch.zeros(1, 1, 1, E)
        dense[0, 0, 0, torch.randperm(E)[:TOP_K]] = torch.rand(TOP_K) + 0.1
        sparsity = dev(dense, layout=ttnn.ROW_MAJOR_LAYOUT)
        x = dev(torch.randn(1, 1, 1, HIDDEN))
        mid = dev(torch.randn(1, E, 1, WIDTH))
        w_up = dev(torch.randn(1, E, HIDDEN, WIDTH) * 0.02, wdtype)
        w_gu = dev(torch.randn(1, E, HIDDEN, 2 * WIDTH) * 0.02, wdtype)
        w_down = dev(torch.randn(1, E, WIDTH, HIDDEN) * 0.02, wdtype)

        active = dense.reshape(-1).nonzero().flatten()
        xa, ma = ttnn.to_torch(x).float().reshape(1, HIDDEN), ttnn.to_torch(mid).float().reshape(E, 1, WIDTH)
        wu, wg, wd = (ttnn.to_torch(w)[0, active].float() for w in (w_up, w_gu, w_down))
        fp32 = {"gate_or_up": (xa @ wu).reshape(TOP_K, -1), "gate_up_fused": (xa @ wg).reshape(TOP_K, -1),
                "down": (ma[active] @ wd).reshape(TOP_K, -1)}
        g_up, g_down = upstream_grid(WIDTH), upstream_grid(HIDDEN)
        cases = [("gate_or_up", "upstream", x, w_up, False, _build_sparse_matmul_config(1, WIDTH)),
                 ("gate_or_up", "11x2", x, w_up, False, config((11, 2), WIDTH))]
        cases += [("gate_or_up", f"upstream grid, in0_block_w={b}", x, w_up, False, config(g_up, WIDTH, b))
                  for b in (2, 4, 8, 11, 22)]
        cases += [("gate_or_up", f"11x2, in0_block_w={b}", x, w_up, False, config((11, 2), WIDTH, b))
                  for b in (8, 11, 22, 44, 88)]
        cases += [("gate_up_fused", f"11x4, in0_block_w={b}", x, w_gu, False, config((11, 4), 2 * WIDTH, b))
                  for b in (1, 8, 11, 22, 44)]
        cases += [("down", "upstream", mid, w_down, True, _build_sparse_matmul_config(1, HIDDEN)),
                  ("down", "11x8", mid, w_down, True, config((11, 8), HIDDEN))]
        cases += [("down", f"upstream grid, in0_block_w={b}", mid, w_down, True, config(g_down, HIDDEN, b))
                  for b in (2, 11, 22)]
        cases += [("gate_or_up", f"11x1, in0_block_w={b}", x, w_up, False, config((11, 1), WIDTH, b))
                  for b in (22, 44, 88)]
        cases += [("down", f"11x{r}, in0_block_w={b}", mid, w_down, True, config((11, r), HIDDEN, b))
                  for r in (8, 4, 2, 1) for b in (11, 22)]
        reference = {}
        for op, name, a_in, w, a_sparse, pc in cases:
            def call():
                return ttnn.sparse_matmul(a_in, w, sparsity=sparsity, nnz=TOP_K, memory_config=ttnn.L1_MEMORY_CONFIG,
                                          output_tile=ttnn.Tile([32, 32]), program_config=pc, dtype=ttnn.bfloat16,
                                          is_input_a_sparse=a_sparse, compute_kernel_config=ckc)

            out = call()
            host = ttnn.to_torch(out).float()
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
            grid = pc.compute_with_storage_grid_size
            row = {"op": op, "config": name, "grid": [int(grid.x), int(grid.y)],
                   "cores": int(grid.x) * int(grid.y), "in0_block_w": pc.in0_block_w, "us_per_call": round(us, 1)}
            row["nrmse_vs_fp32"] = round(nrmse(host.reshape(E, -1)[active], fp32[op]), 6)
            if op in reference:
                row["equals_upstream"] = bool(torch.equal(host, reference[op]))
                row["max_abs_diff_vs_upstream"] = float((host - reference[op]).abs().max())
            elif name == "upstream":
                reference[op] = host
            report["rows"].append(row)
            print(json.dumps(row), flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
