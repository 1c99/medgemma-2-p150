"""The expert decode forward around its three sparse_matmuls, for one token: the upstream layout (each projection's
[1, E, 1, N] output transposed to [1, 1, E, N] for GeGLU, transposed back for down, down permuted and summed over the
experts) against keeping the [1, E, 1, N] layout throughout and summing over the experts with fast_reduce_nc. Time per
call of the whole forward (one metal trace of --calls calls, replayed), the output's error against an fp32 host
reference of the same (dequantized) weights, and whether the two variants give equal outputs. Random weights in the
MoE shapes, the package's matmul configs (`tt_medgemma2.tt.expert_decode`).

  flock ~/.p150.lock python code/scripts/expert_post_grid.py --out expert_post_grid.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

E, TOP_K, HIDDEN, WIDTH = 128, 8, 2816, 704


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calls", type=int, default=30)
    ap.add_argument("--dtype", default="bfp8", choices=("bfp8", "bfp4"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import ttnn

    from tt_medgemma2.tt import expert_decode

    torch.manual_seed(0)
    wdtype = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[a.dtype]
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), trace_region_size=50_000_000)
    report = {"dtype": a.dtype, "calls": a.calls, "rows": []}
    try:
        def dev(t, dtype=ttnn.bfloat16):
            return ttnn.from_torch(t, device=mesh, dtype=dtype, layout=ttnn.TILE_LAYOUT)

        dense = torch.zeros(1, 1, 1, E)
        dense[0, 0, 0, torch.randperm(E)[:TOP_K]] = torch.softmax(torch.randn(TOP_K), 0)
        routing = dev(dense)
        x = dev(torch.randn(1, 1, 1, HIDDEN))
        weights = SimpleNamespace(intermediate_size_per_device=WIDTH,
                                  gate_proj=dev(torch.randn(1, E, HIDDEN, WIDTH) * 0.03, wdtype),
                                  up_proj=dev(torch.randn(1, E, HIDDEN, WIDTH) * 0.03, wdtype),
                                  down_proj=dev(torch.randn(1, E, WIDTH, HIDDEN) * 0.03, wdtype))
        config = SimpleNamespace(num_experts=E, hidden_size=HIDDEN, top_k=TOP_K)

        active = dense.reshape(-1).nonzero().flatten()
        xa = ttnn.to_torch(x).float().reshape(1, HIDDEN)
        wg, wu, wd = (ttnn.to_torch(w)[0, active].float() for w in (weights.gate_proj, weights.up_proj,
                                                                    weights.down_proj))
        act = torch.nn.functional.gelu(xa @ wg) * (xa @ wu)
        fp32 = (dense.reshape(-1)[active].reshape(-1, 1, 1) * (act @ wd)).sum(0).reshape(-1)

        outs = {}
        for name, layout in (("upstream layout", "transpose"), ("expert-major layout", "expert_major")):
            def call():
                return expert_decode.decode_forward(x, routing, weights, config, layout=layout)

            out = call()
            host = ttnn.to_torch(out).float().reshape(-1)[:HIDDEN]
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
            row = {"variant": name, "us_per_call": round(us, 1),
                   "nrmse_vs_fp32": round(float((host - fp32).norm() / fp32.norm()), 6)}
            if outs:
                ref = next(iter(outs.values()))
                row["equals_upstream_layout"] = bool(torch.equal(host, ref))
                row["max_abs_diff_vs_upstream_layout"] = float((host - ref).abs().max())
            outs[name] = host
            report["rows"].append(row)
            print(json.dumps(row), flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
