"""One layer's MoE decode tail on the p150, from the router's fp32 probabilities to the expert output: the round 2 path
(dense [1, 1, 1, 128] routing by scatter, sparse_matmuls into 128-expert outputs, transposes, GeGLU and the weighted
sum over 128 slots) against the package path (`router` returns a `Route`, `expert_decode.decode_forward` gathers the
8 routed experts into compact outputs). Time per layer from one metal trace of --calls calls, replayed, and the two
outputs compared with each other and with an fp32 host computation of the same (dequantized) weights. Random weights
in the MoE shapes; same program and compute configs in both paths.

  flock ~/.p150.lock python code/scripts/expert_slots_bench.py --out expert_slots.bfp8.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

E, TOP_K, HIDDEN, WIDTH = 128, 8, 2816, 704


def dense_tail(probs, pes):
    """The round 2 router tail: top-k, normalize, scatter into 128 slots, per-expert scale."""
    import ttnn

    values, indices = ttnn.topk(probs, k=TOP_K, dim=-1)
    values = ttnn.div(values, ttnn.sum(values, dim=-1, keepdim=True))
    weights = ttnn.typecast(values, ttnn.bfloat16)
    zeros = ttnn.zeros_like(probs)
    dense = ttnn.scatter(ttnn.typecast(zeros, ttnn.bfloat16), dim=-1, index=indices, src=weights)
    return ttnn.mul(dense, pes)


def routed_tail(probs, pes):
    import ttnn

    from tt_medgemma2.tt.expert_decode import route

    values, indices = ttnn.topk(probs, k=TOP_K, dim=-1)
    values = ttnn.div(values, ttnn.sum(values, dim=-1, keepdim=True))
    return route(indices, ttnn.typecast(values, ttnn.bfloat16), pes)


def dense_forward(hidden_states, routing_weights, weights):
    """The round 2 expert decode forward (128-expert outputs)."""
    import ttnn
    from models.demos.gemma4.tt.experts.operations import apply_geglu

    from tt_medgemma2.tt.expert_decode import compute_config, program_config

    batch = 1
    sparsity = ttnn.to_layout(routing_weights, ttnn.ROW_MAJOR_LAYOUT)
    ckc = compute_config(hidden_states.device())

    def sparse(x, w, pc, a_sparse=False):
        return ttnn.sparse_matmul(x, w, sparsity=sparsity, nnz=TOP_K, memory_config=ttnn.L1_MEMORY_CONFIG,
                                  output_tile=ttnn.Tile([32, 32]), program_config=pc, compute_kernel_config=ckc,
                                  is_input_a_sparse=a_sparse, dtype=ttnn.bfloat16)

    def per_expert(t):
        n = t.shape[-1]
        t = ttnn.transpose(ttnn.reshape(t, (batch, E, 1, n)), 1, 2)
        return ttnn.reshape(t, (batch, E, n))

    gate_up = program_config("gate_up", batch, HIDDEN, WIDTH)
    act = apply_geglu(per_expert(sparse(hidden_states, weights.gate_proj, gate_up)),
                      per_expert(sparse(hidden_states, weights.up_proj, gate_up)))
    act = ttnn.reshape(ttnn.transpose(act, 1, 0), (1, E, batch, act.shape[-1]))
    down = sparse(act, weights.down_proj, program_config("down", batch, WIDTH, HIDDEN), a_sparse=True)
    out = ttnn.reshape(ttnn.permute(down, (0, 2, 1, 3)), (batch, E, HIDDEN))
    out = ttnn.mul(out, ttnn.reshape(routing_weights, (batch, E, 1)))
    out = ttnn.unsqueeze_to_4D(ttnn.sum(out, dim=1))
    return ttnn.reshape(out, (1, 1, batch, HIDDEN), (1, 1, 32, HIDDEN))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calls", type=int, default=30)
    ap.add_argument("--dtype", default="bfp8", choices=("bfp8", "bfp4"))
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import ttnn
    from models.demos.gemma4.tt.experts.operations import apply_geglu  # noqa: F401  (import check before the device)

    from tt_medgemma2.tt.expert_decode import decode_forward

    wdtype = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[a.dtype]
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), trace_region_size=60_000_000)
    report = {"dtype": a.dtype, "calls": a.calls, "seeds": []}
    try:
        def dev(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
            return ttnn.from_torch(t, device=mesh, dtype=dtype, layout=layout)

        torch.manual_seed(0)
        weights = SimpleNamespace(intermediate_size_per_device=WIDTH,
                                  gate_proj=dev(torch.randn(1, E, HIDDEN, WIDTH) * 0.02, wdtype),
                                  up_proj=dev(torch.randn(1, E, HIDDEN, WIDTH) * 0.02, wdtype),
                                  down_proj=dev(torch.randn(1, E, WIDTH, HIDDEN) * 0.02, wdtype))
        config = SimpleNamespace(num_experts=E, hidden_size=HIDDEN, top_k=TOP_K)
        ones = dev(torch.ones(1, 1, 1, E), layout=ttnn.ROW_MAJOR_LAYOUT)
        pes_host = (torch.rand(1, 1, 1, E) + 0.5).to(torch.bfloat16)
        pes = dev(pes_host)
        wg, wu, wd = (ttnn.to_torch(w).float()[0] for w in (weights.gate_proj, weights.up_proj, weights.down_proj))

        paths = {
            "dense": lambda x, p: dense_forward(x, dense_tail(p, pes), weights),
            "routed": lambda x, p: decode_forward(x, routed_tail(p, pes), weights, config, ones),
        }
        for seed in range(a.seeds):
            torch.manual_seed(100 + seed)
            x_host = torch.randn(1, 1, 1, HIDDEN).to(torch.bfloat16)
            probs_host = torch.softmax(torch.randn(1, 1, 1, E) * 2, dim=-1)
            x, probs = dev(x_host), dev(probs_host, ttnn.float32)
            row = {"seed": seed}
            outs = {}
            for name, fn in paths.items():
                outs[name] = ttnn.to_torch(fn(x, probs)).float().reshape(-1, HIDDEN)[0]
            top = probs_host.reshape(-1).topk(TOP_K)
            w = (top.values / top.values.sum()).to(torch.bfloat16).float() * pes_host.reshape(-1)[top.indices].float()
            xf = x_host.float().reshape(1, HIDDEN)
            ref = torch.zeros(HIDDEN)
            for e, we in zip(top.indices.tolist(), w.tolist()):
                g, u = xf @ wg[e], xf @ wu[e]
                ref += we * (torch.nn.functional.gelu(g, approximate="tanh") * u @ wd[e]).reshape(-1)
            for name, out in outs.items():
                row[f"{name}_nrmse_vs_fp32"] = round(float((out - ref).norm() / ref.norm()), 6)
            row["routed_equals_dense"] = bool(torch.equal(outs["routed"], outs["dense"]))
            row["max_abs_diff"] = float((outs["routed"] - outs["dense"]).abs().max())
            row["max_abs_out"] = float(outs["dense"].abs().max())
            report["seeds"].append(row)
            print(json.dumps(row), flush=True)

        x, probs = dev(torch.randn(1, 1, 1, HIDDEN)), dev(torch.softmax(torch.randn(1, 1, 1, E), dim=-1), ttnn.float32)
        report["us_per_layer"] = {}
        for name, fn in paths.items():
            fn(x, probs).deallocate(True)
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            for _ in range(a.calls):
                fn(x, probs).deallocate(True)
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            reps = []
            for _ in range(5):
                t = time.perf_counter()
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                reps.append(1e6 * (time.perf_counter() - t) / a.calls)
            ttnn.release_trace(mesh, trace)
            report["us_per_layer"][name] = round(sorted(reps)[2], 1)
            print(name, report["us_per_layer"][name], "us per layer", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
