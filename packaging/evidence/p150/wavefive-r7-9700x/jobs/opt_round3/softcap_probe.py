"""Softcap on the 32-row logits tile then take row 0, against taking row 0 first and softcapping it in other layouts:
bit equality and device time (trace of 20 calls)."""
import json, time, torch, ttnn
V, CAP = 262144, 30.0
mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), trace_region_size=50_000_000)
def cap(x):
    x = ttnn.mul(x, 1.0 / CAP); x = ttnn.tanh(x); return ttnn.mul(x, CAP)
def row(t):
    return ttnn.untilize_with_unpadding(t, output_tensor_end=(0, 0, 0, V - 1))
def chain(t):
    U = ttnn.UnaryOpType
    return ttnn.unary_chain(t, [ttnn.UnaryWithParam(U.MUL_UNARY_SFPU, 1.0 / CAP), ttnn.UnaryWithParam(U.TANH),
                                ttnn.UnaryWithParam(U.MUL_UNARY_SFPU, CAP)])
variants = {
    "tile_then_row": lambda t: row(cap(t)),
    "chain_then_row": lambda t: row(chain(t)),
}
out = {}
try:
    torch.manual_seed(0)
    t = ttnn.from_torch(torch.randn(1, 1, 32, V) * 20, device=mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    ref = None
    for name, fn in variants.items():
        try:
            o = ttnn.to_torch(fn(t)).float().reshape(-1)[:V]
            if ref is None: ref = o
            res = {"equal": bool(torch.equal(o, ref)), "max_diff": float((o - ref).abs().max())}
            fn(t)
            tr = ttnn.begin_trace_capture(mesh, cq_id=0)
            for _ in range(20): fn(t)
            ttnn.end_trace_capture(mesh, tr, cq_id=0)
            ttnn.execute_trace(mesh, tr, cq_id=0, blocking=True)
            s = time.perf_counter(); ttnn.execute_trace(mesh, tr, cq_id=0, blocking=True)
            res["us"] = round(1e6 * (time.perf_counter() - s) / 20, 1)
            ttnn.release_trace(mesh, tr)
        except Exception as e:
            res = {"error": str(e).splitlines()[0][:200]}
        out[name] = res
        print(name, json.dumps(res), flush=True)
        if name == 'chain_then_row' and 'error' not in res:
            o = ttnn.to_torch(fn(t)).float().reshape(-1)[:V]; f = torch.tanh(ttnn.to_torch(t).float()[0,0,0] / CAP) * CAP
            print('err_vs_fp32 chain', float((o - f).abs().max()), 'sep', float((ref - f).abs().max()), 'ndiff', int((o != ref).sum()), flush=True)
finally:
    ttnn.close_mesh_device(mesh)
