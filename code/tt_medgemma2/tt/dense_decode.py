"""Program and compute configs for the one-token dense matmuls of decode: attention o_proj and the shared-MLP gate+up
and down projections.

Upstream calls `ttnn.linear(x, w)` without a config for these, and ttnn then runs them on one core per output tile
with 2 K tiles per block, HiFi2 and 16-bit dest accumulation: 135 to 140 GB/s for the o_proj and shared-MLP down
GEMVs, against 360 GB/s for the QKV GEMVs of the same step. With fewer cores, deeper K blocks and fp32 dest
accumulation they read their weights at 340 to 380 GB/s, and the error against an fp32 matmul of the same weights
falls from 0.009 to 0.015 to about 0.0047 (`packaging/evidence/p150/wavefive-r7-9700x/perf/opt_round2/
dense_gemv_grid.bfp8.json`). Prefill (more than one activation row) and every other shape keep the upstream call.

`install` swaps the `ttnn` the upstream attention-operations and shared-MLP modules see for a view of ttnn whose
`linear` applies `PLAN`; every other attribute is ttnn's own.
"""

from __future__ import annotations

TILE = 32
GRID_X = 11
# (K, N) -> (grid rows on the 11-wide worker grid, K tiles per block), measured best of the sweep
PLAN: dict[tuple[int, int], tuple[int, int]] = {
    (4096, 2816): (2, 8),  # sliding-attention o_proj
    (8192, 2816): (8, 8),  # global-attention o_proj
    (2112, 2816): (4, 6),  # shared-MLP down
    (2816, 4224): (4, 4),  # shared-MLP gate+up
}


def program_config(k: int, n: int):
    """The planned 1D config of a one-row [1, k] x [k, n] matmul, or None for a shape without a plan."""
    import ttnn

    if (k, n) not in PLAN:
        return None
    rows, block = PLAN[(k, n)]
    per_core_n = n // TILE // (GRID_X * rows)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(GRID_X, rows), in0_block_w=block, out_subblock_h=1,
        out_subblock_w=max(w for w in (1, 2, 4) if per_core_n % w == 0), out_block_h=1, out_block_w=per_core_n,
        per_core_M=1, per_core_N=per_core_n, fuse_batch=True, fused_activation=None, mcast_in0=True)


class _Ttnn:
    def __init__(self, ttnn):
        self._ttnn = ttnn

    def __getattr__(self, name):
        return getattr(self._ttnn, name)

    def linear(self, x, w, **kw):
        ttnn = self._ttnn
        rows = 1
        for i in range(len(x.shape) - 1):
            rows *= x.shape[i]
        pc = program_config(int(w.shape[-2]), int(w.shape[-1])) if rows == 1 else None
        if pc is None or "program_config" in kw or "compute_kernel_config" in kw:
            return ttnn.linear(x, w, **kw)
        ckc = ttnn.init_device_compute_kernel_config(x.device().arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                     math_approx_mode=False, fp32_dest_acc_en=True,
                                                     packer_l1_acc=True)
        return ttnn.linear(x, w, program_config=pc, compute_kernel_config=ckc, **kw)


def install() -> None:
    import ttnn
    import models.demos.gemma4.tt.attention.operations as operations
    import models.demos.gemma4.tt.shared_mlp as shared_mlp

    for mod in (operations, shared_mlp):
        if not isinstance(mod.ttnn, _Ttnn):
            mod.ttnn = _Ttnn(ttnn)
