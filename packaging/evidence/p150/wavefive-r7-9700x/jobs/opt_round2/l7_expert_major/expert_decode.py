"""The expert decode forward (one token): upstream `models/demos/gemma4/tt/experts/decode.py::decode_forward` with
two changes to its three sparse_matmuls, the program config and the compute kernel config.

Program config. Upstream `_build_sparse_matmul_config` looks for a divisor of the output tiles on an 8x8 grid and
always uses one K tile per block (`in0_block_w=1`). For the 26B-A4B gate and up projections (K 2816, N 704 = 22
tiles) that is 2 cores and 88 K blocks per expert, and the call is bound by the per-block synchronization, not by
DRAM: 11 times the cores alone, or bfloat4_b weights, leave it at about 560 us. Here gate and up run on 11x2 cores
with all 88 K tiles in one block, and down (K 704, N 2816 = 88 tiles) on 11x8 cores with 11 K tiles per block.

Compute config. Upstream passes none, so the op runs LoFi with 16-bit dest accumulation, and the error grows with
the block width (gate/up against an fp32 matmul of the same weights: 0.0232 at width 1, 0.0184 at 8, 0.0325 at 88).
HiFi2 with fp32 dest accumulation gives 0.0044 at every width at the same speed, so gate/up takes 71 us instead of
the 130 us of width 8 (`packaging/evidence/p150/wavefive-r7-9700x/perf/opt_round2/sparse_matmul_grid.*.json`).
fp32 dest accumulation halves the dest on Blackhole and upstream keeps it off in the expert prefill (tt-metal
#49068); these decode matmuls use 1x1 output subblocks, and their outputs match fp32 to the numbers above.

`PLAN` maps a projection to (grid rows on the 11-wide worker grid, K tiles per block). A shape the plan does not tile
exactly gets the upstream program config.
"""

from __future__ import annotations

TILE = 32
GRID_X = 11
PLAN: dict[str, tuple[int, int]] = {"gate_up": (2, 88), "down": (8, 11)}


def program_config(role: str, m: int, k: int, n: int):
    import ttnn
    from models.demos.gemma4.tt.experts.decode import _build_sparse_matmul_config

    rows, block = PLAN[role]
    cores, n_tiles, k_tiles = GRID_X * rows, n // TILE, k // TILE
    if n % TILE or k % TILE or n_tiles % cores or k_tiles % block:
        return _build_sparse_matmul_config(m, n)
    per_core_n = n_tiles // cores
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(GRID_X, rows), in0_block_w=block, out_subblock_h=1,
        out_subblock_w=1, out_block_h=1, out_block_w=per_core_n, per_core_M=max(32, m) // 32,
        per_core_N=per_core_n, fuse_batch=False, fused_activation=None, mcast_in0=True)


def compute_config(device):
    import ttnn

    return ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                  math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)


def decode_forward(hidden_states, routing_weights, weights, config, mesh_config=None, mesh_device=None,
                   ccl_manager=None, layout: str = "expert_major"):
    import ttnn
    from models.demos.gemma4.tt.ccl import ccl_allreduce
    from models.demos.gemma4.tt.experts.operations import apply_geglu

    batch = hidden_states.shape[2]
    e, h, top_k = config.num_experts, config.hidden_size, config.top_k
    width = weights.intermediate_size_per_device
    sparsity = ttnn.to_layout(routing_weights, ttnn.ROW_MAJOR_LAYOUT)
    ckc = compute_config(hidden_states.device())

    def sparse(x, w, pc, a_sparse=False):
        return ttnn.sparse_matmul(x, w, sparsity=sparsity, nnz=top_k, memory_config=ttnn.L1_MEMORY_CONFIG,
                                  output_tile=ttnn.Tile([32, 32]), program_config=pc, compute_kernel_config=ckc,
                                  is_input_a_sparse=a_sparse, dtype=ttnn.bfloat16)

    gate_up = program_config("gate_up", batch, h, width)
    down_pc = program_config("down", batch, width, h)
    if layout == "expert_major" and batch == 1:
        def per_expert(t):
            return ttnn.reshape(t, (1, e, 1, t.shape[-1]))

        act = apply_geglu(per_expert(sparse(hidden_states, weights.gate_proj, gate_up)),
                          per_expert(sparse(hidden_states, weights.up_proj, gate_up)))
        down = sparse(act, weights.down_proj, down_pc, a_sparse=True)
        out = ttnn.mul(down, ttnn.reshape(routing_weights, (1, e, 1, 1)))
        out = ttnn.experimental.fast_reduce_nc(out, dims=[1])
    else:
        def per_expert(t):
            n = t.shape[-1]
            t = ttnn.transpose(ttnn.reshape(t, (batch, e, 1, n)), 1, 2)
            return ttnn.reshape(t, (batch, e, n))

        act = apply_geglu(per_expert(sparse(hidden_states, weights.gate_proj, gate_up)),
                          per_expert(sparse(hidden_states, weights.up_proj, gate_up)))
        act = ttnn.reshape(ttnn.transpose(act, 1, 0), (1, e, batch, act.shape[-1]))
        down = sparse(act, weights.down_proj, down_pc, a_sparse=True)
        out = ttnn.reshape(ttnn.permute(down, (0, 2, 1, 3)), (batch, e, h))
        out = ttnn.mul(out, ttnn.reshape(routing_weights, (batch, e, 1)))
        out = ttnn.unsqueeze_to_4D(ttnn.sum(out, dim=1))
    out = ttnn.reshape(out, (1, 1, batch, h), (1, 1, max(32, batch), h))
    if mesh_config is not None and mesh_config.tp > 1:
        out = ccl_allreduce(out, mesh_config, ccl_manager)
    return out


def install() -> None:
    import models.demos.gemma4.tt.experts as experts

    experts.decode_forward = decode_forward
