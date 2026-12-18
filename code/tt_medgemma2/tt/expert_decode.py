"""The expert decode forward (one token), on the 8 routed experts only.

Upstream `models/demos/gemma4/tt/experts/decode.py::decode_forward` takes the dense [1, 1, 1, 128] routing weights,
runs its three sparse_matmuls into 128-expert outputs, and then works on all 128 slots: sparse_matmul zero-fills each
128-expert output before the call, four transposes move the expert axis, and GeGLU, the routing multiply and the sum
run over 128 rows of which 8 are non-zero. Here the router hands decode a `Route` (the top-k expert ids and their
weights) and the sparse_matmuls run in their indexed mode (`indices=`): each visits only the listed experts and
writes a compact [.., k, M, N] output, slot i for expert `indices[i]`, with no zero-fill. Gate and up come out as
[1, k, 1, width], which is the down projection's sparse input as it is, and the routing weights multiply the k down
outputs in the same slot order before the sum. Prefill keeps the dense routing.

Program config. Upstream `_build_sparse_matmul_config` looks for a divisor of the output tiles on an 8x8 grid and
always uses one K tile per block (`in0_block_w=1`). For the 26B-A4B gate and up projections (K 2816, N 704 = 22
tiles) that is 2 cores and 88 K blocks per expert, and the call is bound by the per-block synchronization, not by
DRAM. Here gate and up run on 11x2 cores with all 88 K tiles in one block, and down (K 704, N 2816 = 88 tiles) on
11x8 cores with 11 K tiles per block.

Compute config. Upstream passes none, so the op runs LoFi with 16-bit dest accumulation, and the error grows with
the block width (gate/up against an fp32 matmul of the same weights: 0.0232 at width 1, 0.0184 at 8, 0.0325 at 88).
HiFi2 with fp32 dest accumulation gives 0.0044 at every width at the same speed
(`packaging/evidence/p150/wavefive-r7-9700x/perf/opt_round2/sparse_matmul_grid.*.json`).

`PLAN` maps a projection to (grid rows on the 11-wide worker grid, K tiles per block). A shape the plan does not tile
exactly gets the upstream program config.
"""

from __future__ import annotations

from typing import Any, NamedTuple

TILE = 32
GRID_X = 11
PLAN: dict[str, tuple[int, int]] = {"gate_up": (2, 88), "down": (8, 11)}


class Route(NamedTuple):
    """One token's routing for the expert decode: `indices` the k expert ids, uint16 ROW_MAJOR [1, 1, 1, k] (the
    sparse_matmul gather list), and `weights` bf16 [1, k, 1, 1], slot i the weight of expert `indices[i]` with the
    per-expert scale applied."""

    indices: Any
    weights: Any


def route(indices, weights, per_expert_scale=None) -> Route:
    """The `Route` of the router's top-k ids and normalized bf16 weights ([1, 1, 1, k] each, top-k order). ttnn.topk
    of fp32 scores returns uint32 ids; indexed sparse_matmul takes uint16. Takes ownership of `indices` and `weights`:
    each input a conversion replaces is deallocated."""
    import ttnn

    def replace(old, new):
        old.deallocate(True)
        return new

    if per_expert_scale is not None:
        scale = ttnn.gather(per_expert_scale, dim=-1, index=indices)
        weights = replace(weights, ttnn.mul(weights, scale))
        scale.deallocate(True)
    k = weights.shape[-1]
    if indices.dtype != ttnn.uint16:
        indices = replace(indices, ttnn.typecast(indices, ttnn.uint16))
    if indices.layout != ttnn.ROW_MAJOR_LAYOUT:
        indices = replace(indices, ttnn.to_layout(indices, ttnn.ROW_MAJOR_LAYOUT))
    return Route(indices, ttnn.reshape(weights, (1, k, 1, 1)))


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

    from . import accurate

    fidelity = ttnn.MathFidelity.HiFi4 if accurate.active().expert_decode else ttnn.MathFidelity.HiFi2
    return ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=fidelity,
                                                  math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)


def decode_forward(hidden_states, routing: Route, weights, config, sparsity, mesh_config=None, ccl_manager=None):
    """[1, 1, 1, hidden] -> [1, 1, 1, hidden] (padded to 32 rows). `sparsity` is any [1, 1, 1, E] ROW_MAJOR bf16
    tensor: indexed sparse_matmul validates the operand but its kernels do not read it (tt-metal 18b718f8:
    `reader_bmm_tile_layout_in0_sender_padding_metal2.cpp` skips the sparsity reads when `num_active > 0`, and the in1
    reader's sparsity slot carries `indices`). A tt-metal bump has to re-check this."""
    import ttnn
    from models.demos.gemma4.tt.ccl import ccl_allreduce
    from models.demos.gemma4.tt.experts.operations import apply_geglu

    batch = hidden_states.shape[2]
    assert batch == 1, f"the routed expert decode takes one token, got {batch}"
    h, k = config.hidden_size, routing.weights.shape[1]
    width = weights.intermediate_size_per_device
    ckc = compute_config(hidden_states.device())

    def sparse(x, w, pc, a_sparse=False):
        return ttnn.sparse_matmul(x, w, sparsity=sparsity, indices=routing.indices,
                                  memory_config=ttnn.L1_MEMORY_CONFIG, output_tile=ttnn.Tile([32, 32]),
                                  program_config=pc, compute_kernel_config=ckc, is_input_a_sparse=a_sparse,
                                  dtype=ttnn.bfloat16)

    gate_up = program_config("gate_up", batch, h, width)
    gate = ttnn.reshape(sparse(hidden_states, weights.gate_proj, gate_up), (1, k, batch, width))
    up = ttnn.reshape(sparse(hidden_states, weights.up_proj, gate_up), (1, k, batch, width))
    act = apply_geglu(gate, up)
    gate.deallocate(True)
    up.deallocate(True)
    down = sparse(act, weights.down_proj, program_config("down", batch, width, h), a_sparse=True)
    act.deallocate(True)
    weighted = ttnn.mul(down, routing.weights)
    down.deallocate(True)
    out = ttnn.sum(weighted, dim=1, keepdim=True)
    weighted.deallocate(True)
    out = ttnn.reshape(out, (1, 1, batch, h), (1, 1, 32, h))
    if mesh_config is not None and mesh_config.tp > 1:
        out = ccl_allreduce(out, mesh_config, ccl_manager)
    return out


def install() -> None:
    """Gemma4Experts decodes a `Route` through `decode_forward`; dense routing (prefill) takes the upstream call."""
    from models.demos.gemma4.tt.experts import Gemma4Experts

    upstream = getattr(Gemma4Experts.__call__, "__wrapped__", Gemma4Experts.__call__)

    def call(self, hidden_states, routing):
        if isinstance(routing, Route):
            out = decode_forward(hidden_states, routing, self.weights, self.config, self.prefill_sparsity,
                                 self.mesh_config, self.ccl_manager)
            routing.indices.deallocate(True)
            routing.weights.deallocate(True)
            return out
        return upstream(self, hidden_states, routing)

    call.__wrapped__ = upstream
    Gemma4Experts.__call__ = call
