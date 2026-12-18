"""MoE prefill as batched matmuls over all experts, in chunks of up to CHUNK tokens.

It replaced the upstream path for prefill speed, and every frozen stage and end-to-end gate holds with it.

The upstream prefill (models/demos/gemma4/tt/experts/prefill.py) also computes every expert for every token and
weights the outputs by the dense routing, but through sparse_matmul on 32-token chunks, which re-reads all expert
weights for every 32 tokens and whose program config caps the work at a few dozen cores. Here each chunk is one
batched matmul per projection: x broadcast to [1, E, C, H] times [1, E, H, I]. Same math, same weights and dtypes.
"""

from __future__ import annotations

CHUNK = 512  # [1, 128, 512, 2816] bf16 broadcast input is 369 MB


def dense_prefill_forward(hidden_states, routing_weights, weights, config, prefill_sparsity=None, mesh_config=None,
                          mesh_device=None, ccl_manager=None, chunk: int | None = None):
    import ttnn
    from models.demos.gemma4.tt.experts.operations import apply_geglu

    seq_len = hidden_states.shape[2]
    e, h = config.num_experts, config.hidden_size
    c = min(chunk or CHUNK, seq_len)
    # The upstream expert prefill config, kept: HiFi4 and fp32_dest_acc_en=False. Upstream leaves fp32 accumulation off
    # because it halves the matmul dest on Blackhole, which corrupted the 26B expert output (tt-metal #49068), and
    # HiFi4 alone gave the PCC (models/demos/gemma4/tt/experts/prefill.py).
    from . import accurate

    ckc = ttnn.init_device_compute_kernel_config(hidden_states.device().arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 math_approx_mode=False,
                                                 fp32_dest_acc_en=accurate.active().moe_prefill_fp32,
                                                 packer_l1_acc=False)
    outs = []
    for start in range(0, seq_len, c):
        n = min(c, seq_len - start)
        x = ttnn.slice(hidden_states, (0, 0, start, 0), (1, 1, start + n, h)) if n != seq_len else hidden_states
        r = ttnn.slice(routing_weights, (0, 0, start, 0), (1, 1, start + n, e)) if n != seq_len else routing_weights
        xe = ttnn.repeat(x, (1, e, 1, 1))
        gate = ttnn.matmul(xe, weights.gate_proj, compute_kernel_config=ckc, dtype=ttnn.bfloat16)
        up = ttnn.matmul(xe, weights.up_proj, compute_kernel_config=ckc, dtype=ttnn.bfloat16)
        xe.deallocate(True)
        act = apply_geglu(gate, up)
        gate.deallocate(True)
        up.deallocate(True)
        down = ttnn.matmul(act, weights.down_proj, compute_kernel_config=ckc, dtype=ttnn.bfloat16)
        act.deallocate(True)
        down = ttnn.mul(down, ttnn.permute(r, (0, 3, 2, 1)))
        out = ttnn.unsqueeze_to_4D(ttnn.experimental.fast_reduce_nc(down, dims=[1]))
        down.deallocate(True)
        outs.append(ttnn.reshape(out, (1, 1, n, h)))
    return outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)


def install() -> None:
    import models.demos.gemma4.tt.experts as experts

    experts.prefill_forward = dense_prefill_forward
