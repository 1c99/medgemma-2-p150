"""Router scores, softmax and top-k in fp32 with HiFi4 and fp32 accumulation.

The upstream router (models/demos/gemma4/tt/router.py) runs its [tokens, 2816] x [2816, 128] projection with the
default matmul config and ranks bf16 probabilities, so expert choices that the fp32 reference separates by less than a
bf16 step flip: fed the fp32 layer inputs, it picks 95.7% of the fp32 top-8 experts at its worst layer. Same math,
same bf16 weights; only the arithmetic precision of the projection, softmax and top-k changes. The dense routing
weights stay bf16 (ttnn.scatter takes no fp32 tiles). On the p150 the worst-layer overlap over the four sample
prompts rises to 97.7%, and on the VQA-RAD prompt the 30 layers run from the fp32 input embeddings end with logits
NRMSE 0.058 instead of 0.085 (packaging/evidence/p150/wavefive-r7-9700x/).

For one token (decode) the projection runs on 4 cores with 44 K tiles per block instead of the default config's 2:
9.9 us instead of 35.7 us per call, bit-identical output, since fp32 dest accumulation leaves no rounding between K
blocks (packaging/evidence/p150/wavefive-r7-9700x/perf/opt_round2/router_grid.json). Prefill keeps the default config.

For one token the router returns an `expert_decode.Route` (the top-k ids and their scaled weights) instead of the
dense [1, 1, 1, 128] weights, so decode skips the zero tensor, the scatter and the 128-wide scale multiply. Two more
changes apply to one token only:
- The top k are taken of the fp32 scores, and their weights are a softmax over those k scores. In exact arithmetic
  that equals the softmax over all 128 followed by renormalizing the top k, since both are exp(s_i) / sum over the k
  of exp(s_j). On 200 random score rows it matches an fp64 reference's expert ids and order in 200, where softmax
  then top-k matches the id set in 198 and the order in 191, with the same bf16 weight error (0.0061 relative), in
  38 us instead of 59 us (`packaging/evidence/p150/wavefive-r7-9700x/perf/opt_round3/router_tail.json`).
- The router RMSNorm (no weight) runs width-sharded on the decoder layer's residual (`layer_decode.py`) instead of
  the plain one-core norm: 14.7 us with its conversion against 19.5 us, and half the error against fp32 (0.032
  against 0.062 max abs). Under the `accurate` profile it runs at HiFi4 with fp32 accumulation (`accurate.py`).
"""

from __future__ import annotations

DECODE_GRID = (4, 1)
DECODE_K_BLOCK = 44


def decode_program_config(k: int, n: int):
    """The one-token router projection's 1D config, or None (default config) for a shape it does not tile."""
    import ttnn

    cores, n_tiles = DECODE_GRID[0] * DECODE_GRID[1], n // 32
    if n % 32 or k % 32 or n_tiles % cores or (k // 32) % DECODE_K_BLOCK:
        return None
    per_core_n = n_tiles // cores
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(*DECODE_GRID), in0_block_w=DECODE_K_BLOCK, out_subblock_h=1,
        out_subblock_w=1, out_block_h=1, out_block_w=per_core_n, per_core_M=1, per_core_N=per_core_n,
        fuse_batch=True, fused_activation=None, mcast_in0=True)


def precise_call(self, hidden_states):
    import ttnn

    ckc = ttnn.init_device_compute_kernel_config(hidden_states.device().arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)
    rows = 1
    for i in range(len(hidden_states.shape) - 1):
        rows *= hidden_states.shape[i]
    if rows == 1:
        return decode_route(self, hidden_states, ckc)
    normed = self.norm.forward(hidden_states)
    scaled = ttnn.mul(normed, self.scale)
    normed.deallocate(True)
    scaled = ttnn.mul(scaled, self.scalar_root_size)
    scores = ttnn.linear(scaled, self.proj_weight, compute_kernel_config=ckc, dtype=ttnn.float32)
    scaled.deallocate(True)
    probs = ttnn.softmax(scores, dim=-1, compute_kernel_config=ckc, numeric_stable=True)
    scores.deallocate(True)
    values, indices = ttnn.topk(probs, k=self.top_k, dim=-1)
    total = ttnn.sum(values, dim=-1, keepdim=True)
    values = ttnn.div(values, total)
    total.deallocate(True)
    weights = ttnn.typecast(values, ttnn.bfloat16)
    values.deallocate(True)
    zeros = ttnn.zeros_like(probs)
    probs.deallocate(True)
    # zeros_like with a dtype argument writes from the host, which a decode trace capture refuses
    dense = ttnn.scatter(ttnn.typecast(zeros, ttnn.bfloat16), dim=-1, index=indices, src=weights)
    zeros.deallocate(True)
    weights.deallocate(True)
    indices.deallocate(True)
    if self.per_expert_scale is not None:
        dense = ttnn.mul(dense, self.per_expert_scale)
    return dense


def decode_route(self, hidden_states, ckc):
    """One token's `Route`. A width-sharded input (the decoder layer's residual, `layer_decode.py`) is normed in place
    on its cores; the top k are taken of the fp32 scores and weighted by a softmax over those k."""
    import ttnn

    from . import accurate
    from .expert_decode import route
    from .layer_decode import sharded_config

    cfg = sharded_config(self.norm, hidden_states.shape[-1]) if hidden_states.is_sharded() else None
    if cfg is not None and cfg[0] == hidden_states.memory_config():
        normed_sh = ttnn.rms_norm(hidden_states, epsilon=self.norm.eps, program_config=cfg[1],
                                  **accurate.norm_kwargs(hidden_states))
        normed = ttnn.sharded_to_interleaved(normed_sh, ttnn.DRAM_MEMORY_CONFIG)
        normed_sh.deallocate(True)
    elif hidden_states.is_sharded():
        interleaved = ttnn.sharded_to_interleaved(hidden_states, ttnn.DRAM_MEMORY_CONFIG)
        normed = self.norm.forward(interleaved)
        interleaved.deallocate(True)
    else:
        normed = self.norm.forward(hidden_states)
    scaled = ttnn.mul(normed, self.scale)
    normed.deallocate(True)
    rooted = ttnn.mul(scaled, self.scalar_root_size)
    scaled.deallocate(True)
    pc = decode_program_config(int(self.proj_weight.shape[-2]), int(self.proj_weight.shape[-1]))
    scores = ttnn.linear(rooted, self.proj_weight, compute_kernel_config=ckc, dtype=ttnn.float32,
                         **({"program_config": pc} if pc is not None else {}))
    rooted.deallocate(True)
    values, indices = ttnn.topk(scores, k=self.top_k, dim=-1)
    scores.deallocate(True)
    weights = ttnn.softmax(values, dim=-1, compute_kernel_config=ckc, numeric_stable=True)
    values.deallocate(True)
    weights_bf16 = ttnn.typecast(weights, ttnn.bfloat16)
    weights.deallocate(True)
    return route(indices, weights_bf16, self.per_expert_scale)


def install() -> None:
    from models.demos.gemma4.tt.router import Gemma4Router

    Gemma4Router.__call__ = precise_call
