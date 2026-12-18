"""The one-token decoder layer with its residual stream kept width-sharded between the norms.

Upstream `Gemma4DecoderLayer.__call__` runs each of a MoE layer's seven 2816-wide RMSNorms through `RMSNorm.forward`,
whose decode path converts the interleaved input to width-sharded L1, runs the sharded norm, and converts the result
back to interleaved DRAM: 7 InterleavedToSharded and 7 ShardedToInterleaved ops per layer, around residual adds that
run on interleaved DRAM. Here the layer input is sharded once, the residual adds run on the sharded tensors (all seven
norms share one shard layout: the hidden width over 11x8 cores), and a tensor goes back to interleaved only where a
matmul reads it: the attention input, the shared-MLP input, the expert input and the layer output. The router takes
the sharded residual and norms it on the same cores (`router.decode_route`). Each of the seven norms is the same
sharded `ttnn.rms_norm` call on the same data, and each add the same bf16 add.

Prefill, and any layer or norm the sharded decode path does not cover, runs the upstream call. Under the `accurate`
profile each norm here runs at HiFi4 with fp32 accumulation (`accurate.py`); `fast` keeps the op default.
"""

from __future__ import annotations


def sharded_config(norm, dim: int):
    """The norm's width-sharded (input memory config, program config), built and cached as upstream builds it, or
    None when no grid divides the width."""
    if norm._sharded_cfg is None or norm._sharded_dim != dim:
        norm._sharded_dim = dim
        norm._sharded_cfg = norm._build_sharded_cfg(dim)
    return norm._sharded_cfg


def _sharded(norm, dim: int):
    if not (norm.with_scale and norm.tt_weight is not None and not norm.is_distributed):
        return None
    return sharded_config(norm, dim)


def _norms(layer) -> list:
    names = ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"]
    if layer.enable_moe_block:
        names += ["post_feedforward_layernorm_1", "pre_feedforward_layernorm_2", "post_feedforward_layernorm_2"]
    return [getattr(layer, n) for n in names]


def plan(layer, hidden_states, is_decode: bool, per_layer_input, batch_size: int):
    """The shared shard memory config when this call can take the sharded path, else None. A MoE layer's router norm
    (no weight) runs on the same sharded residual, so its config must share the layout too; a router replaced by a
    plain callable (a negative control wrapping the package router) has no norm here and decides in
    `router.decode_route`."""
    if not is_decode or per_layer_input is not None or batch_size != 1:
        return None
    if len(hidden_states.shape) != 4 or hidden_states.shape[-2] != 1 or hidden_states.is_sharded():
        return None
    dim = hidden_states.shape[-1]
    cfgs = [_sharded(n, dim) for n in _norms(layer)]
    router_norm = getattr(getattr(layer.moe, "router", None), "norm", None) if layer.enable_moe_block else None
    if router_norm is not None:
        cfgs.append(sharded_config(router_norm, dim))
    if any(c is None for c in cfgs) or any(c[0] != cfgs[0][0] for c in cfgs):
        return None
    return cfgs[0][0]


def decode_call(layer, hidden_states, memcfg, attn_kwargs: dict):
    import torch
    import ttnn

    from . import accurate

    def norm(n, x):
        return ttnn.rms_norm(x, weight=n.tt_weight, epsilon=n.eps, program_config=n._sharded_cfg[1],
                             **accurate.norm_kwargs(x))

    def interleaved(x):
        return ttnn.sharded_to_interleaved(x, ttnn.DRAM_MEMORY_CONFIG)

    def sharded(x):
        out = ttnn.to_memory_config(x, memcfg)
        x.deallocate(True)
        return out

    def add(a, b):
        out = ttnn.add(a, b, memory_config=memcfg)
        a.deallocate(True)
        b.deallocate(True)
        return out

    residual = sharded(hidden_states)
    normed_sh = norm(layer.input_layernorm, residual)
    normed = interleaved(normed_sh)
    normed_sh.deallocate(True)
    attn = layer.self_attn(normed, **attn_kwargs)
    normed.deallocate(True)
    if not isinstance(attn, torch.Tensor):
        attn_sh = sharded(attn)
        residual = add(residual, norm(layer.post_attention_layernorm, attn_sh))
        attn_sh.deallocate(True)

    normed_sh = norm(layer.pre_feedforward_layernorm, residual)
    normed = interleaved(normed_sh)
    normed_sh.deallocate(True)
    mlp = layer.shared_mlp(normed)
    normed.deallocate(True)
    mlp_sh = sharded(mlp)
    if layer.enable_moe_block:
        mlp_normed = norm(layer.post_feedforward_layernorm_1, mlp_sh)
        mlp_sh.deallocate(True)
        expert_in_sh = norm(layer.pre_feedforward_layernorm_2, residual)
        expert_in = interleaved(expert_in_sh)
        expert_in_sh.deallocate(True)
        expert = layer.moe(residual, expert_in)
        expert_in.deallocate(True)
        expert_sh = sharded(expert)
        combined = add(mlp_normed, norm(layer.post_feedforward_layernorm_2, expert_sh))
        expert_sh.deallocate(True)
    else:
        combined = mlp_sh
    out_sh = add(residual, norm(layer.post_feedforward_layernorm, combined))
    combined.deallocate(True)
    out = interleaved(out_sh)
    out_sh.deallocate(True)
    if layer.layer_scalar != 1.0:
        scaled = ttnn.mul(out, layer.layer_scalar)
        out.deallocate(True)
        out = scaled
    return out


def install() -> None:
    from models.demos.gemma4.tt.layer import Gemma4DecoderLayer

    upstream = getattr(Gemma4DecoderLayer.__call__, "__wrapped__", Gemma4DecoderLayer.__call__)

    def call(self, hidden_states, rope_mats, position_idx, page_table, kv_cache, is_decode, token_index=None,
             per_layer_input=None, shared_kv=None, keep_kv=False, is_kv_shared=False, position_idx_cache=None,
             batch_size=1, user_id=0, valid_seq_len=None, sequential_kv_write=False, rope_presliced=False,
             packed=None, chunk_start_idx=None, chunk_page_table=None):
        attn_kwargs = dict(rope_mats=rope_mats, position_idx=position_idx, page_table=page_table, kv_cache=kv_cache,
                           is_decode=is_decode, token_index=token_index, shared_kv=shared_kv, keep_kv=keep_kv,
                           is_kv_shared=is_kv_shared, position_idx_cache=position_idx_cache, batch_size=batch_size,
                           user_id=user_id, valid_seq_len=valid_seq_len, sequential_kv_write=sequential_kv_write,
                           rope_presliced=rope_presliced, packed=packed, chunk_start_idx=chunk_start_idx,
                           chunk_page_table=chunk_page_table)
        memcfg = plan(self, hidden_states, is_decode, per_layer_input, batch_size)
        if memcfg is None:
            return upstream(self, hidden_states, per_layer_input=per_layer_input, **attn_kwargs)
        return decode_call(self, hidden_states, memcfg, attn_kwargs)

    call.__wrapped__ = upstream
    Gemma4DecoderLayer.__call__ = call
