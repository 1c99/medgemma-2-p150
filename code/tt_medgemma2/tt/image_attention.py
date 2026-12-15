"""Overlay for the upstream gemma4 prefill: while active, its causal SDPA calls take an explicit bias with full
attention inside each image block (`image_mask.py`) instead of `is_causal=True`.

The upstream prefill (models/demos/gemma4/tt/attention/prefill.py) calls `ttnn.transformer.scaled_dot_product_attention`
with is_causal=True and sliding_window_size set on sliding layers. The overlay swaps that one function for the length of
a `with` block and routes each call to the bias for its window, so no upstream file changes.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from ..image_mask import bias


@contextmanager
def image_attention(mesh, mm_token_type_ids: torch.Tensor, padded_len: int, windows: set[int | None]):
    import ttnn

    masks = {w: ttnn.from_torch(bias(mm_token_type_ids, w, padded_len).reshape(1, 1, padded_len, padded_len)
                                .to(torch.bfloat16), device=mesh, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
             for w in windows}
    original = ttnn.transformer.scaled_dot_product_attention
    calls = []

    def sdpa(q, k, v, *args, is_causal=True, sliding_window_size=None, attn_mask=None, **kwargs):
        if not is_causal or attn_mask is not None or q.shape[-2] != padded_len:
            return original(q, k, v, *args, is_causal=is_causal, sliding_window_size=sliding_window_size,
                            attn_mask=attn_mask, **kwargs)
        calls.append(sliding_window_size)
        return original(q, k, v, *args, is_causal=False, attn_mask=masks[sliding_window_size], **kwargs)

    ttnn.transformer.scaled_dot_product_attention = sdpa
    try:
        yield calls
    finally:
        ttnn.transformer.scaled_dot_product_attention = original
        for m in masks.values():
            m.deallocate(True)
