"""Prefill attention bias for prompts with images: causal (and sliding-window) attention, OR full attention between
tokens of the same image block, as the official Gemma-4 mask builds it from `mm_token_type_ids`
(`use_bidirectional_attention == "vision"`). Host only."""

from __future__ import annotations

import torch

NEG = -1e9


def block_ids(mm_token_type_ids: torch.Tensor) -> torch.Tensor:
    """[S] image-block index per token, -1 for text (Gemma4 get_block_sequence_ids_for_mask, one sequence)."""
    vision = (mm_token_type_ids == 1) | (mm_token_type_ids == 2)
    prev = torch.roll(vision, 1)
    prev[0] = False
    groups = torch.cumsum((vision & ~prev).int(), 0) - 1
    return torch.where(vision, groups, -1)


def allowed(mm_token_type_ids: torch.Tensor, sliding_window: int | None, padded_len: int) -> torch.Tensor:
    """[padded_len, padded_len] bool, query rows x key columns. Padding tokens are text and only attend causally."""
    ids = torch.nn.functional.pad(block_ids(mm_token_type_ids.reshape(-1)), (0, padded_len - mm_token_type_ids.numel()),
                                  value=-1)
    q = torch.arange(padded_len)[:, None]
    k = torch.arange(padded_len)[None, :]
    dist = q - k
    base = dist >= 0
    if sliding_window is not None:
        base &= dist < sliding_window
    same = (ids[:, None] == ids[None, :]) & (ids[:, None] >= 0)
    return base | same


def bias(mm_token_type_ids: torch.Tensor, sliding_window: int | None, padded_len: int) -> torch.Tensor:
    return torch.zeros(padded_len, padded_len).masked_fill(~allowed(mm_token_type_ids, sliding_window, padded_len), NEG)
