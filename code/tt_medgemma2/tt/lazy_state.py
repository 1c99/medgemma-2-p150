"""A read-on-access state dict for the tt-metal gemma4 model, so a 52 GB bf16 checkpoint never sits in host RAM.

Upstream `Gemma4ModelArgs.load_state_dict` reads every shard into one dict. Here each tensor is read from its
safetensors shard when a module asks for it, and dropped once `ttnn.as_tensor` has copied it to the device. On a warm
tensor cache `as_tensor` ignores the host tensor, so keys for which `placeholders` is true get uninitialised tensors
of the right shape instead, except for the few weights the model reads on the host.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping

import torch

from ..reference.streaming import Checkpoint

# Read on the host by the gemma4 model (F.embedding, .item()), so they must be real even on a warm cache.
HOST_WEIGHT_SUFFIXES = ("embed_tokens.weight", ".layer_scalar", "layer_scalar")


class LazyStateDict(Mapping):
    def __init__(self, checkpoint: Checkpoint, prefix: str = "", placeholders: Callable[[str], bool] | bool = False,
                 dtype: torch.dtype = torch.bfloat16):
        self._ckpt = checkpoint
        self._prefix = prefix
        self._placeholders = placeholders
        self._dtype = dtype
        self._keys = [k[len(prefix):] for k in checkpoint.keys() if k.startswith(prefix)]

    def __getitem__(self, key: str) -> torch.Tensor:
        full = self._prefix + key
        if full not in self._ckpt.weight_map:
            raise KeyError(key)
        cached = self._placeholders(full) if callable(self._placeholders) else self._placeholders
        if cached and not full.endswith(HOST_WEIGHT_SUFFIXES):
            return torch.empty(self._ckpt.shape(full), dtype=self._dtype)
        return self._ckpt.get(full, self._dtype)

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (self._prefix + key) in self._ckpt.weight_map

    def sub(self, key: str) -> "LazyStateDict":
        return LazyStateDict(self._ckpt, f"{self._prefix}{key}.", self._placeholders, self._dtype)


def substate(state, key: str):
    """Drop-in for `models.demos.gemma4.utils.substate.substate` that keeps a LazyStateDict lazy."""
    if isinstance(state, LazyStateDict):
        return state.sub(key)
    prefix = f"{key}."
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
