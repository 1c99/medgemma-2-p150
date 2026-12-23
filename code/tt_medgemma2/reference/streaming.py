"""fp32 CPU reference for Gemma-4 checkpoints too large for host RAM, using the official transformers modules.

`Gemma4ForConditionalGeneration` is built with every parameter on the meta device. Everything outside the decoder
layers stays resident (embedding, vision tower, projector, final norm: about 5.3 GB in fp32 for 26B-A4B). Each decoder
layer loads its own weights from the safetensors shards just before its forward and drops them right after, so the
peak is one layer (about 3.3 GB in fp32) instead of the whole model (103 GB). The forward itself is the unmodified
upstream code: masks, image-token merge, routing and softcapping are not reimplemented here.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

LAYER_PREFIX = "model.language_model.layers."
_LAYER_KEY = re.compile(r"^model\.language_model\.layers\.(\d+)\.")


@contextmanager
def params_on_meta() -> Iterator[None]:
    """Create parameters on the meta device; buffers (rotary inv_freq, embed_scale) are still computed on CPU."""
    original = nn.Module.register_parameter

    def register(module: nn.Module, name: str, param: nn.Parameter | None) -> None:
        original(module, name, param)
        if param is not None:
            module._parameters[name] = nn.Parameter(param.to("meta"), requires_grad=False)

    nn.Module.register_parameter = register
    try:
        yield
    finally:
        nn.Module.register_parameter = original


class Checkpoint:
    """Read-only view of a sharded (or single-file) safetensors checkpoint directory."""

    def __init__(self, model_dir: Path):
        model_dir = Path(model_dir)
        index = model_dir / "model.safetensors.index.json"
        if index.exists():
            weight_map = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(model_dir / "model.safetensors", "pt") as f:
                weight_map = {k: "model.safetensors" for k in f.keys()}
        self._files = {name: safe_open(model_dir / name, "pt") for name in sorted(set(weight_map.values()))}
        self.weight_map = weight_map

    def keys(self) -> list[str]:
        return list(self.weight_map)

    def shape(self, key: str) -> list[int]:
        return self._files[self.weight_map[key]].get_slice(key).get_shape()

    def get(self, key: str, dtype: torch.dtype) -> torch.Tensor:
        return self._files[self.weight_map[key]].get_tensor(key).to(dtype)

    def layer_keys(self, index: int) -> list[str]:
        prefix = f"{LAYER_PREFIX}{index}."
        return [k for k in self.weight_map if k.startswith(prefix)]

    def resident_keys(self) -> list[str]:
        return [k for k in self.weight_map if not _LAYER_KEY.match(k)]


@dataclass
class StreamStats:
    layer_loads: int = 0
    peak_layer_bytes: int = 0


@dataclass
class StreamingGemma4:
    model: nn.Module
    checkpoint: Checkpoint
    dtype: torch.dtype
    stats: StreamStats = field(default_factory=StreamStats)

    @property
    def layers(self) -> nn.ModuleList:
        return self.model.model.language_model.layers

    def _load_layer(self, index: int) -> None:
        layer = self.layers[index]
        prefix = f"{LAYER_PREFIX}{index}."
        state = {k[len(prefix):]: self.checkpoint.get(k, self.dtype) for k in self.checkpoint.layer_keys(index)}
        layer.load_state_dict(state, strict=True, assign=True)
        self.stats.layer_loads += 1
        self.stats.peak_layer_bytes = max(self.stats.peak_layer_bytes,
                                          sum(t.numel() * t.element_size() for t in state.values()))

    def _drop_layer(self, index: int) -> None:
        self.layers[index].to("meta")


def build(model_dir: Path, dtype: torch.dtype = torch.float32, attn_implementation: str = "eager") -> StreamingGemma4:
    from transformers import AutoConfig, Gemma4ForConditionalGeneration

    config = AutoConfig.from_pretrained(model_dir)
    # The model is built in config.dtype, and the shipped config says bfloat16. Non-persistent buffers (embed_scale,
    # rotary inv_freq) are not in the checkpoint, so load_state_dict below never replaces them: built from the
    # shipped config, float32 runs scaled the token embedding by bf16(sqrt(2816)) = 53.0, not 53.066. Build in the
    # requested dtype, as from_pretrained(dtype=...) does; for bfloat16 this is the shipped config unchanged.
    config.dtype = dtype
    config._attn_implementation = attn_implementation
    for sub in ("text_config", "vision_config", "audio_config"):
        if getattr(config, sub, None) is not None:
            getattr(config, sub).dtype = dtype
            getattr(config, sub)._attn_implementation = attn_implementation
    with params_on_meta():
        model = Gemma4ForConditionalGeneration(config)
    model.eval()

    ckpt = Checkpoint(model_dir)
    resident = {k: ckpt.get(k, dtype) for k in ckpt.resident_keys()}
    missing, unexpected = model.load_state_dict(resident, strict=False, assign=True)
    if unexpected:
        raise KeyError(f"checkpoint keys the model does not have: {unexpected[:5]}")
    resident_missing = [k for k in missing if not _LAYER_KEY.match(k) and k != "lm_head.weight"]
    if resident_missing:
        raise KeyError(f"model parameters missing from the checkpoint: {resident_missing[:5]}")
    if config.get_text_config().tie_word_embeddings:
        model.lm_head.weight = model.model.language_model.embed_tokens.weight
    else:
        model.lm_head.weight = nn.Parameter(ckpt.get("lm_head.weight", dtype), requires_grad=False)

    stream = StreamingGemma4(model, ckpt, dtype)
    for i, layer in enumerate(stream.layers):
        layer.register_forward_pre_hook(lambda m, args, i=i: stream._load_layer(i))
        layer.register_forward_hook(lambda m, args, out, i=i: stream._drop_layer(i))
    return stream
