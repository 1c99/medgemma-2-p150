"""Per-stage tensor capture on the official Gemma-4 modules, for goldens and for the TTNN stage gates.

Stage names are the contract between the golden files and the device tests. Hooks record only the first forward of
the top-level model (the prefill); later decode steps keep only their logits.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn


def stage_names(num_vision_layers: int, num_text_layers: int, with_vision: bool) -> list[str]:
    names = ["vision.patch_embed", *[f"vision.layer.{i}" for i in range(num_vision_layers)], "vision.out",
             "vision.soft_tokens"] if with_vision else []
    names.append("text.inputs_embeds")
    for i in range(num_text_layers):
        names += [f"text.{i}.attn", f"text.{i}.mlp", f"text.{i}.router.top_k_index", f"text.{i}.router.top_k_weights",
                  f"text.{i}.experts_in", f"text.{i}.experts", f"text.{i}.out"]
    return names + ["text.norm", "logits"]


@dataclass
class StageRecorder:
    model: nn.Module
    stages: dict[str, torch.Tensor] = field(default_factory=dict)
    step_logits: list[torch.Tensor] = field(default_factory=list)
    _calls: int = 0
    _handles: list = field(default_factory=list)

    def _keep(self, name: str, value: torch.Tensor) -> None:
        if self._calls == 1:
            self.stages[name] = value.detach().clone()

    def _out(self, name: str, pick=lambda out: out):
        return lambda m, args, out: self._keep(name, pick(out))

    def __enter__(self) -> "StageRecorder":
        inner = self.model.model
        hook = lambda mod, fn: self._handles.append(mod.register_forward_hook(fn))  # noqa: E731

        def top_pre(m, args, kwargs):
            self._calls += 1

        def top_out(m, args, out):
            self._keep("logits", out.logits)
            self.step_logits.append(out.logits[:, -1, :].detach().clone())

        self._handles.append(self.model.register_forward_pre_hook(top_pre, with_kwargs=True))
        self._handles.append(self.model.register_forward_hook(top_out))

        vision = getattr(inner, "vision_tower", None)
        if vision is not None:
            hook(vision.patch_embedder, self._out("vision.patch_embed"))
            for i, layer in enumerate(vision.encoder.layers):
                hook(layer, self._out(f"vision.layer.{i}"))
            hook(vision, self._out("vision.out", lambda o: o.last_hidden_state))
            hook(inner.embed_vision, self._out("vision.soft_tokens"))

        text = inner.language_model

        def text_pre(m, args, kwargs):
            if kwargs.get("inputs_embeds") is not None:
                self._keep("text.inputs_embeds", kwargs["inputs_embeds"])

        self._handles.append(text.register_forward_pre_hook(text_pre, with_kwargs=True))
        for i, layer in enumerate(text.layers):
            hook(layer.self_attn, self._out(f"text.{i}.attn", lambda o: o[0]))
            hook(layer.mlp, self._out(f"text.{i}.mlp"))
            if getattr(layer, "enable_moe_block", False):
                hook(layer.router, self._out(f"text.{i}.router.top_k_index", lambda o: o[2]))
                hook(layer.router, self._out(f"text.{i}.router.top_k_weights", lambda o: o[1]))
                self._handles.append(layer.experts.register_forward_pre_hook(
                    lambda m, args, i=i: self._keep(f"text.{i}.experts_in", args[0])))
                hook(layer.experts, self._out(f"text.{i}.experts"))
            hook(layer, self._out(f"text.{i}.out"))
        hook(text.norm, self._out("text.norm"))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
