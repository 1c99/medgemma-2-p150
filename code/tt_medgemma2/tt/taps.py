"""Read stage tensors out of the upstream gemma4 model on device, and optionally feed a layer its golden input.

Every tap wraps one module object in place and forwards attribute access to it, so the upstream forward code runs
unchanged. Stage names match `reference/stages.py`. Taps record only while `armed` is set, so warm-up and decode
calls stay untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


def to_host(t) -> torch.Tensor:
    import ttnn

    return ttnn.to_torch(t).float()


class _Wrap:
    def __init__(self, inner, on_call):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_on_call", on_call)

    def __call__(self, *args, **kwargs):
        return self._on_call(self._inner, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        setattr(self._inner, name, value)


@dataclass
class Taps:
    """stage name -> host tensor [rows, features], rows cut to `rows` (the unpadded prompt length)."""

    rows: int
    # stage name -> golden tensor [rows, features] that replaces the device tensor at that point: "text.{i}.in" (layer
    # input), "text.{i}.experts_in" and "text.{i}.router.dense" (expert input and dense routing weights)
    feed: dict[str, torch.Tensor] = field(default_factory=dict)
    stages: dict[str, torch.Tensor] = field(default_factory=dict)
    armed: bool = True

    def keep(self, name: str, t) -> None:
        if self.armed:
            x = to_host(t)
            self.stages[name] = x.reshape(-1, x.shape[-1])[: self.rows].clone()

    def install(self, model) -> None:
        for i, layer in enumerate(model.layers):
            self._install_layer(model, i, layer)

    def _install_layer(self, model, i: int, layer) -> None:
        def attn(inner, *a, **k):
            out = inner(*a, **k)
            if not isinstance(out, torch.Tensor):
                self.keep(f"text.{i}.attn", out)
            return out

        def mlp(inner, *a, **k):
            out = inner(*a, **k)
            self.keep(f"text.{i}.mlp", out)
            return out

        def router(inner, *a, **k):
            out = inner(*a, **k)
            self.keep(f"text.{i}.router.dense", out)
            return out

        def experts(inner, hidden, routing, *a, **k):
            hidden = self._fed(model, f"text.{i}.experts_in", hidden)
            routing = self._fed(model, f"text.{i}.router.dense", routing)
            self.keep(f"text.{i}.experts_in", hidden)
            out = inner(hidden, routing, *a, **k)
            self.keep(f"text.{i}.experts", out)
            return out

        def whole(inner, hidden, *a, **k):
            hidden = self._fed(model, f"text.{i}.in", hidden)
            out = inner(hidden, *a, **k)
            self.keep(f"text.{i}.out", out)
            return out

        layer.self_attn = _Wrap(layer.self_attn, attn)
        layer.shared_mlp = _Wrap(layer.shared_mlp, mlp)
        if layer.enable_moe_block:
            layer.moe.router = _Wrap(layer.moe.router, router)
            layer.moe.experts = _Wrap(layer.moe.experts, experts)
        model.layers[i] = _Wrap(layer, whole)

    def _fed(self, model, name: str, t):
        """A new device tensor: `t` with its first rows replaced by the golden ones (rows past the prompt keep their
        values). `t` is left allocated because the upstream caller still owns and deallocates it."""
        import ttnn

        golden = self.feed.get(name) if self.armed else None
        if golden is None:
            return t
        x = to_host(t)
        x = x.reshape(-1, x.shape[-1])
        x[: golden.shape[0]] = golden.float()
        return ttnn.from_torch(x.reshape(list(t.shape)).to(torch.bfloat16), device=model.mesh_device, layout=ttnn.TILE_LAYOUT,
                               dtype=t.dtype)
