"""The compute-kernel row of each device profile: where `accurate` overrides a ttnn op default that the upstream
gemma4 model (tt-metal 18b718f8) leaves in place.

MedGemma-4B's root-cause run (medgemma-4b-p150 `adfb639`) found four tt_transformers defaults in its accurate row
(fast-LUT GELU, bfloat8_b activations, decoder RMSNorm at HiFi2, LM head at HiFi2 without fp32 accumulation) and moved
decode SDPA to HiFi4 with fp32 accumulation. This package runs `models/demos/gemma4`, not tt_transformers, so only
some of them exist here:

- `norm`: every RMSNorm of the one-token path (the seven of a MoE decoder layer, `layer_decode.py`; the router norm,
  `router.py`; the final norm and any norm of 32 rows or fewer, upstream `RMSNorm.forward`) runs `ttnn.rms_norm`
  without a compute config, so the op default: HiFi4, approximate mode, 16-bit dest accumulation. Prefill norms of
  more rows already pass HiFi4 with fp32 accumulation upstream. `accurate` passes that config to these too.
- `head_norm`: the per-head Q/K/V RMSNorm of decode attention; upstream passes `fp32_accumulate=True` in prefill only.
  `accurate` sets it in decode as well (upstream's own HiFi4 + fp32 config).
- `lm_head`: the 262144-wide LM head on one chip gets no program config (`_get_lm_head_program_config` returns None
  above 64K columns) and no compute config, so the matmul default: HiFi2, 16-bit dest accumulation. `accurate` runs it
  at HiFi4 with fp32 accumulation.
- `sdpa_decode`: decode SDPA passes no compute config, so the op default: HiFi2, approximate mode, 16-bit dest.
  `accurate` runs it at HiFi4 with fp32 accumulation, keeping upstream's 64-row k chunk.
- `dense`: the dense QKV, o_proj and shared-MLP gate+up / down matmuls (upstream `attention/operations.py`,
  `shared_mlp.py`). Prefill passes no config (the matmul default, HiFi2 with 16-bit dest); the planned one-row decode
  shapes of `dense_decode.py` run HiFi2 with fp32 accumulation. `accurate` runs both at HiFi4 with fp32 accumulation
  (decode keeps dense_decode's program config).
- `moe_prefill_fp32`: the MoE prefill matmuls (`moe_prefill.py`) run HiFi4 with fp32 accumulation off, as upstream
  chose for the 26B experts (tt-metal #49068). `accurate` turns fp32 accumulation on. This was the largest single
  source of the 2026-12-17 drift: each layer's expert output alone was 6-10x bf16 CPU's error, and about 1x with it.

Measured on the p150 (packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/rootcause/README.md), and
kept off: `head_norm` (the decode per-head Q/K/V norms with fp32 accumulation; upstream left it off because it
lowered paged-decode attention PCC, and on the p150 it made the decode steps slightly worse, as upstream said) and
`expert_decode` (the routed expert decode at HiFi4 instead of HiFi2 with fp32 accumulation: no measurable change).
Both stay as diagnostic fields.

Not carried over, because the shortcut is not here: the MLP and expert GELU is already `GeluVariant.Accurate` (the
exact erf form, not the lookup table; the tanh form the checkpoint names made prefill worse on the p150), and the
gemma4 decoder writes bf16 activations and a bf16 KV cache (no TensorGroup.ACTIVATION, GEMMA4_KV_BFP8 unset). The
weights stay as they are (`bfp8`: every matmul weight bfloat8_b): the remaining gap to bf16 CPU sits in the attention,
shared-MLP and last-layer expert outputs, whose compute now runs HiFi4 with fp32 accumulation. `fast` keeps every
upstream default.

`MEDGEMMA2_ACCURATE_OFF=norm,lm_head,...` turns fields off for one process: a diagnostic for the device drift
localisation of the plan, never a serving setting.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, fields, replace


@dataclass(frozen=True)
class Row:
    norm: bool = False
    head_norm: bool = False
    lm_head: bool = False
    sdpa_decode: bool = False
    dense: bool = False
    expert_decode: bool = False
    moe_prefill_fp32: bool = False


# Device profile (tt/model.py PROFILES) -> row. api.PROFILES maps accurate -> bfp8 and fast -> bfp4-experts.
ROWS: dict[str, Row] = {
    "bfp8": Row(norm=True, lm_head=True, sdpa_decode=True, dense=True, moe_prefill_fp32=True),
    "bfp4-experts": Row(),
}
OFF_ENV = "MEDGEMMA2_ACCURATE_OFF"
_active = Row()


def row_for(profile: str, off: str | None = None) -> Row:
    """The row of `profile`, with the fields named in `off` (default: $MEDGEMMA2_ACCURATE_OFF) turned off."""
    off = os.environ.get(OFF_ENV, "") if off is None else off
    names = [s.strip() for s in off.split(",") if s.strip()]
    unknown = sorted(set(names) - {f.name for f in fields(Row)})
    if unknown:
        raise ValueError(f"{OFF_ENV}: unknown field(s) {unknown}; known: {[f.name for f in fields(Row)]}")
    return replace(ROWS[profile], **{n: False for n in names})


def active() -> Row:
    return _active


def hifi4_fp32(device, l1_acc: bool = False):
    import ttnn

    return ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                  math_approx_mode=False, fp32_dest_acc_en=True,
                                                  packer_l1_acc=l1_acc)


def norm_kwargs(x) -> dict:
    """Extra `ttnn.rms_norm` kwargs of a one-token norm this package calls itself (layer_decode, router)."""
    return {"compute_kernel_config": hifi4_fp32(x.device())} if _active.norm else {}


class _View:
    """A view of ttnn for one upstream module: the functions a subclass defines get the row's compute config when the
    caller passes none; every other attribute is the wrapped ttnn's own."""

    def __init__(self, ttnn):
        self._ttnn = ttnn

    def __getattr__(self, name):
        return getattr(self._ttnn, name)


class _NormView(_View):
    """models.demos.gemma4.tt.rms_norm: the sharded decode norm and the plain path's `compute_kernel_config=None`."""

    def rms_norm(self, x, *args, **kw):
        if _active.norm and kw.get("compute_kernel_config") is None:
            kw["compute_kernel_config"] = hifi4_fp32(x.device())
        return self._ttnn.rms_norm(x, *args, **kw)


class _HeadView(_View):
    """models.demos.gemma4.tt.model: its one `ttnn.linear` is the LM head (`_apply_lm_head`)."""

    def linear(self, x, w, *args, **kw):
        if _active.lm_head and kw.get("compute_kernel_config") is None:
            kw["compute_kernel_config"] = hifi4_fp32(x.device(), l1_acc=True)
        return self._ttnn.linear(x, w, *args, **kw)


class _Transformer(_View):
    def _decode(self, name, q, *args, **kw):
        if _active.sdpa_decode and kw.get("compute_kernel_config") is None:
            kw["compute_kernel_config"] = hifi4_fp32(q.device())
        return getattr(self._ttnn, name)(q, *args, **kw)

    def scaled_dot_product_attention_decode(self, q, *args, **kw):
        return self._decode("scaled_dot_product_attention_decode", q, *args, **kw)

    def paged_scaled_dot_product_attention_decode(self, q, *args, **kw):
        return self._decode("paged_scaled_dot_product_attention_decode", q, *args, **kw)


class _DenseView(_View):
    """models.demos.gemma4.tt.attention.operations and .shared_mlp (over dense_decode's view): the dense QKV, o_proj
    and shared-MLP gate+up / down matmuls. Prefill passes no config (matmul default); the planned one-row decode
    shapes keep dense_decode's program config at HiFi4 instead of HiFi2."""

    def linear(self, x, w, *args, **kw):
        if _active.dense and kw.get("compute_kernel_config") is None and "program_config" not in kw:
            from . import dense_decode

            rows = 1
            for i in range(len(x.shape) - 1):
                rows *= x.shape[i]
            pc = dense_decode.program_config(int(w.shape[-2]), int(w.shape[-1])) if rows == 1 else None
            kw["compute_kernel_config"] = hifi4_fp32(x.device(), l1_acc=pc is not None)
            if pc is not None:
                kw["program_config"] = pc
        return self._ttnn.linear(x, w, *args, **kw)


class _SdpaView(_View):
    """models.demos.gemma4.tt.attention.decode: `ttnn.transformer`'s two decode SDPA calls."""

    @property
    def transformer(self):
        return _Transformer(self._ttnn.transformer)


VIEWS = (("models.demos.gemma4.tt.rms_norm", _NormView), ("models.demos.gemma4.tt.model", _HeadView),
         ("models.demos.gemma4.tt.attention.decode", _SdpaView),
         ("models.demos.gemma4.tt.attention.operations", _DenseView), ("models.demos.gemma4.tt.shared_mlp", _DenseView))


def _head_norm(upstream):
    def apply_per_head_norm(*args, fp32_accumulate=False, **kw):
        return upstream(*args, fp32_accumulate=fp32_accumulate or _active.head_norm, **kw)

    apply_per_head_norm.__wrapped__ = upstream
    return apply_per_head_norm


def install(profile: str) -> Row:
    """Make `profile`'s row the active one, and (once per process) put the views in the upstream modules. Returns the
    active row."""
    global _active
    _active = row_for(profile)
    for name, view in VIEWS:
        mod = importlib.import_module(name)
        if not isinstance(mod.ttnn, view):
            mod.ttnn = view(mod.ttnn)
    decode = importlib.import_module("models.demos.gemma4.tt.attention.decode")
    if not hasattr(decode.apply_per_head_norm, "__wrapped__"):
        decode.apply_per_head_norm = _head_norm(decode.apply_per_head_norm)
    return _active
