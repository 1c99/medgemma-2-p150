"""Host-side tensors for the device vision tower, and a torch emulation of the exact device dataflow.

The device tower (`tt/vision.py`) runs every op of the 27 ViT layers. It needs a tile-friendly layout of the same math:
- each attention head is padded from head_dim (72) to a tile multiple (96) with zero weight rows, so heads split and
  SDPA run on aligned shapes; zero padding leaves q.k and the attention output unchanged;
- the per-head q/k/v RMSNorm divides the sum of squares by the true head_dim, not the padded width;
- the 2D rope `rotate_half` of each axis half is one constant [96, 96] matrix, so rope is x*cos + (x@R)*sin;
- the position-wise 3x3 average pool is one [soft tokens, patches] matrix built from the patch positions.
The position-table lookup is an index gather, like a token embedding, and runs on the host.

`emulate` runs that dataflow in torch so a host test can hold it equal to the official Gemma4VisionModel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

TILE = 32


def padded(n: int) -> int:
    return (n + TILE - 1) // TILE * TILE


def pad_head_rows(w: torch.Tensor, heads: int, d: int, dp: int) -> torch.Tensor:
    """[heads*d, in] projection weight -> [heads*dp, in] with zero rows after each head."""
    return F.pad(w.reshape(heads, d, -1), (0, 0, 0, dp - d)).reshape(heads * dp, -1)


def pad_head_cols(w: torch.Tensor, heads: int, d: int, dp: int) -> torch.Tensor:
    """[out, heads*d] output-projection weight -> [out, heads*dp] with zero columns after each head."""
    return F.pad(w.reshape(w.shape[0], heads, d), (0, dp - d)).reshape(w.shape[0], heads * dp)


def rotate_matrix(d: int, dp: int, ndim: int = 2) -> torch.Tensor:
    """R with x @ R == rotate_half applied to each of the ndim equal parts of x[..., :d]; padded columns stay zero."""
    r = torch.zeros(dp, dp)
    part = d // ndim
    half = part // 2
    for o in range(0, d, part):
        for j in range(half):
            r[o + half + j, o + j] = -1.0
            r[o + j, o + half + j] = 1.0
    return r


def rope_tables(positions: torch.Tensor, d: int, dp: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin [patches, dp] for (x, y) patch positions [patches, 2], as Gemma4VisionRotaryEmbedding computes them."""
    spatial = d // 2
    inv_freq = 1.0 / theta ** (torch.arange(0, spatial, 2, dtype=torch.float) / spatial)
    cos, sin = [], []
    for axis in range(2):
        freqs = positions[:, axis].float()[:, None] * inv_freq[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        cos.append(emb.cos())
        sin.append(emb.sin())
    pad = (0, dp - d)
    return F.pad(torch.cat(cos, -1), pad), F.pad(torch.cat(sin, -1), pad)


def pool_matrix(positions: torch.Tensor, k: int, length: int) -> torch.Tensor:
    """[length, patches] averaging weights of Gemma4VisionPooler._avg_pool_by_positions (padding rows are -1)."""
    clamped = positions.clamp(min=0)
    max_x = clamped[:, 0].max() + 1
    kernel = torch.div(clamped, k, rounding_mode="floor")
    idx = kernel[:, 0] + (max_x // k) * kernel[:, 1]
    return F.one_hot(idx.long(), length).float().T / (k * k)


def position_embeddings(table: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """[patches, hidden] = table[0][x] + table[1][y], zero for padding patches."""
    clamped = positions.clamp(min=0).long()
    emb = table[0][clamped[:, 0]] + table[1][clamped[:, 1]]
    return torch.where((positions == -1).all(-1, keepdim=True), 0.0, emb.float())


@dataclass(frozen=True)
class VisionShape:
    hidden: int
    heads: int
    head_dim: int
    intermediate: int
    layers: int
    eps: float
    theta: float
    pool: int

    @property
    def head_dim_padded(self) -> int:
        return padded(self.head_dim)

    @property
    def intermediate_padded(self) -> int:
        return padded(self.intermediate)

    @classmethod
    def from_config(cls, vc) -> "VisionShape":
        return cls(vc.hidden_size, vc.num_attention_heads, vc.head_dim, vc.intermediate_size, vc.num_hidden_layers,
                   vc.rms_norm_eps, vc.rope_parameters["rope_theta"], vc.pooling_kernel_size)


def layer_weights(get, prefix: str, s: VisionShape) -> dict[str, torch.Tensor]:
    """Device layout of one encoder layer: [in, out] matmul weights with padded heads and intermediate."""
    d, dp, h = s.head_dim, s.head_dim_padded, s.heads
    ip = s.intermediate_padded - s.intermediate
    a = f"{prefix}self_attn."
    m = f"{prefix}mlp."
    qkv = torch.cat([pad_head_rows(get(f"{a}{n}_proj.linear.weight"), h, d, dp) for n in "qkv"], 0)
    return {
        "qkv": qkv.T.contiguous(),
        "o": pad_head_cols(get(f"{a}o_proj.linear.weight"), h, d, dp).T.contiguous(),
        "q_norm": F.pad(get(f"{a}q_norm.weight"), (0, dp - d)),
        "k_norm": F.pad(get(f"{a}k_norm.weight"), (0, dp - d)),
        "gate": F.pad(get(f"{m}gate_proj.linear.weight"), (0, 0, 0, ip)).T.contiguous(),
        "up": F.pad(get(f"{m}up_proj.linear.weight"), (0, 0, 0, ip)).T.contiguous(),
        "down": F.pad(get(f"{m}down_proj.linear.weight"), (0, ip)).T.contiguous(),
        **{n: get(f"{prefix}{n}.weight") for n in ("input_layernorm", "post_attention_layernorm",
                                                    "pre_feedforward_layernorm", "post_feedforward_layernorm")},
    }


# ---- torch emulation of the device dataflow --------------------------------------------------------------------


def _rms(x: torch.Tensor, eps: float, width: int, w: torch.Tensor | None = None) -> torch.Tensor:
    y = x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) / width + eps)
    return y * w if w is not None else y


def emulate(get, s: VisionShape, pixel_values: torch.Tensor, positions: torch.Tensor, prefix: str = "model.",
            stages: dict | None = None) -> torch.Tensor:
    """Soft tokens [valid soft tokens, text hidden] for one image, following the device dataflow step by step."""
    n = positions.shape[0]
    h, dp = s.heads, s.head_dim_padded
    vt = f"{prefix}vision_tower."
    x = 2 * (pixel_values.float() - 0.5) @ get(f"{vt}patch_embedder.input_proj.weight").float().T
    x = x + position_embeddings(get(f"{vt}patch_embedder.position_embedding_table").float(), positions)
    if stages is not None:
        stages["vision.patch_embed"] = x
    pad = (positions == -1).all(-1)
    bias = torch.zeros(n, n).masked_fill(pad[None, :], float("-inf"))
    cos, sin = rope_tables(positions, s.head_dim, dp, s.theta)
    rot = rotate_matrix(s.head_dim, dp)
    for i in range(s.layers):
        w = {k: v.float() for k, v in layer_weights(get, f"{vt}encoder.layers.{i}.", s).items()}
        r = x
        y = _rms(x, s.eps, s.hidden, w["input_layernorm"])
        q, k, v = (y @ w["qkv"]).reshape(n, 3, h, dp).permute(1, 2, 0, 3)
        q = _rms(q, s.eps, s.head_dim, w["q_norm"])
        k = _rms(k, s.eps, s.head_dim, w["k_norm"])
        v = _rms(v, s.eps, s.head_dim)
        q = q * cos + (q @ rot) * sin
        k = k * cos + (k @ rot) * sin
        att = torch.softmax(q @ k.transpose(-1, -2) + bias, dim=-1) @ v
        y = att.permute(1, 0, 2).reshape(n, h * dp) @ w["o"]
        x = r + _rms(y, s.eps, s.hidden, w["post_attention_layernorm"])
        y = _rms(x, s.eps, s.hidden, w["pre_feedforward_layernorm"])
        y = (F.gelu(y @ w["gate"], approximate="tanh") * (y @ w["up"])) @ w["down"]
        x = x + _rms(y, s.eps, s.hidden, w["post_feedforward_layernorm"])
        if stages is not None:
            stages[f"vision.layer.{i}"] = x
    x = x.masked_fill(pad[:, None], 0.0)
    length = n // (s.pool * s.pool)
    pm = pool_matrix(positions, s.pool, length)
    valid = ~(pm == 0).all(dim=1)
    x = (pm @ x)[valid] * math.sqrt(s.hidden)
    x = (x - get(f"{vt}std_bias").float()) * get(f"{vt}std_scale").float()
    if stages is not None:
        stages["vision.out"] = x
    x = _rms(x, s.eps, s.hidden) @ get(f"{prefix}embed_vision.embedding_projection.weight").float().T
    if stages is not None:
        stages["vision.soft_tokens"] = x
    return x
