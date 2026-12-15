"""Gemma-4 vision tower and multimodal projector on the p150, following `vision_prep.emulate` op for op.

Host work per image: the patch position-table gather, rope cos/sin, the pooling matrix and the key padding mask.
Everything else (patch projection, 27 encoder layers, pooling, scaling, standardize, projector) runs on the device.
Rows are padded to a multiple of 256 so SDPA can use 256-row chunks; padded keys are masked out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..vision_prep import VisionShape, layer_weights, pool_matrix, position_embeddings, rope_tables, rotate_matrix

ROW_CHUNK = 256
NEG = -1e9


def rows_padded(n: int) -> int:
    return (n + ROW_CHUNK - 1) // ROW_CHUNK * ROW_CHUNK


@dataclass
class ImageInputs:
    """Device inputs of one image, built on the host."""

    patches: object  # [1,1,Np,3*16*16] pixels scaled to [-1, 1]
    pos_embed: object  # [1,1,Np,hidden]
    cos: object  # [1,1,Np,dp]
    sin: object
    mask: object  # [1,1,Np,Np] 0 for valid keys, NEG for padded ones
    pool: object  # [1,1,Lp,Np]
    valid_tokens: int


class TtVisionTower:
    def __init__(self, mesh, get, shape: VisionShape, weight_dtype=None, prefix: str = "model.",
                 residual_fp32: bool = True):
        import ttnn

        self.mesh, self.s = mesh, shape
        # The residual stream grows to |x| ~ 2700 by layer 26; in bf16 that alone costs about 7% NRMSE at the output.
        self.residual_dtype = ttnn.float32 if residual_fp32 else ttnn.bfloat16
        self.weight_dtype = weight_dtype or ttnn.bfloat16
        vt = f"{prefix}vision_tower."
        self.table = get(f"{vt}patch_embedder.position_embedding_table").float()
        self.input_proj = self._w(get(f"{vt}patch_embedder.input_proj.weight").T)
        self.layers = []
        for i in range(shape.layers):
            w = layer_weights(get, f"{vt}encoder.layers.{i}.", shape)
            self.layers.append({k: self._w(v) if v.dim() == 2 else self._vec(v) for k, v in w.items()})
        self.rot = self._w(rotate_matrix(shape.head_dim, shape.head_dim_padded), ttnn.bfloat16)
        self.std_bias = self._vec(get(f"{vt}std_bias"))
        self.std_scale = self._vec(get(f"{vt}std_scale"))
        self.projector = self._w(get(f"{prefix}embed_vision.embedding_projection.weight").T)
        self.ckc = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                          math_approx_mode=False, fp32_dest_acc_en=True,
                                                          packer_l1_acc=True)
        grid = mesh.compute_with_storage_grid_size()
        self.sdpa = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=ROW_CHUNK,
                                           k_chunk_size=ROW_CHUNK, exp_approx_mode=False)

    def _w(self, w: torch.Tensor, dtype=None):
        import ttnn

        return ttnn.from_torch(w.contiguous().reshape(1, 1, *w.shape).to(torch.bfloat16), device=self.mesh,
                               layout=ttnn.TILE_LAYOUT, dtype=dtype or self.weight_dtype)

    def _vec(self, v: torch.Tensor):
        import ttnn

        return ttnn.from_torch(v.reshape(1, 1, 1, -1).to(torch.bfloat16), device=self.mesh, layout=ttnn.TILE_LAYOUT,
                               dtype=ttnn.bfloat16)

    def _host(self, t: torch.Tensor, dtype=None):
        import ttnn

        dtype = dtype or ttnn.bfloat16
        host = t.reshape(1, 1, *t.shape).to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16)
        return ttnn.from_torch(host, device=self.mesh, layout=ttnn.TILE_LAYOUT, dtype=dtype)

    def prepare(self, pixel_values: torch.Tensor, positions: torch.Tensor) -> ImageInputs:
        """pixel_values [patches, 768] in [0, 1], positions [patches, 2] (x, y; -1 for padding)."""
        s = self.s
        n = positions.shape[0]
        np_ = rows_padded(n)
        rows = (0, 0, 0, np_ - n)
        cos, sin = rope_tables(positions, s.head_dim, s.head_dim_padded, s.theta)
        pad = (positions == -1).all(-1)
        key_bad = torch.cat([pad, torch.ones(np_ - n, dtype=torch.bool)])
        mask = torch.zeros(np_, np_).masked_fill(key_bad[None, :], NEG)
        length = n // (s.pool * s.pool)
        # Ones instead of 1/k^2 so the bf16 matrix is exact; the 1/k^2 goes into the sqrt(hidden) scale. Padding
        # patches are zeroed by the official pooler before averaging, which is a zero column here.
        pm = pool_matrix(positions, s.pool, length)
        valid = int((~(pm == 0).all(dim=1)).sum())
        pm = (pm * s.pool * s.pool).masked_fill(pad[None, :], 0.0)
        pm = F.pad(pm, (0, np_ - n, 0, (-length) % 32))
        return ImageInputs(
            patches=self._host(F.pad(2 * (pixel_values.float() - 0.5), rows)),
            pos_embed=self._host(F.pad(position_embeddings(self.table, positions), rows)),
            cos=self._host(F.pad(cos, rows)), sin=self._host(F.pad(sin, rows)),
            mask=self._host(mask), pool=self._host(pm), valid_tokens=valid)

    def _norm(self, x, w=None):
        import ttnn

        return ttnn.rms_norm(x, epsilon=self.s.eps, weight=w, compute_kernel_config=self.ckc)

    def _head_norm(self, x, w=None):
        """RMSNorm over the true head_dim of zero-padded heads [1, H, Np, dp]."""
        import ttnn

        ss = ttnn.sum(ttnn.mul(x, x), dim=-1, keepdim=True)
        inv = ttnn.rsqrt(ttnn.add(ttnn.mul(ss, 1.0 / self.s.head_dim), self.s.eps))
        y = ttnn.mul(x, inv)
        return ttnn.mul(y, w) if w is not None else y

    def _rope(self, x, img: ImageInputs):
        import ttnn

        rotated = ttnn.matmul(x, self.rot, compute_kernel_config=self.ckc)
        return ttnn.add(ttnn.mul(x, img.cos), ttnn.mul(rotated, img.sin))

    def _residual_add(self, x, y):
        import ttnn

        if self.residual_dtype != ttnn.bfloat16:
            y = ttnn.typecast(y, self.residual_dtype)
        return ttnn.add(x, y)

    def _branch_in(self, x, w):
        import ttnn

        if self.residual_dtype != ttnn.bfloat16:
            x = ttnn.typecast(x, ttnn.bfloat16)
        return self._norm(x, w)

    def layer(self, x, w: dict, img: ImageInputs):
        import ttnn

        h = self.s.heads
        y = self._branch_in(x, w["input_layernorm"])
        qkv = ttnn.linear(y, w["qkv"], compute_kernel_config=self.ckc)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=h, num_kv_heads=h, transpose_k_heads=False)
        q = self._rope(self._head_norm(q, w["q_norm"]), img)
        k = self._rope(self._head_norm(k, w["k_norm"]), img)
        v = self._head_norm(v)
        att = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=False, attn_mask=img.mask, scale=1.0,
                                                            program_config=self.sdpa, compute_kernel_config=self.ckc)
        att = ttnn.experimental.nlp_concat_heads(att)
        y = ttnn.linear(att, w["o"], compute_kernel_config=self.ckc)
        x = self._residual_add(x, self._norm(y, w["post_attention_layernorm"]))
        y = self._branch_in(x, w["pre_feedforward_layernorm"])
        gate = ttnn.gelu(ttnn.linear(y, w["gate"], compute_kernel_config=self.ckc), variant=ttnn.GeluVariant.Tanh)
        y = ttnn.mul(gate, ttnn.linear(y, w["up"], compute_kernel_config=self.ckc))
        y = ttnn.linear(y, w["down"], compute_kernel_config=self.ckc)
        return self._residual_add(x, self._norm(y, w["post_feedforward_layernorm"]))

    def __call__(self, img: ImageInputs, keep=None):
        """Soft tokens [1,1,Lp,text hidden] (first img.valid_tokens rows valid). `keep(name, tensor)` sees stages."""
        import ttnn

        x = ttnn.add(ttnn.linear(img.patches, self.input_proj, compute_kernel_config=self.ckc), img.pos_embed)
        if self.residual_dtype != ttnn.bfloat16:
            x = ttnn.typecast(x, self.residual_dtype)
        if keep:
            keep("vision.patch_embed", x)
        for i, w in enumerate(self.layers):
            x = self.layer(x, w, img)
            if keep:
                keep(f"vision.layer.{i}", x)
        x = ttnn.matmul(img.pool, ttnn.typecast(x, ttnn.bfloat16) if self.residual_dtype != ttnn.bfloat16 else x,
                        compute_kernel_config=self.ckc)
        x = ttnn.mul(x, math.sqrt(self.s.hidden) / (self.s.pool * self.s.pool))
        x = ttnn.mul(ttnn.sub(x, self.std_bias), self.std_scale)
        if keep:
            keep("vision.out", x)
        x = ttnn.linear(self._norm(x), self.projector, compute_kernel_config=self.ckc)
        if keep:
            keep("vision.soft_tokens", x)
        return x
