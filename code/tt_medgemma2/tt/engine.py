"""Generation on the p150: prompt embeddings (with device vision soft tokens), masked prefill, greedy decode.

Decode runs eagerly or by replaying a captured metal trace whose inputs (token embedding, position) are copied into
persistent device tensors each step. Replay equals eager bit for bit (`code/scripts/run_decode_trace.py`, and the
text, image, text sequence of `tests/test_e2e_device.py`).

One trace per request: `generate` runs the request's first decode step eagerly, captures the same step right after it,
replays it for the remaining steps and releases it when the request ends, also on failure. No trace is alive while a
prefill, the vision tower or another request allocates on the device, so none of their buffers can sit in addresses a
replay writes to. A trace kept across requests hung the card in the Qwen4 port (eager prefill between replays).
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


LM_HEAD_CHUNK = 256


def host_logits(t) -> torch.Tensor:
    """fp32 host copy of device logits, freeing the device tensor; host tensors pass through."""
    if isinstance(t, torch.Tensor):
        return t.float()
    import ttnn

    out = ttnn.to_torch(t).float()
    t.deallocate(True)
    return out


@contextlib.contextmanager
def lm_head_in_chunks(model, chunk: int):
    """While active, the model's prefill lm_head projects `chunk` rows at a time and returns host fp32 logits
    [1, 1, rows, vocab], so the full-vocab logits of a long prompt never sit on the device at once."""
    import ttnn

    original = model._apply_lm_head

    def apply(hidden, is_decode=False, **kwargs):
        if is_decode:
            return original(hidden, is_decode=is_decode, **kwargs)
        rows, width = hidden.shape[-2], hidden.shape[-1]
        parts = []
        for start in range(0, rows, chunk):
            piece = ttnn.slice(hidden, (0, 0, start, 0), (1, 1, min(start + chunk, rows), width))
            parts.append(host_logits(original(piece, is_decode=False, **kwargs)))
        hidden.deallocate(True)
        return torch.cat([p.reshape(-1, p.shape[-1]) for p in parts])[None, None]

    model._apply_lm_head = apply
    try:
        yield
    finally:
        model._apply_lm_head = original


def padded_len(n: int) -> int:
    """Prefill length bucket: the next power of two, at least 32."""
    return max(32, 1 << (n - 1).bit_length())


@dataclass
class Request:
    """One prompt as the processor returns it, batch dimension removed."""

    input_ids: torch.Tensor  # [S]
    mm_token_type_ids: torch.Tensor | None = None  # [S], 1 on image tokens
    pixel_values: torch.Tensor | None = None  # [patches, 768]
    image_position_ids: torch.Tensor | None = None  # [patches, 2]

    @classmethod
    def from_batch(cls, batch: dict) -> "Request":
        def one(k):
            v = batch.get(k)
            return None if v is None else v[0]

        return cls(one("input_ids"), one("mm_token_type_ids"), one("pixel_values"), one("image_position_ids"))

    @property
    def has_image(self) -> bool:
        return self.pixel_values is not None


@dataclass
class Generation:
    tokens: list[int]
    timing_ms: dict[str, float] = field(default_factory=dict)


class Engine:
    def __init__(self, mesh, model, args, kv, page_table, image_token_id: int, tower=None, trace_decode: bool = True):
        self.mesh, self.model, self.args, self.kv, self.page_table = mesh, model, args, kv, page_table
        self.image_token_id = image_token_id
        self.tower = tower
        self.trace_decode = trace_decode
        self._trace = None

    # ---- prompt -----------------------------------------------------------------------------------------------
    def image_features(self, req: Request) -> torch.Tensor:
        """Soft tokens [valid soft tokens, hidden] of the request's image from the device tower."""
        from .taps import to_host

        img = self.tower.prepare(req.pixel_values, req.image_position_ids)
        return to_host(self.tower(img)).reshape(-1, self.args.hidden_size)[: img.valid_tokens]

    def host_embeds(self, ids: torch.Tensor, features: torch.Tensor | None = None) -> torch.Tensor:
        """Token embedding x sqrt(hidden), as the official model; image-token rows replaced by `features`."""
        x = F.embedding(ids.reshape(-1).long(), self.model._embed_weight_cpu).float() * self.model.embed_scale
        if features is not None:
            rows = (ids.reshape(-1) == self.image_token_id).nonzero().flatten()
            if rows.numel() != features.shape[0]:
                raise ValueError(f"{features.shape[0]} soft tokens for {rows.numel()} image tokens")
            x[rows] = features.float()
        return x

    def to_device(self, x: torch.Tensor):
        import ttnn

        x = x.reshape(-1, x.shape[-1])
        x = F.pad(x, (0, 0, 0, padded_len(x.shape[0]) - x.shape[0]))
        return ttnn.from_torch(x.reshape(1, 1, *x.shape).to(torch.bfloat16), device=self.mesh,
                               layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)

    # ---- prefill and decode ----------------------------------------------------------------------------------
    def prefill(self, x, rows: int, mm: torch.Tensor | None = None, all_rows: bool = False) -> torch.Tensor:
        """Logits of a prefill over device embeddings `x` holding `rows` valid tokens: [1, vocab] for the last token,
        or [rows, vocab] with `all_rows`. With image tokens in `mm`, every layer attends with the image-block mask,
        and a layer that does not is an error.

        The last-token form passes the last valid index to the model, so lm_head runs on one 32-row tile and the
        bounded sliding ring fill knows the valid length (upstream `prefill_valid_len`). Decode follows only this
        form. `all_rows` runs lm_head
        over LM_HEAD_CHUNK rows at a time (a 2048-row prompt would need 1 GiB of logits on the device at once)."""
        with contextlib.ExitStack() as stack:
            if all_rows:
                stack.enter_context(lm_head_in_chunks(self.model, LM_HEAD_CHUNK))
            if mm is not None and bool((mm != 0).any()):
                from .image_attention import image_attention

                mm = F.pad(mm.reshape(-1)[:rows], (0, max(0, rows - mm.numel())))
                calls = stack.enter_context(image_attention(self.mesh, mm, x.shape[-2],
                                                            {None, self.args.sliding_window}))
            else:
                calls = None
            logits = self.model.ttnn_prefill_forward(x, page_table=self.page_table, kv_cache=self.kv,
                                                     get_last_token=-1 if all_rows else rows - 1)
        if calls is not None and len(calls) != len(self.model.layers):
            raise RuntimeError(f"image mask reached {len(calls)} of {len(self.model.layers)} layers")
        out = host_logits(logits)
        out = out.reshape(-1, out.shape[-1])[:, : self.args.vocab_size]
        return out[:rows] if all_rows else out[(rows - 1) % 32][None]

    def _decode_inputs(self, token: int, pos: int):
        import ttnn

        embeds, _ = self.model.compute_host_embeddings(token)
        return (ttnn.from_torch(embeds, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16),
                ttnn.from_torch(F.pad(torch.tensor([[pos]], dtype=torch.int32), (0, 31)),
                                layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint32),
                ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), layout=ttnn.ROW_MAJOR_LAYOUT,
                                dtype=ttnn.int32))

    def _decode_forward(self, x, p, p32):
        """Device logits of one decode step as the batch row alone, row-major [1, 1, 1, vocab]: the host reads back
        512 KiB instead of the 32-row tile (16 MiB) that it would also have to untilize: 0.1 ms instead of 3.7 ms, for
        52 us on the device. Same values."""
        import ttnn

        logits, _ = self.model.ttnn_decode_forward(x=x, current_pos=p, rot_mat_idxs=p32, page_table=self.page_table,
                                                   kv_cache=self.kv)
        out = ttnn.untilize_with_unpadding(logits, output_tensor_end=(0, 0, 0, logits.shape[-1] - 1))
        logits.deallocate(True)
        return out

    def decode(self, token: int, pos: int) -> torch.Tensor:
        """Logits [vocab] of one decode step: `token` at position `pos`."""
        import ttnn

        if self._trace is not None:
            trace, dev, out = self._trace
            for h, d in zip(self._decode_inputs(token, pos), dev):
                ttnn.copy_host_to_device_tensor(h, d)
            ttnn.execute_trace(self.mesh, trace, cq_id=0, blocking=False)
            return ttnn.to_torch(out).float().reshape(-1)[: self.args.vocab_size]
        logits = self._decode_forward(*[h.to(self.mesh) for h in self._decode_inputs(token, pos)])
        out = ttnn.to_torch(logits).float().reshape(-1)[: self.args.vocab_size]
        logits.deallocate(True)
        return out

    def capture_decode(self, token: int, pos: int) -> torch.Tensor:
        """Logits [vocab] of the decode step `token` at `pos`, run eagerly (which also compiles every program), then
        the same step captured as the trace that `decode` replays until `release_trace`. A failed capture is ended
        and released before the error propagates."""
        import ttnn

        dev = [h.to(self.mesh) for h in self._decode_inputs(token, pos)]
        logits = self._decode_forward(*dev)
        first = ttnn.to_torch(logits).float().reshape(-1)[: self.args.vocab_size]
        logits.deallocate(True)
        trace = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        try:
            out = self._decode_forward(*dev)
            ttnn.end_trace_capture(self.mesh, trace, cq_id=0)
        except BaseException:
            with contextlib.suppress(Exception):
                ttnn.end_trace_capture(self.mesh, trace, cq_id=0)
            with contextlib.suppress(Exception):
                ttnn.release_trace(self.mesh, trace)
            raise
        self._trace = (trace, dev, out)
        return first

    def release_trace(self) -> None:
        import ttnn

        if self._trace is not None:
            ttnn.release_trace(self.mesh, self._trace[0])
            self._trace = None

    @property
    def traced(self) -> bool:
        return self._trace is not None

    # ---- generation ------------------------------------------------------------------------------------------
    def generate(self, req: Request, max_new_tokens: int, stops: set[int], check=None) -> Generation:
        """Greedy decoding until a stop id or `max_new_tokens`. `check(name, tensor)` sees every logits row (the
        API uses it to refuse non-finite output)."""
        t0 = time.perf_counter()
        features = self.image_features(req) if req.has_image else None
        t1 = time.perf_counter()
        n = req.input_ids.shape[0]
        logits = self.prefill(self.to_device(self.host_embeds(req.input_ids, features)), n, req.mm_token_type_ids)
        last = logits[-1]
        if check:
            check("logits", last)
        t2 = time.perf_counter()
        tokens = [int(last.argmax())]
        try:
            while len(tokens) < max_new_tokens and tokens[-1] not in stops:
                pos = n + len(tokens) - 1
                if self.trace_decode and self._trace is None:
                    out = self.capture_decode(tokens[-1], pos)
                else:
                    out = self.decode(tokens[-1], pos)
                if check:
                    check("logits", out)
                tokens.append(int(out.argmax()))
        finally:
            self.release_trace()
        t3 = time.perf_counter()
        steps = max(1, len(tokens) - 1)
        return Generation(tokens, {"vision": round((t1 - t0) * 1e3, 3), "prefill": round((t2 - t1) * 1e3, 3),
                                   "decode": round((t3 - t2) * 1e3, 3),
                                   "decode_per_token": round((t3 - t2) * 1e3 / steps, 3)})
