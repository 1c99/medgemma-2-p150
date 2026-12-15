"""Python API: ``MedGemma2.from_pretrained(...)`` and ``model(prompt, image=...)``, shared by the server.

Two backends run the same host code (the snapshot's processor and chat template, greedy decoding, its eos ids):

  tt        TTNN on one Blackhole p150, precision from the profile (`fast` or `accurate`, see PROFILES).
  cpu_fp32  the fp32 CPU reference (official transformers Gemma-4 modules, decoder layers streamed from the shards,
            about 10 GB of RAM; minutes per answer).

``MEDGEMMA2_BACKEND`` picks one (default ``tt``); a ``tt`` start that fails raises, it never falls back to CPU.
Weights resolve before any device opens: ``weights_dir``, then ``MEDGEMMA2_WEIGHTS_DIR``, then the HF snapshot of
``model_id`` at its pinned revision. ``MEDGEMMA2_SOURCE`` picks the default checkpoint (see ``tt_medgemma2.SOURCES``):
``medgemma2`` (gated MedGemma 2, the default) or ``gemma4`` (public Gemma-4 26B-A4B, the same architecture, the
development stand-in).
"""

from __future__ import annotations

import io
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tt_medgemma2 import PACKAGE_REPO, SOURCES, __version__

BACKENDS = ("tt", "cpu_fp32")
# Serving profile -> device precision row of tt/model.py PROFILES.
PROFILES = {"accurate": "bfp8", "fast": "bfp4-experts"}
ALLOW_PATTERNS = (
    "config.json", "generation_config.json", "model-*.safetensors", "model.safetensors.index.json",
    "processor_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
)


class InputError(ValueError):
    """A request the model refuses (the server answers 400)."""


class NonFiniteOutput(RuntimeError):
    """The model produced NaN or inf in a named output (the server answers 500 naming it)."""

    def __init__(self, name: str):
        super().__init__(f"non-finite values in {name}")
        self.output = name


def check_finite(name: str, t) -> None:
    import torch

    if not bool(torch.isfinite(t).all()):
        raise NonFiniteOutput(name)


@dataclass
class MedGemma2Output:
    text: str
    token_ids: list[int]
    finish_reason: str  # "stop" (an eos id was generated) or "length" (max_new_tokens reached)
    prompt_tokens: int
    backend: str
    profile: str
    weights: str
    timing_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"model": MedGemma2.MODEL_NAME, "weights": self.weights, "backend": self.backend,
                "profile": self.profile, "text": self.text, "token_ids": list(self.token_ids),
                "finish_reason": self.finish_reason,
                "usage": {"prompt_tokens": self.prompt_tokens, "completion_tokens": len(self.token_ids),
                          "total_tokens": self.prompt_tokens + len(self.token_ids)},
                "timing_ms": dict(self.timing_ms)}


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(f"{MedGemma2.ENV_PREFIX}_{name}") or default


def image_pixel_cap(env=None) -> int:
    env = os.environ if env is None else env
    raw = env.get(f"{MedGemma2.ENV_PREFIX}_MAX_IMAGE_PIXELS") or str(MedGemma2.MAX_IMAGE_PIXELS)
    try:
        cap = int(raw)
    except ValueError:
        cap = 0
    if cap <= 0:
        raise ValueError(f"{MedGemma2.ENV_PREFIX}_MAX_IMAGE_PIXELS={raw!r}: expected a positive integer")
    return cap


def png_bit_depth(src) -> int:
    """The IHDR bit depth (byte 24) of PNG bytes or a PNG file."""
    if isinstance(src, (bytes, bytearray)):
        return src[24]
    with open(src, "rb") as f:
        return f.read(25)[24]


def load_image(image, max_pixels: int | None = None):
    """Path, bytes, PIL image or HxWx3 uint8 array -> RGB PIL image. Encoded images must be PNG or JPEG, at most
    `max_pixels`, and 8 bits per channel (deeper images would be clipped by the RGB conversion)."""
    from PIL import Image, UnidentifiedImageError

    try:
        if isinstance(image, Image.Image):
            im = image
        elif isinstance(image, (str, Path, bytes, bytearray)):
            src = io.BytesIO(image) if isinstance(image, (bytes, bytearray)) else image
            im = Image.open(src, formats=["PNG", "JPEG"])
            if im.format == "PNG" and png_bit_depth(image) > 8:
                raise InputError(f"image: {png_bit_depth(image)}-bit PNG is deeper than 8-bit; window it to 8-bit first")
        elif hasattr(image, "shape") and len(image.shape) == 3 and image.shape[-1] == 3:
            if str(getattr(image, "dtype", "")) != "uint8":
                raise InputError(f"image: array dtype {image.dtype} is not 8-bit (uint8); window it to 8-bit first")
            im = Image.fromarray(image)
        else:
            raise InputError(f"image: unsupported type {type(image).__name__}")
        if im.mode == "F" or im.mode.startswith("I"):
            raise InputError(f"image: mode {im.mode} is deeper than 8-bit; window it to 8-bit first")
        cap = max_pixels or image_pixel_cap()
        if im.width * im.height > cap:
            raise InputError(f"image: {im.width}x{im.height} is over {cap} pixels ({MedGemma2.ENV_PREFIX}_MAX_IMAGE_PIXELS)")
        im.load()
        return im.convert("RGB")
    except Image.DecompressionBombError as e:
        raise InputError(f"image: {e}") from None
    except UnidentifiedImageError:
        raise InputError("image: not a decodable PNG or JPEG file") from None
    except OSError as e:
        raise InputError(f"image: cannot decode ({e})") from None


def build_messages(prompt: str | None, image=None, system: str | None = None,
                   max_pixels: int | None = None) -> list[dict]:
    if not prompt or not prompt.strip():
        raise InputError("prompt: empty")
    user = [{"type": "text", "text": prompt}]
    if image is not None:
        user.insert(0, {"type": "image", "image": load_image(image, max_pixels)})
    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []
    return msgs + [{"role": "user", "content": user}]


def check_messages(messages: list[dict], max_pixels: int | None = None) -> list[dict]:
    """An optional text-only system message first, then user and assistant turns alternating from user and ending
    with user. Content is a string or text/image parts, at most one image per request."""
    if not isinstance(messages, list):
        raise InputError("messages: expected a list of {role, content} dicts")
    out, images = [], 0
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise InputError(f"messages[{i}]: expected a {{role, content}} dict")
        role, content = m.get("role"), m.get("content")
        if not isinstance(content, (str, list, type(None))):
            raise InputError(f"messages[{i}].content: expected a string or a list of parts")
        if role not in ("system", "user", "assistant"):
            raise InputError(f"messages: role {role!r} is not system, user or assistant")
        parts = []
        for p in [{"type": "text", "text": content}] if isinstance(content, str) else list(content or []):
            if not isinstance(p, dict):
                raise InputError(f"messages[{i}]: content part {p!r} is not a dict")
            if p.get("type") == "image":
                if role != "user":
                    raise InputError(f"messages[{i}]: only a user message takes an image")
                images += 1
                parts.append({"type": "image", "image": load_image(p.get("image"), max_pixels)})
            elif p.get("type") == "text" and isinstance(p.get("text"), str):
                parts.append({"type": "text", "text": p["text"]})
            else:
                raise InputError(f"messages: unsupported content part {p.get('type')!r}")
        if role == "system":
            if i != 0:
                raise InputError(f"messages[{i}]: a system message is only allowed first")
        else:
            turns = sum(o["role"] != "system" for o in out)
            want = "user" if turns % 2 == 0 else "assistant"
            if role != want:
                raise InputError(f"messages[{i}]: expected a {want} turn (user and assistant alternate, user first)")
        out.append({"role": role, "content": parts})
    if images > 1:
        raise InputError("messages: at most one image per request")
    if not out or out[-1]["role"] != "user":
        raise InputError("messages: the last message must be from the user")
    return out


class MedGemma2:
    DEFAULT_SOURCE = "medgemma2"
    MODEL_NAME = "medgemma-2-p150"
    ENV_PREFIX = "MEDGEMMA2"
    DEFAULT_PROFILE = "accurate"
    DEFAULT_MAX_NEW_TOKENS = 64
    MAX_NEW_TOKENS = 1024
    MAX_IMAGE_PIXELS = 40_000_000

    def __init__(self, *, processor, backend: str, profile: str, weights: dict, runner, close, device: dict,
                 stop_ids: list[int], max_seq_len: int, max_image_pixels: int | None = None):
        self.processor, self.backend, self.profile = processor, backend, profile
        self.max_image_pixels = max_image_pixels or image_pixel_cap()
        self._weights, self._runner, self._close, self._device = weights, runner, close, device
        self.stop_ids, self.max_seq_len = list(stop_ids), max_seq_len
        self.warmup_ms: float | None = None

    @classmethod
    def default_source(cls):
        name = _env("SOURCE", cls.DEFAULT_SOURCE)
        if name not in SOURCES:
            raise ValueError(f"{cls.ENV_PREFIX}_SOURCE={name!r}: expected one of {sorted(SOURCES)}")
        return SOURCES[name]

    @classmethod
    def resolve_weights(cls, model_id: str | None = None, revision: str | None = None,
                        weights_dir: str | Path | None = None) -> tuple[Path, dict]:
        source = cls.default_source()
        repo = model_id or source.repo
        rev = revision or (source.revision if repo == source.repo else None)
        local = weights_dir or _env("WEIGHTS_DIR")
        if local:
            path = Path(local)
            if not (path / "config.json").is_file():
                raise FileNotFoundError(f"{path} is not a Gemma-4 snapshot (no config.json)")
            return path, {"repo": repo, "revision": rev, "local_dir": str(path)}
        if rev is None:
            raise ValueError(f"{repo}: no pinned revision; pass revision= or weights_dir=")
        from huggingface_hub import constants, snapshot_download

        gated = source.gated and repo == source.repo and not constants.HF_HUB_OFFLINE
        path = snapshot_download(repo, revision=rev, allow_patterns=list(ALLOW_PATTERNS),
                                 local_files_only=constants.HF_HUB_OFFLINE, token=True if gated else None)
        return Path(path), {"repo": repo, "revision": rev}

    @classmethod
    def from_pretrained(cls, model_id: str | None = None, *, revision: str | None = None, profile: str | None = None,
                        backend: str | None = None, device_id: int | None = None, weights_dir: str | Path | None = None,
                        warmup: bool | None = None) -> "MedGemma2":
        profile = profile or _env("PROFILE", cls.DEFAULT_PROFILE)
        backend = backend or _env("BACKEND", "tt")
        device_id = int(device_id if device_id is not None else os.environ.get("TT_DEVICE_ID") or 0)
        if profile not in PROFILES:
            raise ValueError(f"profile {profile!r}: expected one of {sorted(PROFILES)}")
        if backend not in BACKENDS:
            raise ValueError(f"backend {backend!r}: expected one of {BACKENDS}")
        if device_id != 0:
            raise ValueError("one chip per process: select it with TT_METAL_VISIBLE_DEVICES, device_id stays 0")
        max_image_pixels = image_pixel_cap()
        if warmup is None:
            warmup = _env("WARMUP", "text") != "none"
        from tt_medgemma2.host_kernels import pin

        host_kernels = pin()
        path, weights = cls.resolve_weights(model_id, revision, weights_dir)
        from transformers import AutoProcessor

        from tt_medgemma2.host.preprocess import stop_token_ids

        processor = AutoProcessor.from_pretrained(path)
        if backend == "tt":
            from tt_medgemma2.tt.session import MAX_SEQ_LEN, TTSession

            session = TTSession(PROFILES[profile], path, source=weights["repo"])
            runner, close, max_seq_len = session.generate, session.close, MAX_SEQ_LEN
            device = {"backend": "tt", "arch": "blackhole", "mesh_shape": "1x1", "dispatch": session.dispatch,
                      "grid": f"{session.grid[0]}x{session.grid[1]}", "device_id": 0,
                      "decode_trace": session.engine.trace_decode}
        else:
            import torch

            from tt_medgemma2.reference.streaming import build

            stream = build(path, torch.float32)

            @torch.inference_mode()
            def runner(batch, max_new_tokens, stops, check=None):
                from tt_medgemma2.tt.engine import Generation

                t0 = time.perf_counter()
                out = stream.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                                            eos_token_id=sorted(stops), output_logits=True, return_dict_in_generate=True)
                if check:
                    for row in out.logits:
                        check("logits", row)
                tokens = out.sequences[0, batch["input_ids"].shape[1]:].tolist()
                return Generation(tokens, {"generate": round((time.perf_counter() - t0) * 1e3, 3)})

            close, max_seq_len = (lambda: None), 8192
            device = {"backend": "cpu_fp32", "device": "cpu", "torch_threads": torch.get_num_threads()}
        device["host_kernels"] = host_kernels
        try:
            model = cls(processor=processor, backend=backend, profile=profile, weights=weights, runner=runner,
                        close=close, device=device, stop_ids=stop_token_ids(path), max_seq_len=max_seq_len,
                        max_image_pixels=max_image_pixels)
            if warmup:
                t0 = time.perf_counter()
                model("Warm-up.", max_new_tokens=2)
                model.warmup_ms = (time.perf_counter() - t0) * 1e3
        except BaseException:
            close()
            raise
        return model

    def __call__(self, prompt: str | None = None, image=None, *, system: str | None = None,
                 messages: list[dict] | None = None, max_new_tokens: int | None = None) -> MedGemma2Output:
        from tt_medgemma2.host.preprocess import decode, encode

        t0 = time.perf_counter()
        n = self.DEFAULT_MAX_NEW_TOKENS if max_new_tokens is None else int(max_new_tokens)
        if not 1 <= n <= self.MAX_NEW_TOKENS:
            raise InputError(f"max_new_tokens {n}: expected 1..{self.MAX_NEW_TOKENS}")
        cap = self.max_image_pixels
        msgs = check_messages(messages, cap) if messages is not None else build_messages(prompt, image, system, cap)
        batch = encode(self.processor, msgs)
        prompt_tokens = int(batch["input_ids"].shape[1])
        if prompt_tokens + n > self.max_seq_len:
            raise InputError(f"prompt of {prompt_tokens} tokens + max_new_tokens {n} exceeds {self.max_seq_len}")
        t1 = time.perf_counter()
        gen = self._runner(batch, n, set(self.stop_ids), check_finite)
        t2 = time.perf_counter()
        ids = gen.tokens
        stopped = bool(ids) and ids[-1] in self.stop_ids
        out = MedGemma2Output(text=decode(self.processor, ids), token_ids=ids,
                              finish_reason="stop" if stopped else "length", prompt_tokens=prompt_tokens,
                              backend=self.backend, profile=self.profile,
                              weights=f"{self._weights['repo']}@{self._weights['revision']}")
        t3 = time.perf_counter()
        out.timing_ms = {"preprocess": round((t1 - t0) * 1e3, 3), **gen.timing_ms,
                         "generate": round((t2 - t1) * 1e3, 3), "postprocess": round((t3 - t2) * 1e3, 3),
                         "model_total": round((t3 - t0) * 1e3, 3)}
        return out

    @property
    def device_info(self) -> dict[str, Any]:
        return dict(self._device)

    @property
    def info(self) -> dict[str, Any]:
        if self.backend == "tt":
            from tt_medgemma2.tt.model import PROFILES as ROWS

            precision = {"name": PROFILES[self.profile], **ROWS[PROFILES[self.profile]]}
        else:
            precision = {"name": "cpu_fp32", "weights": "float32", "attention": "eager"}
        return {"model": self.MODEL_NAME, "version": __version__, "backend": self.backend, "profile": self.profile,
                "precision": precision, "weights": dict(self._weights), "warmup_ms": self.warmup_ms,
                "max_new_tokens": self.MAX_NEW_TOKENS, "max_seq_len": self.max_seq_len,
                "stop_token_ids": list(self.stop_ids), "source": {"repo": PACKAGE_REPO, "license": "Apache-2.0"}}

    def close(self) -> None:
        if self._close is not None:
            self._close()
            self._close = None

    def __enter__(self) -> "MedGemma2":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

