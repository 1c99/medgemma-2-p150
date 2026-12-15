"""ASGI app of medgemma-2-p150, served by tt-model-manager as ``kind: tt-dit-server``::

    python -m uvicorn --host 0.0.0.0 --port 20000 --lifespan on tt_medgemma2.server.app:app

Routes: ``GET /``, ``/health`` and ``/v1/health`` (always 200: ok / starting / error), ``/info``, ``/v1/models``,
``POST /predict`` and ``POST /v1/chat/completions`` (non-streaming, greedy). Errors: 400 bad input, 413 body over
``MEDGEMMA2_MAX_BODY_MB``, 422 schema error on ``/predict``, 503 while starting, 500 inference failure or non-finite
output. Importing this module reads no environment, opens no device and downloads nothing. The lifespan reads the
environment and builds the model with ``MedGemma2.from_pretrained`` (weights, then device, then warm-up), so uvicorn's
``Application startup complete`` means ready. A failed start raises: uvicorn exits non-zero, there is no CPU fallback.
SIGTERM closes the model under the lock. Both POST routes call the Python API, so ``/predict`` returns exactly
``model(...).to_dict()`` plus the server's timings.

Environment (lifespan only): ``HF_MODEL`` (default: the ``MEDGEMMA2_SOURCE`` checkpoint,
google/medgemma-2-26B-A4B-it unless set), ``TT_MODEL_WEIGHTS_REVISION`` (then ``TT_WEIGHTS_REVISION``), ``MEDGEMMA2_WEIGHTS_DIR``,
``MEDGEMMA2_BACKEND``, ``MEDGEMMA2_PROFILE``, ``MEDGEMMA2_WARMUP``, ``MEDGEMMA2_MAX_BODY_MB`` (default 32),
``MEDGEMMA2_MAX_IMAGE_PIXELS`` (default 40000000), ``TT_MESH_SHAPE`` (only 1x1), ``TT_DEVICE_ID``,
``TT_DISPATCH_CORE_TYPE``.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

MODEL_NAME = "medgemma-2-p150"
ENV_PREFIX = "MEDGEMMA2"
TASK = "medical image and text question answering (image-text-to-text)"
HARDWARE = "Tenstorrent Blackhole p150 (single chip) via tt-nn"
CHAT_FIELDS = {"model", "messages", "max_tokens", "temperature"}
log = logging.getLogger("tt_medgemma2.server")
_SHAPE = re.compile(r"^\s*[\(\[]?\s*(\d+)\s*[xX,]\s*(\d+)\s*[\)\]]?\s*$")
_DATA_URL = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,(.*)$", re.S)


def parse_mesh_shape(value: Optional[str]) -> tuple:
    """``"1x1"`` / ``"(1, 1)"`` / ``"1,1"`` -> ``(1, 1)``; unset -> ``(1, 1)``."""
    if value is None or not value.strip():
        return (1, 1)
    m = _SHAPE.match(value)
    if not m:
        raise RuntimeError(f"TT_MESH_SHAPE={value!r} is not a mesh shape; expected '1x1', '(1, 1)' or '1,1'")
    return (int(m.group(1)), int(m.group(2)))


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ImageSpec(_Strict):
    data: str  # base64 PNG or JPEG bytes, 8 bits per channel
    format: Literal["auto", "png", "jpeg"] = "auto"


class PredictRequest(_Strict):
    prompt: str
    image: Optional[ImageSpec] = None
    system: Optional[str] = None
    max_new_tokens: Optional[int] = None


def default_weights(env=None) -> str:
    """The weights repo the server loads: ``HF_MODEL``, else the ``MEDGEMMA2_SOURCE`` checkpoint."""
    from tt_medgemma2 import SOURCES
    from tt_medgemma2.api import MedGemma2

    env = os.environ if env is None else env
    if env.get("HF_MODEL"):
        return env["HF_MODEL"]
    name = env.get(f"{ENV_PREFIX}_SOURCE") or MedGemma2.DEFAULT_SOURCE
    if name not in SOURCES:
        raise ValueError(f"{ENV_PREFIX}_SOURCE={name!r}: expected one of {sorted(SOURCES)}")
    return SOURCES[name].repo


def config_from_env(env=None) -> dict:
    from tt_medgemma2.api import image_pixel_cap

    env = os.environ if env is None else env
    return {
        "model_id": default_weights(env),
        "revision": env.get("TT_MODEL_WEIGHTS_REVISION") or env.get("TT_WEIGHTS_REVISION") or None,
        "weights_dir": env.get(f"{ENV_PREFIX}_WEIGHTS_DIR") or None,
        "backend": env.get(f"{ENV_PREFIX}_BACKEND") or "tt",
        "profile": env.get(f"{ENV_PREFIX}_PROFILE") or None,
        "mesh_shape": parse_mesh_shape(env.get("TT_MESH_SHAPE")),
        "device_id": int(env.get("TT_DEVICE_ID") or 0),
        "max_body_bytes": int(float(env.get(f"{ENV_PREFIX}_MAX_BODY_MB") or 32) * (1 << 20)),
        "max_image_pixels": image_pixel_cap(env),
    }


def default_model_factory(cfg: dict):
    from tt_medgemma2.api import MedGemma2

    return MedGemma2.from_pretrained(cfg["model_id"], revision=cfg["revision"], weights_dir=cfg["weights_dir"],
                                     backend=cfg["backend"], profile=cfg["profile"], device_id=cfg["device_id"])


@dataclass
class ServerState:
    model_factory: Callable[[dict], Any] = default_model_factory
    model: Any = None
    ready: bool = False
    error: Optional[str] = None
    config: dict = field(default_factory=dict)
    boot_ms: Optional[float] = None
    lock: Any = field(default_factory=threading.Lock)  # one chip, batch 1

    def status(self) -> str:
        return "ok" if self.ready else ("error" if self.error else "starting")


def _b64(data: str, where: str) -> bytes:
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail=f"{where}: not valid base64") from None


def _decode(data: bytes, where: str, max_pixels: int):
    """Decode and check an image before the request waits for the device lock, against the cap /info reports."""
    from tt_medgemma2.api import InputError, load_image

    try:
        return load_image(data, max_pixels)
    except InputError as e:
        raise HTTPException(status_code=400, detail=f"{where}: {e}") from None


def _non_finite(obj, path="body") -> Optional[str]:
    if isinstance(obj, float):
        return None if math.isfinite(obj) else path
    if isinstance(obj, dict):
        return next((p for k, v in obj.items() if (p := _non_finite(v, f"{path}.{k}"))), None)
    if isinstance(obj, (list, tuple)):
        return next((p for i, v in enumerate(obj) if (p := _non_finite(v, f"{path}[{i}]"))), None)
    return None


class _BodyLimit:
    """413 for a request body over MEDGEMMA2_MAX_BODY_MB: from Content-Length up front, and by counting the bytes
    as they arrive, so a chunked upload without Content-Length is cut off too."""

    def __init__(self, app, limit: Callable[[], Optional[int]]):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        limit = self.limit() if scope["type"] == "http" else None
        if not limit:
            return await self.app(scope, receive, send)
        length = dict(scope.get("headers") or []).get(b"content-length", b"")
        if length.isdigit() and int(length) > limit:
            return await self._reject(send, limit)
        seen, over, started = 0, False, False

        async def counted():
            nonlocal seen, over
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    over = True
                    return {"type": "http.disconnect"}
            return message

        async def guarded(message):
            nonlocal started
            if over and not started:
                started = True
                return await self._reject(send, limit)
            if not over:
                started = started or message["type"] == "http.response.start"
                await send(message)

        try:
            await self.app(scope, counted, guarded)
        except Exception:
            if not over:
                raise
            if not started:
                await self._reject(send, limit)

    @staticmethod
    async def _reject(send, limit: int):
        body = json.dumps({"detail": f"request body exceeds {ENV_PREFIX}_MAX_BODY_MB ({limit} bytes)"}).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


def chat_messages(body: Any) -> tuple[list[dict], Optional[int]]:
    """OpenAI chat request -> (API messages, max_new_tokens). Anything outside the documented subset is a 400."""
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="body must be a JSON object")
    extra = sorted(set(body) - CHAT_FIELDS)
    if extra:
        raise HTTPException(status_code=400, detail=f"unsupported fields {extra}; accepted: {sorted(CHAT_FIELDS)}")
    temperature = body.get("temperature", 0)
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or temperature != 0:
        raise HTTPException(status_code=400, detail="temperature: only 0 (greedy decoding) is supported")
    max_tokens = body.get("max_tokens")
    if max_tokens is not None and (not isinstance(max_tokens, int) or isinstance(max_tokens, bool)):
        raise HTTPException(status_code=400, detail="max_tokens: expected an integer")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise HTTPException(status_code=400, detail="messages: expected a non-empty list")
    out = []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or set(m) - {"role", "content"}:
            raise HTTPException(status_code=400, detail=f"messages[{i}]: expected {{role, content}}")
        content = m.get("content")
        if isinstance(content, str):
            parts = [{"type": "text", "text": content}]
        elif isinstance(content, list):
            parts = []
            for j, p in enumerate(content):
                kind = p.get("type") if isinstance(p, dict) else None
                if kind == "text" and isinstance(p.get("text"), str):
                    parts.append({"type": "text", "text": p["text"]})
                elif kind == "image_url":
                    url = (p.get("image_url") or {}).get("url", "") if isinstance(p.get("image_url"), dict) else ""
                    match = _DATA_URL.match(url) if isinstance(url, str) else None
                    if not match:
                        raise HTTPException(status_code=400, detail=f"messages[{i}].content[{j}]: image_url must be a "
                                                                    "data:image/...;base64 URL (no remote fetch)")
                    parts.append({"type": "image", "image": _b64(match.group(1), f"messages[{i}].content[{j}]")})
                else:
                    raise HTTPException(status_code=400, detail=f"messages[{i}].content[{j}]: type {kind!r} is not "
                                                                "text or image_url")
        else:
            raise HTTPException(status_code=400, detail=f"messages[{i}].content: expected a string or a list")
        out.append({"role": m.get("role"), "content": parts})
    return out, max_tokens


def create_app(model_factory: Optional[Callable[[dict], Any]] = None) -> FastAPI:
    state = ServerState(model_factory or default_model_factory)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        cfg = config_from_env()
        if cfg["mesh_shape"] != (1, 1):
            raise RuntimeError(f"TT_MESH_SHAPE={cfg['mesh_shape']}: {MODEL_NAME} runs on exactly one Blackhole chip "
                               "(mesh_device P150, shape 1x1)")
        state.config, state.ready, state.error = cfg, False, None
        t0 = time.perf_counter()
        log.info("Loading %s (backend %s, profile %s)", cfg["model_id"], cfg["backend"], cfg["profile"] or "default")
        try:
            state.model = state.model_factory(cfg)
        except Exception as e:  # a failed start exits uvicorn non-zero: no silent CPU fallback
            state.error = f"{type(e).__name__}: {e}"
            log.exception("startup failed")
            raise
        state.boot_ms = (time.perf_counter() - t0) * 1e3
        state.ready = True
        log.info("%s ready in %.1f s (%s)", MODEL_NAME, state.boot_ms / 1e3, getattr(state.model, "device_info", None))
        try:
            yield
        finally:
            state.ready = False
            model, state.model = state.model, None
            if model is not None:
                log.info("Closing the model and the device")
                with state.lock:
                    model.close()

    app = FastAPI(title=MODEL_NAME, lifespan=lifespan,
                  description="MedGemma 2 architecture (Gemma-4 26B-A4B MoE) on one Tenstorrent Blackhole p150: "
                              "POST /predict and a non-streaming subset of POST /v1/chat/completions. Research use only.")
    app.state.medgemma2 = state

    app.add_middleware(_BodyLimit, limit=lambda: (state.config or {}).get("max_body_bytes"))

    def device() -> Optional[dict]:
        return getattr(state.model, "device_info", None) if state.model is not None else None

    def model_info() -> dict:
        return dict(getattr(state.model, "info", {}) or {}) if state.model is not None else {}

    def weights_repo() -> Optional[str]:
        return (model_info().get("weights") or {}).get("repo") or state.config.get("model_id")

    @app.get("/")
    async def root() -> dict:
        return {"model": MODEL_NAME, "routes": ["/health", "/v1/health", "/info", "/v1/models", "/predict",
                                                "/v1/chat/completions"], "docs": "/docs"}

    @app.get("/health")
    async def health() -> dict:
        info = model_info()
        return {"status": state.status(), "model": MODEL_NAME, "backend": info.get("backend"),
                "profile": info.get("profile"), "device": device(), "error": state.error}

    @app.get("/v1/health")
    async def v1_health() -> dict:
        return await health()

    @app.get("/v1/models")
    async def v1_models() -> dict:
        return {"object": "list", "data": [{"id": weights_repo(), "object": "model", "owned_by": "1c99"}]}

    @app.get("/info")
    async def info() -> dict:
        from tt_medgemma2 import PACKAGE_REPO

        mi = model_info()
        return {
            "model": MODEL_NAME, "task": TASK, "status": state.status(), "backend": mi.get("backend"),
            "profile": mi.get("profile"), "precision": mi.get("precision"), "hardware": HARDWARE,
            "weights": mi.get("weights") or {"repo": state.config.get("model_id"),
                                             "revision": state.config.get("revision")},
            "device": device(), "mesh_shape": os.environ.get("TT_MESH_SHAPE", "1x1"),
            "input": {"prompt": "text", "image": "at most one 8-bit PNG or JPEG, at most "
                      f"{state.config.get('max_image_pixels')} pixels, at most 280 image tokens after the processor",
                      "max_new_tokens": mi.get("max_new_tokens"), "max_seq_len": mi.get("max_seq_len"),
                      "batch_size": 1, "max_body_bytes": state.config.get("max_body_bytes")},
            "output": {"text": "greedy decoding", "stop_token_ids": mi.get("stop_token_ids")},
            "warmup_ms": mi.get("warmup_ms"), "boot_ms": state.boot_ms,
            "source": {"repo": PACKAGE_REPO, "license": "Apache-2.0"},
        }

    def run(call: Callable[[], Any], t0: float) -> tuple[dict, dict]:
        from tt_medgemma2.api import InputError

        t1 = time.perf_counter()
        with state.lock:
            if not state.ready:
                raise HTTPException(status_code=503, detail="model is not ready" if not state.error
                                    else f"model failed to start: {state.error}")
            t_locked = time.perf_counter()
            try:
                out = call()
            except InputError as e:
                raise HTTPException(status_code=400, detail=str(e)) from None
            except Exception as e:  # noqa: BLE001 -- device or runtime failure
                log.exception("inference failed")
                raise HTTPException(status_code=500, detail=f"inference failed: {type(e).__name__}: {e}") from None
        t2 = time.perf_counter()
        body = out.to_dict()
        bad = _non_finite(body)
        if bad is not None:
            raise HTTPException(status_code=500, detail=f"inference failed: non-finite value at {bad}")
        timing = dict(body.get("timing_ms") or {})
        timing.update({"decode": round((t1 - t0) * 1e3, 3), "lock_wait": round((t_locked - t1) * 1e3, 3),
                       "model_call": round((t2 - t_locked) * 1e3, 3),
                       "total": round((time.perf_counter() - t0) * 1e3, 3)})
        return body, timing

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict:
        t0 = time.perf_counter()
        image = None
        if req.image is not None:
            image = _decode(_b64(req.image.data, "image.data"), "image.data", state.config["max_image_pixels"])
        body, timing = run(lambda: state.model(req.prompt, image=image, system=req.system,
                                               max_new_tokens=req.max_new_tokens), t0)
        body["timing_ms"] = timing
        return body

    @app.post("/v1/chat/completions")
    def chat(body: Any = Body(...)) -> dict:
        from tt_medgemma2.api import InputError, check_messages

        t0 = time.perf_counter()
        messages, max_tokens = chat_messages(body)
        for i, m in enumerate(messages):
            for j, p in enumerate(m["content"]):
                if p["type"] == "image":
                    p["image"] = _decode(p["image"], f"messages[{i}].content[{j}]", state.config["max_image_pixels"])
        try:
            check_messages(messages, state.config["max_image_pixels"])  # roles, turn order, one image: before the lock
        except InputError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        out, timing = run(lambda: state.model(messages=messages, max_new_tokens=max_tokens), t0)
        return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
                "model": weights_repo(),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": out["text"]},
                             "finish_reason": out["finish_reason"]}],
                "usage": out["usage"], "backend": out["backend"], "profile": out["profile"], "timing_ms": timing}

    return app


app = create_app()
