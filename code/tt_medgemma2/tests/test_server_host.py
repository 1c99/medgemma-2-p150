"""The server app on the host with a stub model (no device, no weights): routes, error codes, the OpenAI subset and
the serving hardening (body limit, image checks before the device lock, probes that answer while the chip is busy)."""

import base64
import importlib.util
import io
import json
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tt_medgemma2.api import InputError, MedGemma2Output, NonFiniteOutput, check_messages
from tt_medgemma2.server import app as server

WEIGHTS = "google/medgemma-2-26B-A4B-it@7b3cfd24a9016d61812993108993b225c840f38e"


class Stub:
    device_info = {"backend": "tt", "dispatch": "worker", "grid": "11x10"}
    info = {"backend": "tt", "profile": "accurate", "precision": {"name": "bfp8"},
            "weights": {"repo": "google/medgemma-2-26B-A4B-it", "revision": WEIGHTS.split("@")[1]},
            "max_new_tokens": 1024, "max_seq_len": 4096, "stop_token_ids": [1, 106]}

    def __init__(self, cfg):
        self.cfg, self.calls, self.closed = cfg, [], False

    def __call__(self, prompt=None, image=None, *, system=None, messages=None, max_new_tokens=None):
        if messages is not None:
            messages = check_messages(messages)
        elif not prompt:
            raise InputError("prompt: empty")
        self.calls.append(dict(prompt=prompt, image=image, system=system, messages=messages, n=max_new_tokens))
        if max_new_tokens == 999:
            raise RuntimeError("device fell over")
        if max_new_tokens == 998:
            return MedGemma2Output("x", [1], "stop", 3, "tt", "accurate", WEIGHTS, {"generate": float("nan")})
        if max_new_tokens == 997:
            raise NonFiniteOutput("logits")
        return MedGemma2Output("Yes", [3771, 106], "stop", 5, "tt", "accurate", WEIGHTS, {"generate": 1.0})

    def close(self):
        self.closed = True


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("TT_MESH_SHAPE", "1x1")
    app = server.create_app(model_factory=Stub)
    with TestClient(app) as c:
        yield c, app.state.medgemma2


def png_bytes(mode="RGB", size=(8, 8), noise=False) -> bytes:
    import numpy as np

    buf = io.BytesIO()
    if noise:
        Image.fromarray(np.random.default_rng(0).integers(0, 255, (*size, 3), dtype=np.uint8)).save(buf, format="PNG")
    else:
        Image.new(mode, size).save(buf, format="PNG")
    return buf.getvalue()


def png_b64(**kw) -> str:
    return base64.b64encode(png_bytes(**kw)).decode()


def smoke_module():
    spec = importlib.util.spec_from_file_location("smoke_test", Path(server.__file__).with_name("smoke_test.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_routes_and_info(client):
    c, _ = client
    assert c.get("/").json()["routes"] == ["/health", "/v1/health", "/info", "/v1/models", "/predict",
                                           "/v1/chat/completions"]
    for path in ("/health", "/v1/health"):
        h = c.get(path).json()
        assert h["status"] == "ok" and h["backend"] == "tt" and h["profile"] == "accurate"
    info = c.get("/info").json()
    assert {"model", "task", "status", "backend", "profile", "precision", "hardware", "weights", "device",
            "mesh_shape", "input", "output", "boot_ms", "source"} <= set(info)
    assert info["device"]["dispatch"] == "worker" and info["device"]["grid"] == "11x10"
    assert info["source"]["repo"].endswith("/medgemma-2-p150") and info["boot_ms"] is not None
    assert c.get("/v1/models").json() == {"object": "list", "data": [
        {"id": "google/medgemma-2-26B-A4B-it", "object": "model", "owned_by": "1c99"}]}


def test_default_weights_follow_hf_model_then_the_source():
    assert server.config_from_env({})["model_id"] == "google/medgemma-2-26B-A4B-it"
    assert server.config_from_env({"MEDGEMMA2_SOURCE": "gemma4"})["model_id"] == "google/gemma-4-26B-A4B-it"
    assert server.config_from_env({"HF_MODEL": "a/b", "MEDGEMMA2_SOURCE": "medgemma2"})["model_id"] == "a/b"
    with pytest.raises(ValueError, match="MEDGEMMA2_SOURCE"):
        server.config_from_env({"MEDGEMMA2_SOURCE": "gemma3"})


def test_predict_returns_model_output_and_timing(client):
    c, state = client
    r = c.post("/predict", json={"prompt": "q", "system": "s", "image": {"data": png_b64()}, "max_new_tokens": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == "Yes" and body["weights"] == WEIGHTS
    assert body["usage"] == {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    assert {"decode", "lock_wait", "model_call", "total", "generate"} <= set(body["timing_ms"])
    call = state.model.calls[-1]
    assert call["system"] == "s" and call["n"] == 3 and call["image"].size == (8, 8)


@pytest.mark.parametrize("req,code,detail", [
    ({"prompt": "q", "image": {"data": "not base64!"}}, 400, "base64"),
    ({"prompt": ""}, 400, "prompt"),
    ({"prompt": "q", "temperature": 0.5}, 422, None),
    ({}, 422, None),
    ({"prompt": "q", "max_new_tokens": 999}, 500, "device fell over"),
    ({"prompt": "q", "max_new_tokens": 998}, 500, "body.timing_ms.generate"),
    ({"prompt": "q", "max_new_tokens": 997}, 500, "logits"),
])
def test_predict_errors(client, req, code, detail):
    c, _ = client
    r = c.post("/predict", json=req)
    assert r.status_code == code, r.text
    if detail:
        assert detail in r.json()["detail"]


def test_chat_completions_subset(client):
    c, state = client
    r = c.post("/v1/chat/completions", json={
        "model": "google/gemma-4-26B-A4B-it", "temperature": 0, "max_tokens": 4,
        "messages": [{"role": "system", "content": "s"},
                     {"role": "user", "content": [{"type": "text", "text": "q"},
                                                  {"type": "image_url",
                                                   "image_url": {"url": "data:image/png;base64," + png_b64()}}]}]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["object"] == "chat.completion" and body["choices"][0]["message"] == {"role": "assistant",
                                                                                      "content": "Yes"}
    assert body["choices"][0]["finish_reason"] == "stop" and body["usage"]["completion_tokens"] == 2
    msgs = state.model.calls[-1]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user"] and msgs[1]["content"][1]["type"] == "image"
    assert state.model.calls[-1]["n"] == 4


@pytest.mark.parametrize("req", [
    {"messages": [{"role": "user", "content": "q"}], "temperature": 0.7},
    {"messages": [{"role": "user", "content": "q"}], "stream": True},
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}]}]},
    {"messages": [{"role": "tool", "content": "q"}]},
    {"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64()}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64()}}]}]},
    {"messages": []},
    [1, 2],
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": 123}}]}]},
    {"messages": [{"role": "user", "content": "q"}], "max_tokens": "8"},
])
def test_chat_rejects_outside_the_subset(client, req):
    c, _ = client
    assert c.post("/v1/chat/completions", json=req).status_code == 400


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
    [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}],
    [{"role": "user", "content": "a"}, {"role": "system", "content": "s"}, {"role": "user", "content": "b"}],
    [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
])
def test_chat_turn_order_the_template_cannot_render_is_400_before_the_lock(client, messages):
    c, state = client
    got = []
    state.lock.acquire()  # another request holds the chip
    try:
        t = threading.Thread(target=lambda: got.append(c.post("/v1/chat/completions", json={"messages": messages})))
        t.start()
        t.join(10)
        assert not t.is_alive(), "a chat out of order waited for the device lock"
    finally:
        state.lock.release()
        t.join()
    assert got[0].status_code == 400 and "messages" in got[0].json()["detail"]
    assert not state.model.calls


def test_503_while_starting_and_close_on_shutdown():
    app = server.create_app(model_factory=Stub)
    state = app.state.medgemma2
    c = TestClient(app)  # no lifespan: the model never loads
    assert c.get("/health").json()["status"] == "starting"
    assert c.post("/predict", json={"prompt": "q"}).status_code == 503
    with TestClient(app):
        model = state.model
    assert model.closed and state.model is None


def test_failed_start_raises_and_multichip_is_refused(monkeypatch):
    def boom(cfg):
        raise RuntimeError("no device")

    with pytest.raises(RuntimeError, match="no device"), TestClient(server.create_app(model_factory=boom)):
        pass
    monkeypatch.setenv("TT_MESH_SHAPE", "2x2")
    with pytest.raises(RuntimeError, match="exactly one Blackhole chip"), \
            TestClient(server.create_app(model_factory=Stub)):
        pass


def test_parse_mesh_shape():
    p = server.parse_mesh_shape
    assert p("1x1") == p("(1, 1)") == p("1,1") == p(None) == (1, 1)
    with pytest.raises(RuntimeError):
        p("one")


def test_import_reads_no_env_and_loads_no_torch_or_ttnn():
    import subprocess
    import sys

    code = ("import os, sys; os.environ['TT_MESH_SHAPE'] = 'bogus'; os.environ['MEDGEMMA2_MAX_IMAGE_PIXELS'] = 'x'; "
            "import tt_medgemma2.server.app as a; assert a.app; "
            "assert not {'torch', 'ttnn', 'transformers'} & set(sys.modules), 'heavy import at module load'")
    subprocess.run([sys.executable, "-c", code], check=True, env={**__import__("os").environ})


def png_rgb16() -> bytes:
    """A 16-bit RGB PNG, which Pillow opens as 8-bit mode RGB (keeping the high byte), so only the IHDR bit depth
    shows that it is deeper than 8 bits."""
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\x00" + b"\x12\x34" * 3 * 4 for _ in range(4))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 16, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def bad_images():
    """(name, base64 body, the env that sets the cap, a word the 400 must name)."""
    trunc = png_bytes(size=(64, 64), noise=True)
    return [
        ("sixteen_bit_rgb", base64.b64encode(png_rgb16()).decode(), {}, "16-bit"),
        ("not_png_or_jpeg", base64.b64encode(b"GIF89a not an image").decode(), {}, "PNG or JPEG"),
        ("over_pixel_cap", png_b64(), {"MEDGEMMA2_MAX_IMAGE_PIXELS": "63"}, "over 63 pixels"),
        ("truncated", base64.b64encode(trunc[: len(trunc) // 2]).decode(), {}, "decode"),
        ("sixteen_bit_gray", png_b64(mode="I;16"), {}, "16-bit"),
    ]


@pytest.mark.parametrize("name,data,env,word", bad_images(), ids=[b[0] for b in bad_images()])
@pytest.mark.parametrize("route", ["/predict", "/v1/chat/completions"])
def test_bad_image_is_400_before_waiting_for_the_device_lock(monkeypatch, name, data, env, word, route):
    monkeypatch.setenv("TT_MESH_SHAPE", "1x1")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    body = {"prompt": "q", "image": {"data": data}} if route == "/predict" else {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "q"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}]}]}
    app = server.create_app(model_factory=Stub)
    with TestClient(app) as c:
        state, got = app.state.medgemma2, []
        state.lock.acquire()  # another request holds the chip
        try:
            t = threading.Thread(target=lambda: got.append(c.post(route, json=body)))
            t.start()
            t.join(10)
            assert not t.is_alive(), f"{name}: a bad image waited for the device lock"
        finally:
            state.lock.release()
            t.join()
        assert got[0].status_code == 400, got[0].text
        assert word in got[0].json()["detail"]
        assert not state.model.calls


def test_decompression_bomb_is_400_not_500(monkeypatch):
    monkeypatch.setenv("TT_MESH_SHAPE", "1x1")
    monkeypatch.setenv("MEDGEMMA2_MAX_IMAGE_PIXELS", str(10 ** 10))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)  # PIL raises DecompressionBombError above 2x this
    with TestClient(server.create_app(model_factory=Stub)) as c:
        r = c.post("/predict", json={"prompt": "q", "image": {"data": png_b64()}})
    assert r.status_code == 400 and "decompression bomb" in r.json()["detail"]


@pytest.mark.parametrize("chunked", [False, True])
def test_body_over_the_limit_is_413_also_when_chunked(monkeypatch, chunked):
    monkeypatch.setenv("TT_MESH_SHAPE", "1x1")
    monkeypatch.setenv("MEDGEMMA2_MAX_BODY_MB", "0.001")  # 1048 bytes
    body = b'{"prompt": "' + b"x" * 5000 + b'"}'
    app = server.create_app(model_factory=Stub)
    with TestClient(app) as c:
        content = (body[i:i + 1000] for i in range(0, len(body), 1000)) if chunked else body
        r = c.post("/predict", content=content, headers={"content-type": "application/json"})
        assert r.status_code == 413, r.text
        assert not app.state.medgemma2.model.calls


def test_probes_answer_while_every_worker_thread_waits_for_the_device(client):
    import anyio

    c, state = client
    c.portal.call(lambda: setattr(anyio.to_thread.current_default_thread_limiter(), "total_tokens", 1))
    state.lock.acquire()  # a long generation holds the chip
    waiter = threading.Thread(target=lambda: c.post("/predict", json={"prompt": "q"}))
    paths = ("/health", "/v1/health", "/info", "/", "/v1/models")
    try:
        waiter.start()  # takes the only worker thread, then blocks on the lock
        got = {}
        probes = [threading.Thread(target=lambda p=p: got.__setitem__(p, c.get(p).status_code)) for p in paths]
        for t in probes:
            t.start()
        for t in probes:
            t.join(1.0)
        assert got == {p: 200 for p in paths}
    finally:
        state.lock.release()
        waiter.join()
        c.portal.call(lambda: setattr(anyio.to_thread.current_default_thread_limiter(), "total_tokens", 40))


def test_bad_pixel_cap_fails_server_config():
    assert server.config_from_env({})["max_image_pixels"] == 40_000_000
    with pytest.raises(ValueError, match="MEDGEMMA2_MAX_IMAGE_PIXELS"):
        server.config_from_env({"MEDGEMMA2_MAX_IMAGE_PIXELS": "40M"})


def test_image_cap_is_the_one_info_reports(monkeypatch):
    """/info reports the cap read at startup; requests use that cap, not a later change to the environment."""
    monkeypatch.setenv("TT_MESH_SHAPE", "1x1")
    monkeypatch.setenv("MEDGEMMA2_MAX_IMAGE_PIXELS", "63")
    with TestClient(server.create_app(model_factory=Stub)) as c:
        assert "at most 63 pixels" in c.get("/info").json()["input"]["image"]
        monkeypatch.setenv("MEDGEMMA2_MAX_IMAGE_PIXELS", "1000")
        r = c.post("/predict", json={"prompt": "q", "image": {"data": png_b64()}})
        assert r.status_code == 400 and "over 63 pixels" in r.json()["detail"]


def test_smoke_test_reports_whether_every_generated_token_matches_the_reference():
    smoke = smoke_module()
    ref = {"token_ids": [6075, 165521, 107, 106]}
    assert smoke.compare_reference({"token_ids": [6075, 165521, 107, 106]}, ref, "tt")[0]["all_tokens_match"] is True
    assert smoke.compare_reference({"token_ids": [6075, 1, 107, 106]}, ref, "tt")[0]["all_tokens_match"] is False
    metrics, fails = smoke.compare_reference({"token_ids": [1, 165521]}, ref, "tt")
    assert metrics["first_token_match"] == 0.0 and fails
    assert smoke.compare_reference({"token_ids": [6075, 9]}, ref, "cpu_fp32")[1], "cpu_fp32 must match exactly"


def test_smoke_test_samples_exist_and_request_and_reference_paths_resolve(tmp_path):
    smoke = smoke_module()
    for stem in smoke.SAMPLE_STEMS.values():
        assert (smoke.SAMPLES / f"{stem}.request.json").is_file(), stem
    req = tmp_path / "x.request.json"
    a = smoke.parse_args(["--request", str(req), "--reference", str(tmp_path / "x.reference.json")])
    assert smoke.request_and_reference(a, "any@rev") == (req, tmp_path / "x.reference.json")
    with pytest.raises(SystemExit):
        smoke.parse_args(["--request", str(req)])


def test_smoke_test_picks_the_reference_of_the_served_weights(tmp_path, monkeypatch):
    smoke = smoke_module()
    monkeypatch.setattr(smoke, "SAMPLES", tmp_path)
    for source, weights in (("gemma4", "g/gemma@1"), ("medgemma2", "g/medgemma@2")):
        (tmp_path / f"cxr_describe.{source}.reference.json").write_text(json.dumps({"weights": weights}))
    a = smoke.parse_args(["--sample", "cxr"])
    assert smoke.request_and_reference(a, "g/medgemma@2")[1] == tmp_path / "cxr_describe.medgemma2.reference.json"
    assert smoke.request_and_reference(a, "g/gemma@1")[1] == tmp_path / "cxr_describe.gemma4.reference.json"
    assert smoke.request_and_reference(a, "other@3")[1] is None


def test_every_sample_has_an_fp32_reference_for_each_weights_source():
    smoke = smoke_module()
    from tt_medgemma2 import SOURCES

    for stem in smoke.SAMPLE_STEMS.values():
        for name, src in SOURCES.items():
            ref = json.loads((smoke.SAMPLES / f"{stem}.{name}.reference.json").read_text())
            assert ref["weights"] == f"{src.repo}@{src.revision}", (stem, name)


def test_client_builds_the_same_request_for_predict_and_chat():
    from tt_medgemma2.server import client as cl

    samples = Path(server.__file__).resolve().parents[1] / "samples"
    body = cl.sample_request(samples / "vqa_rad_test_0000.request.json")
    assert set(body) == {"prompt", "system", "image", "max_new_tokens"}
    assert base64.b64decode(body["image"]["data"]) == (samples / "vqa_rad_test_0000.png").read_bytes()
    chat = cl.chat_request(body)
    assert chat["temperature"] == 0 and chat["max_tokens"] == body["max_new_tokens"]
    assert [m["role"] for m in chat["messages"]] == ["system", "user"]
    msgs, n = server.chat_messages(chat)
    from tt_medgemma2.api import build_messages

    predict = build_messages(body["prompt"], base64.b64decode(body["image"]["data"]), body["system"])
    assert n == body["max_new_tokens"]
    assert [p["type"] for p in msgs[1]["content"]] == [p["type"] for p in predict[1]["content"]] == ["image", "text"]


def test_a_request_queued_behind_shutdown_gets_503():
    import threading
    import time

    app = server.create_app(model_factory=Stub)
    state = app.state.medgemma2
    with TestClient(app) as c:
        got = []
        state.lock.acquire()
        t = threading.Thread(target=lambda: got.append(c.post("/predict", json={"prompt": "q"})))
        t.start()
        time.sleep(0.3)
        state.ready, model, state.model = False, state.model, None
        state.lock.release()
        t.join(10)
        state.ready, state.model = True, model
    assert got[0].status_code == 503, got[0].text
