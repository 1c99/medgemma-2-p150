"""The Python API on the host: ``MedGemma2.from_pretrained(backend="cpu_fp32")`` on the tiny random Gemma-4
checkpoint of conftest.py with a stub processor (no device, no ttnn, no real weights). Covers the plumbing the server
relies on: prompt and image to processor messages, greedy generation, stop ids, ``to_dict()`` equal to the
``/predict`` body, input errors, the non-finite check and the device close on a failed start."""

import base64
import io
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from tt_medgemma2 import WEIGHTS_REPO as BASE_REPO, WEIGHTS_REVISION as BASE_REVISION
from tt_medgemma2.api import InputError, MedGemma2, MedGemma2Output, NonFiniteOutput
from tt_medgemma2.server import app as server

STOP_IDS = [1, 106]  # eos_token_id of the tiny checkpoint's generation_config.json
TEXT_IDS = range(20, 280)


class StubProcessor:
    """apply_chat_template / decode with the processor's call shapes: text becomes ids 20..279, an image becomes the
    conftest layout (boi, 4 image tokens, eoi, 36 patches of 768 values)."""

    def __init__(self, image_inputs):
        self.image_inputs = image_inputs
        self.seen = []

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, return_dict, return_tensors):
        assert add_generation_prompt and tokenize and return_dict and return_tensors == "pt"
        self.seen.append(messages)
        ids, image = [2], None
        for m in messages:
            for p in m["content"]:
                if p["type"] == "text":
                    ids += [TEXT_IDS[ord(ch) % len(TEXT_IDS)] for ch in p["text"]]
                else:
                    assert isinstance(p["image"], Image.Image) and p["image"].mode == "RGB"
                    image = self.image_inputs
                    ids += image["input_ids"][0, 3:9].tolist()  # boi, 4 image tokens, eoi
        input_ids = torch.tensor([ids])
        out = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
        if image is not None:
            out.update(pixel_values=image["pixel_values"], image_position_ids=image["image_position_ids"],
                       mm_token_type_ids=(input_ids == 300).long())
        return out

    def decode(self, ids, skip_special_tokens):
        return " ".join(f"t{i}" for i in ids if not (skip_special_tokens and i in STOP_IDS))


@pytest.fixture
def processor(monkeypatch, tiny_inputs):
    from transformers import AutoProcessor

    proc = StubProcessor(tiny_inputs)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda path: proc)
    return proc


@pytest.fixture
def model(processor, tiny_checkpoint):
    m = MedGemma2.from_pretrained(backend="cpu_fp32", weights_dir=tiny_checkpoint, warmup=False)
    yield m
    m.close()


def png(size=(16, 12)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (90, 120, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_text_call_is_greedy_and_reports_its_tokens(model, processor):
    out = model("Which organ produces insulin?", system="You are a helpful medical assistant.", max_new_tokens=6)
    assert isinstance(out, MedGemma2Output) and out.backend == "cpu_fp32" and out.profile == "accurate"
    assert 1 <= len(out.token_ids) <= 6
    assert out.finish_reason == ("stop" if out.token_ids[-1] in STOP_IDS else "length")
    assert out.weights == f"{BASE_REPO}@{BASE_REVISION}"
    assert [m["role"] for m in processor.seen[-1]] == ["system", "user"]
    again = model("Which organ produces insulin?", system="You are a helpful medical assistant.", max_new_tokens=6)
    assert again.token_ids == out.token_ids, "greedy decoding is deterministic"
    d = out.to_dict()
    assert d["usage"] == {"prompt_tokens": out.prompt_tokens, "completion_tokens": len(out.token_ids),
                          "total_tokens": out.prompt_tokens + len(out.token_ids)}
    assert {"preprocess", "generate", "postprocess", "model_total"} <= set(d["timing_ms"])


def test_image_reaches_the_processor_as_one_rgb_image(model, processor):
    model("Describe this X-ray", image=png(), max_new_tokens=2)
    parts = processor.seen[-1][-1]["content"]
    assert [p["type"] for p in parts] == ["image", "text"] and parts[0]["image"].size == (16, 12)


@pytest.mark.parametrize("with_image", [False, True])
def test_predict_body_is_to_dict_of_the_same_call(model, with_image):
    kwargs = dict(system="s", max_new_tokens=3)
    want = model("is there evidence of an aortic aneurysm?", image=png() if with_image else None, **kwargs).to_dict()
    req = {"prompt": "is there evidence of an aortic aneurysm?", **kwargs}
    if with_image:
        req["image"] = {"data": base64.b64encode(png()).decode()}
    app = server.create_app(model_factory=lambda cfg: model)
    with TestClient(app) as c:
        got = c.post("/predict", json=req).json()
        app.state.medgemma2.model = None  # the fixture owns the model
    assert set(want["timing_ms"]) <= set(got["timing_ms"])
    assert {k: v for k, v in got.items() if k != "timing_ms"} == {k: v for k, v in want.items() if k != "timing_ms"}


def test_api_refuses_bad_inputs(model):
    two = [{"role": "user", "content": [{"type": "image", "image": png()}, {"type": "image", "image": png()},
                                        {"type": "text", "text": "q"}]}]
    for kwargs in (dict(messages=two), dict(prompt="q", max_new_tokens=0), dict(prompt="q", max_new_tokens=1025),
                   dict(prompt="q", image=b"not an image"), dict(prompt=""), dict(prompt="q" * 9000),
                   dict(prompt="q", image=Image.new("I;16", (8, 8))), dict(prompt="q", image=Image.new("F", (8, 8)))):
        with pytest.raises(InputError):
            model(**kwargs)


def test_non_finite_logits_raise_naming_the_output(processor):
    def runner(batch, n, stops, check):
        check("logits", torch.tensor([[0.0, float("nan")]]))
        raise AssertionError("check_finite let NaN through")

    m = MedGemma2(processor=processor, backend="cpu_fp32", profile="accurate", runner=runner, close=None,
                  weights={"repo": BASE_REPO, "revision": BASE_REVISION}, device={}, stop_ids=STOP_IDS,
                  max_seq_len=64)
    with pytest.raises(NonFiniteOutput) as e:
        m("q", max_new_tokens=2)
    assert e.value.output == "logits"


def test_from_pretrained_validates_before_loading():
    for kwargs in (dict(profile="medium"), dict(backend="cuda"), dict(device_id=1)):
        with pytest.raises(ValueError):
            MedGemma2.from_pretrained(**kwargs)


def test_weights_dir_from_env(processor, tiny_checkpoint, monkeypatch):
    monkeypatch.setenv("MEDGEMMA2_WEIGHTS_DIR", str(tiny_checkpoint))
    path, meta = MedGemma2.resolve_weights()
    assert path == tiny_checkpoint and meta == {"repo": BASE_REPO, "revision": BASE_REVISION,
                                                "local_dir": str(tiny_checkpoint)}
    monkeypatch.setenv("MEDGEMMA2_WEIGHTS_DIR", str(tiny_checkpoint.parent))
    with pytest.raises(FileNotFoundError):
        MedGemma2.resolve_weights()


def test_offline_weights_resolve_from_the_local_hf_cache(tmp_path, monkeypatch):
    """HF_HUB_OFFLINE=1 with the pinned snapshot in the HF cache must not reach the Hub."""
    import huggingface_hub
    from huggingface_hub import constants
    from huggingface_hub.errors import OfflineModeIsEnabled

    snap = tmp_path / ("models--" + BASE_REPO.replace("/", "--")) / "snapshots" / BASE_REVISION
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (tmp_path / ("models--" + BASE_REPO.replace("/", "--")) / "refs").mkdir()
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.delenv("MEDGEMMA2_WEIGHTS_DIR", raising=False)
    real = huggingface_hub.snapshot_download

    def strict(*a, **k):
        if not k.get("local_files_only"):
            raise OfflineModeIsEnabled("listed the Hub in offline mode")
        return real(*a, cache_dir=str(tmp_path), **k)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", strict)
    path, meta = MedGemma2.resolve_weights()
    assert path == snap and meta == {"repo": BASE_REPO, "revision": BASE_REVISION}


class FakeSession:
    """tt_medgemma2.tt.session.TTSession without a device: records close, generation fails like a broken chip."""

    instances = []

    def __init__(self, precision, model_dir, source):
        self.precision, self.closed, self.source = precision, False, source
        self.dispatch, self.grid, self.engine = "worker", (13, 9), SimpleNamespace(trace_decode=True)
        FakeSession.instances.append(self)

    def generate(self, batch, n, stops, check=None):
        raise RuntimeError("NOC0 is hung")

    def close(self):
        self.closed = True


def test_failed_warmup_closes_the_device_and_a_retry_opens_it(processor, tiny_checkpoint, monkeypatch):
    from tt_medgemma2.tt import session

    FakeSession.instances.clear()
    monkeypatch.setattr(session, "TTSession", FakeSession)
    with pytest.raises(RuntimeError, match="NOC0"):
        MedGemma2.from_pretrained(backend="tt", profile="fast", weights_dir=tiny_checkpoint, warmup=True)
    assert FakeSession.instances[-1].closed and FakeSession.instances[-1].precision == "bfp4-experts"
    assert FakeSession.instances[-1].source == "google/medgemma-2-26B-A4B-it"
    m = MedGemma2.from_pretrained(backend="tt", profile="accurate", weights_dir=tiny_checkpoint, warmup=False)
    assert m.device_info["grid"] == "13x9" and m.device_info["dispatch"] == "worker", "device_info is what opened"
    assert m.info["precision"]["name"] == "bfp8"
    m.close()
    assert FakeSession.instances[-1].closed



def test_gemma4_source_resolves_its_pinned_revision(processor, tiny_checkpoint, monkeypatch):
    from tt_medgemma2 import BASE_REPO as G4_REPO, BASE_REVISION as G4_REVISION

    monkeypatch.setenv("MEDGEMMA2_SOURCE", "gemma4")
    monkeypatch.setenv("MEDGEMMA2_WEIGHTS_DIR", str(tiny_checkpoint))
    _, meta = MedGemma2.resolve_weights()
    assert meta["repo"] == G4_REPO and meta["revision"] == G4_REVISION


@pytest.mark.parametrize("source, token", [("medgemma2", True), ("gemma4", None)])
def test_gated_source_downloads_with_the_stored_token(source, token, monkeypatch):
    """The gated MedGemma 2 snapshot needs the caller's HF login even where HF_HUB_DISABLE_IMPLICIT_TOKEN is set; the
    public Gemma-4 snapshot keeps the hub's default."""
    import huggingface_hub
    from huggingface_hub import constants

    calls = []
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", True)
    monkeypatch.setenv("MEDGEMMA2_SOURCE", source)
    monkeypatch.delenv("MEDGEMMA2_WEIGHTS_DIR", raising=False)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: calls.append(k) or "/snap")
    MedGemma2.resolve_weights()
    assert calls[0].get("token") is token


def test_served_package_does_not_disable_the_hf_token():
    import yaml
    from pathlib import Path

    card = yaml.safe_load((Path(__file__).parents[3] / "tt-model.yaml").read_text())
    assert "HF_HUB_DISABLE_IMPLICIT_TOKEN" not in card["serve"]["env"], "the default weights are gated"


def test_served_package_keeps_the_tt_cache_on_the_host_mount(monkeypatch):
    """v0.2.1: the container's tt weight cache goes to /tensor-cache, the host folder tt-model mounts (and keeps after
    `tt-model stop`), for every serve profile; v0.2.0 left it in the container's writable layer."""
    import yaml
    from pathlib import Path

    from tt_medgemma2.tt import session

    card = yaml.safe_load((Path(__file__).parents[3] / "tt-model.yaml").read_text())
    assert card["serve"]["env"]["MEDGEMMA2_CACHE"] == "/tensor-cache"
    for p in card["serve_profiles"]:
        assert "MEDGEMMA2_CACHE" not in (p.get("env") or {}), p["name"]
    monkeypatch.setenv("MEDGEMMA2_CACHE", card["serve"]["env"]["MEDGEMMA2_CACHE"])
    assert session.default_cache_root() == Path("/tensor-cache")
