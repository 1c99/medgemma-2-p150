"""MedGemma 2 adapter of cleanroom_v2.py: the end-to-end samples of test_e2e_device.py, with its four metrics, for both
weight sources.

Splits `gate` (text_question, vqa_rad_test_0000) and `heldout` (text_long, cxr_describe) run google/medgemma-2-26B-A4B-it
at its pinned revision; `gate-gemma4` and `heldout-gemma4` run the same samples on the Gemma-4 26B-A4B stand-in, whose
rows the gates file also holds. Every request is the sample's `<sample>.request.json` (prompt, system, image, token
budget).

ref_fp32 is the official transformers Gemma4ForConditionalGeneration in float32, layer-streamed from the safetensors
shards (tt_medgemma2/reference/streaming.py: the upstream forward, each decoder layer's weights loaded just before it
runs, because a resident fp32 model needs 103 GB): greedy for the request's token budget, keeping the logits of every
step. ref_bf16 is the same streamed model after `model.to(torch.bfloat16)`, with the pixel values cast to bfloat16:
greedy for the same budget, and one teacher-forced forward over the prompt and the ref_fp32 answer for the logits of
each step. The device is the production path of test_e2e_device.py: the API call for the greedy tokens, and the session
engine's prefill and decode, fed the ref_fp32 answer, for the step logits.

The metrics are those of test_e2e_device.py `measure`, of each output against ref_fp32: first_pcc (the logits of the
first step), step_pcc (the lowest PCC over the steps), near_tie (the share of steps whose argmax is within 0.5 of the
ref_fp32 maximum) and prefix (the share of the ref_fp32 answer that the greedy tokens match from the start).

One kernel choice of ref_bf16: on this CPU's canonical AVX2 kernels, ATen multiplies by a row-major bfloat16 right
operand about 30 times slower than by a column-major one (15.2 s against 0.51 s for one layer's expert gate-up
grouped_mm over a 1119-token prompt; the vision tower's attention likewise). `bf16_col_major_rhs` hands torch.matmul,
the `@` operator and grouped_mm that operand column-major: the same bfloat16 values in, a bfloat16 product out, with
float32 accumulation in another order, so about 2 in 10,000 outputs move by one bfloat16 step. ref_fp32 runs
unchanged.
"""

from __future__ import annotations

import gc
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from tt_medgemma2._vendor.tt_med_common import gates_v2, refmanifest  # noqa: F401  (used by cleanroom_v2.py)

PORT = "medgemma-2-p150"
PROFILES = ("accurate", "fast")
SAMPLES = {"gate": ("text_question", "vqa_rad_test_0000"), "heldout": ("text_long", "cxr_describe")}
SOURCE_OF = {"gate": "medgemma2", "heldout": "medgemma2", "gate-gemma4": "gemma4", "heldout-gemma4": "gemma4"}
SPLITS = tuple(SOURCE_OF)
KINDS = ("first_pcc", "step_pcc", "near_tie", "prefix")
METRICS = {s: tuple(f"{x}_{k}" for x in SAMPLES[s.split("-")[0]] for k in KINDS) for s in SPLITS}
ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = ROOT / "code" / "tt_medgemma2" / "samples"
CACHE = ROOT / "eval" / "cache" / "v2"
BF16_KERNEL_NOTE = ("ref_bf16: torch.matmul, the @ operator and grouped_mm are given a row-major bfloat16 right operand "
                    "column-major (bf16_col_major_rhs), the fast AVX2 kernel; values and dtypes are unchanged")


@contextmanager
def bf16_col_major_rhs():
    """Within the block, torch.matmul, Tensor.__matmul__ and grouped_mm multiply by a row-major bfloat16 right operand
    through a column-major copy."""
    import torch.nn.functional as F

    def rhs(a, b):
        if (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == torch.bfloat16
                and b.dtype == torch.bfloat16 and a.dim() >= 2 and b.dim() >= 2 and b.stride(-1) == 1 and b.size(-1) > 1):
            return b.transpose(-1, -2).contiguous().transpose(-1, -2)
        return b

    orig = (torch.matmul, torch.Tensor.__matmul__, F.grouped_mm)
    torch.matmul = lambda a, b, *args, **kw: orig[0](a, rhs(a, b), *args, **kw)
    torch.Tensor.__matmul__ = lambda a, b: orig[1](a, rhs(a, b))
    F.grouped_mm = lambda a, b, *args, **kw: orig[2](a, rhs(a, b), *args, **kw)
    try:
        yield
    finally:
        torch.matmul, torch.Tensor.__matmul__, F.grouped_mm = orig


@dataclass(frozen=True)
class Split:
    name: str
    source: str
    names: tuple[str, ...]

    def describe(self) -> dict:
        from tt_medgemma2 import SOURCES

        src = SOURCES[self.source]
        return {"weights": f"{src.repo}@{src.revision}", "streamed": "one decoder layer resident at a time",
                "bf16_kernels": BF16_KERNEL_NOTE,
                "samples": [{"name": n, "request": _request(n),
                             "input_ids_sha256": refmanifest.tensor_sha256(_inputs(self.source, n)["input_ids"])}
                            for n in self.names]}


def _request(sample: str) -> dict:
    return json.loads((SAMPLE_DIR / f"{sample}.request.json").read_text())


@lru_cache(maxsize=None)
def weights(source: str) -> Path:
    from huggingface_hub import snapshot_download

    from tt_medgemma2 import SOURCES
    from tt_medgemma2.api import ALLOW_PATTERNS

    src = SOURCES[source]
    return Path(snapshot_download(src.repo, revision=src.revision, allow_patterns=list(ALLOW_PATTERNS),
                                  local_files_only=True))


@lru_cache(maxsize=None)
def _processor(source: str):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(weights(source))


@lru_cache(maxsize=None)
def _inputs(source: str, sample: str) -> dict[str, torch.Tensor]:
    """The request as the package encodes it (tt_medgemma2.api.build_messages, host.preprocess.encode)."""
    from tt_medgemma2.api import build_messages
    from tt_medgemma2.host.preprocess import encode

    req = _request(sample)
    image = SAMPLE_DIR / req["image_file"] if req.get("image_file") else None
    return encode(_processor(source), build_messages(req["prompt"], image, req.get("system")))


def load_split(split: str) -> Split:
    return Split(split, SOURCE_OF[split], SAMPLES[split.split("-")[0]])


def _fp32(split: str) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    path = CACHE / f"{split}.fp32.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: ref_fp32 of {split} first (refs runs fp32 before bf16)")
    return load_file(str(path))


def reference(dtype: torch.dtype):
    from tt_medgemma2.reference.goldens import extend_inputs
    from tt_medgemma2.reference.streaming import build

    loaded: dict[str, object] = {}

    def model_for(source: str):
        if source not in loaded:
            loaded.clear()
            gc.collect()
            stream = build(weights(source), dtype)
            if dtype == torch.bfloat16:
                stream.model.to(torch.bfloat16)
            loaded[source] = stream.model
        return loaded[source]

    def run(s: Split) -> dict[str, torch.Tensor]:
        if dtype != torch.bfloat16:
            return run_split(s)
        with bf16_col_major_rhs():
            return run_split(s)

    @torch.inference_mode()
    def run_split(s: Split) -> dict[str, torch.Tensor]:
        model, out = model_for(s.source), {}
        fp32 = None if dtype == torch.float32 else _fp32(s.name)
        for k, name in enumerate(s.names):
            inputs = {key: (v.to(dtype) if v.is_floating_point() else v) for key, v in _inputs(s.source, name).items()}
            n = inputs["input_ids"].shape[1]
            g = model.generate(**inputs, max_new_tokens=_request(name)["max_new_tokens"], do_sample=False,
                               output_logits=True, return_dict_in_generate=True)
            out[f"{k}.tokens"] = g.sequences[0, n:].float()
            if fp32 is None:
                out[f"{k}.step_logits"] = torch.stack([x[0].float() for x in g.logits])
            else:
                want = fp32[f"{k}.tokens"].long()
                seq = torch.cat([inputs["input_ids"][0], want[:-1]])[None]
                logits = model(**extend_inputs(inputs, seq)).logits[0, n - 1:].float()
                out[f"{k}.step_logits"] = logits[: len(want)]
        return out
    return run


def _device_split(model, s: Split) -> dict[str, torch.Tensor]:
    """test_e2e_device.py `measure`, keeping the outputs: the API's greedy tokens, then the engine's prefill and
    decode fed the ref_fp32 answer."""
    from tt_medgemma2.tt.engine import Request

    engine, fp32, out = model._runner.__self__.engine, _fp32(s.name), {}
    for k, name in enumerate(s.names):
        req = _request(name)
        image = SAMPLE_DIR / req["image_file"] if req.get("image_file") else None
        api = model(req["prompt"], image=image, system=req.get("system"), max_new_tokens=req["max_new_tokens"])
        r = Request.from_batch(_inputs(s.source, name))
        want = fp32[f"{k}.tokens"].long().tolist()
        features = engine.image_features(r) if r.has_image else None
        n = r.input_ids.shape[0]
        first = engine.prefill(engine.to_device(engine.host_embeds(r.input_ids, features)), n, r.mm_token_type_ids)[-1]
        steps = [first] + [engine.decode(int(t), n + j) for j, t in enumerate(want[:-1])]
        out[f"{k}.tokens"] = torch.tensor(api.token_ids, dtype=torch.float32)
        out[f"{k}.step_logits"] = torch.stack([x.float().reshape(-1) for x in steps])
    return out


@contextmanager
def device(profile: str):
    """Each weight source runs in a child process that opens the card, runs both of its splits and exits (a process
    keeps the card until it exits, and the session is built for one checkpoint)."""
    import subprocess
    import sys
    import tempfile

    from safetensors.torch import load_file

    done: dict[str, dict[str, torch.Tensor]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        def run(s: Split) -> dict[str, torch.Tensor]:
            if s.name not in done:
                splits = [x for x in SPLITS if SOURCE_OF[x] == s.source]
                env = {**os.environ, "MEDGEMMA2_SOURCE": s.source}
                if os.environ.get("MEDGEMMA2_DATA"):  # one device weight cache per source, as packaging/ci/suite.yaml
                    env["MEDGEMMA2_CACHE"] = os.path.join(os.environ["MEDGEMMA2_DATA"], "tt_cache", s.source)
                subprocess.run([sys.executable, __file__, profile, s.source, tmp], check=True, env=env)
                done.update({x: load_file(os.path.join(tmp, f"{x}.safetensors")) for x in splits})
            return done[s.name]
        yield run


def _device_child(profile: str, source: str, out_dir: str) -> None:
    from safetensors.torch import save_file

    from tt_medgemma2 import SOURCES, MedGemma2

    model = MedGemma2.from_pretrained(backend="tt", profile=profile, weights_dir=weights(source), warmup=False)
    try:
        if model._weights["repo"] != SOURCES[source].repo:
            raise AssertionError(f"the session loaded {model._weights}, not {source}")
        for split in (x for x in SPLITS if SOURCE_OF[x] == source):
            outs = _device_split(model, load_split(split))
            save_file({k: v.contiguous() for k, v in outs.items()}, os.path.join(out_dir, f"{split}.safetensors"))
    finally:
        model.close()


def sample_metrics(steps: torch.Tensor, tokens: list[int], ref_steps: torch.Tensor, want: list[int]) -> dict[str, float]:
    from tt_medgemma2.compare import near_tie_agreement, pcc

    prefix = next((j for j, (x, y) in enumerate(zip(tokens, want)) if x != y), min(len(tokens), len(want)))
    pairs = list(zip(steps, ref_steps))
    return {"first_pcc": pcc(steps[0], ref_steps[0]), "step_pcc": min(pcc(x, y) for x, y in pairs),
            "near_tie": sum(near_tie_agreement(x[None], y[None]) for x, y in pairs) / len(pairs),
            "prefix": prefix / max(1, len(want))}


def metrics(out: dict, ref: dict, s: Split) -> dict[str, float]:
    rows = {}
    for k, name in enumerate(s.names):
        m = sample_metrics(out[f"{k}.step_logits"], out[f"{k}.tokens"].long().tolist(), ref[f"{k}.step_logits"],
                           ref[f"{k}.tokens"].long().tolist())
        rows.update({f"{name}_{kind}": float(v) for kind, v in m.items()})
    return rows


if __name__ == "__main__":
    import sys

    _device_child(*sys.argv[1:4])
