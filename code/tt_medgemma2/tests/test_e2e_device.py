"""End to end on the p150 through the production path: MedGemma2.from_pretrained(backend="tt") with its traced decode,
on the gate split (text_question, vqa_rad_test_0000) and the held-out split (text_long, cxr_describe), against the fp32
CPU goldens of the same prompts (code/scripts/make_goldens.py, kept off the repo under $MEDGEMMA2_DATA/goldens).

Per sample, from the session engine and the API call:
  first_pcc      PCC of the prefill's last-position logits vs the golden first-step logits
  step_pcc       min PCC of the decode-step logits, decoding the golden answer tokens (teacher forced)
  near_tie       share of steps whose device argmax is a token the golden logits put within 0.5 of their max
  prefix         greedy answer tokens of the API call matching the golden answer, as a share of its length

  flock ~/.p150.lock env MEDGEMMA2_PROFILE=accurate python -m pytest -q -m device code/tt_medgemma2/tests/test_e2e_device.py

Gate keys are `<source>@<revision, 8 hex>:[<profile>:]<split>.<sample>_<metric>`, so the weights of one source are never
judged against another's thresholds; a source and revision with no rows fails with "no frozen gate" before it runs.
MEDGEMMA2_FREEZE=1 adds the rows of a source and profile that have none yet (bounds as in tt_medgemma2/gates.py; a
threshold that could not fail goes to "observed"); it never changes a frozen row.

test_trace_lifecycle_text_image_text runs a text, an image and a text request with the per-request decode trace, then
the same three eagerly, and requires every logits row of the traced runs to equal the eager one bit for bit.
"""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.device

SAMPLES = {"gate": ("text_question", "vqa_rad_test_0000"), "heldout": ("text_long", "cxr_describe")}
GATES = Path(__file__).with_name("test_e2e_device.gates.json")
METRICS = {"first_pcc": "min", "step_pcc": "min", "near_tie": "min", "prefix": "min"}


def _golden(source: str, sample: str):
    from safetensors.torch import load_file

    data = Path(os.environ.get("MEDGEMMA2_DATA", Path.home() / "data" / "medgemma-2-p150"))
    d = data / "goldens" / source / f"{sample}.float32"
    if not (d / "golden.safetensors").is_file():
        pytest.skip(f"no fp32 golden for {sample} under {d}")
    return load_file(d / "golden.safetensors"), json.loads((d / "golden.json").read_text())


def _request(sample: str) -> dict:
    return json.loads((Path(__file__).parents[1] / "samples" / f"{sample}.request.json").read_text())


def measure(model, source: str, sample: str) -> dict[str, float]:
    import torch

    from tt_medgemma2.compare import near_tie_agreement, pcc
    from tt_medgemma2.tt.engine import Request

    golden, meta = _golden(source, sample)
    req = _request(sample)
    image = Path(__file__).parents[1] / "samples" / req["image_file"] if req.get("image_file") else None
    out = model(req["prompt"], image=image, system=req.get("system"), max_new_tokens=req["max_new_tokens"])
    want = golden["sequence"][0, meta["prompt_len"]:].tolist()
    prefix = next((k for k, (x, y) in enumerate(zip(out.token_ids, want)) if x != y), min(len(out.token_ids), len(want)))

    engine = model._runner.__self__.engine
    batch = {k[6:]: v for k, v in golden.items() if k.startswith("input/")}
    r = Request.from_batch(batch)
    if not torch.equal(r.input_ids, torch.tensor(engine_ids(model, req))):
        raise AssertionError(f"{sample}: the API prompt differs from the golden prompt")
    features = engine.image_features(r) if r.has_image else None
    n = r.input_ids.shape[0]
    first = engine.prefill(engine.to_device(engine.host_embeds(r.input_ids, features)), n, r.mm_token_type_ids)[-1]
    got = [first] + [engine.decode(int(t), n + k) for k, t in enumerate(want[:-1])]
    steps = golden["step_logits"]
    return {"first_pcc": pcc(first, steps[0]), "step_pcc": min(pcc(x, y) for x, y in zip(got, steps)),
            "near_tie": sum(near_tie_agreement(x[None], y[None]) for x, y in zip(got, steps)) / len(got),
            "prefix": prefix / max(1, len(want)), "_tokens": out.token_ids, "_golden_tokens": want}


def engine_ids(model, req: dict) -> list[int]:
    from tt_medgemma2.api import build_messages
    from tt_medgemma2.host.preprocess import encode

    image = Path(__file__).parents[1] / "samples" / req["image_file"] if req.get("image_file") else None
    return encode(model.processor, build_messages(req["prompt"], image, req.get("system")))["input_ids"][0].tolist()


@pytest.fixture(scope="module")
def model():
    from tt_medgemma2 import MedGemma2

    m = MedGemma2.from_pretrained(backend="tt")
    yield m
    m.close()


def gate_prefix(source: str, revision: str | None, profile: str) -> str:
    return f"{source}@{(revision or 'unpinned')[:8]}:" + ("" if profile == "accurate" else f"{profile}:")


def freeze_rows(seen: dict, stamp: str) -> tuple[dict, dict]:
    """(gate rows, observed rows) for key -> (value, direction, metric); bounds as in tt_medgemma2.gates."""
    from tt_medgemma2.gates import VacuousGate, bound

    rows, observed = {}, {}
    for k, (v, d, metric) in seen.items():
        try:
            rows[k] = {"threshold": bound(k, v, d), "direction": d, "metric": metric, "value_at_freeze": v,
                       "frozen_at": stamp}
        except VacuousGate:
            observed[k] = {"direction": d, "metric": metric, "value_at_freeze": v, "frozen_at": stamp}
    return rows, observed


def test_e2e_gates(model):
    from tt_medgemma2.api import MedGemma2

    source = os.environ.get("MEDGEMMA2_SOURCE", MedGemma2.DEFAULT_SOURCE)
    prefix = gate_prefix(source, model._weights["revision"], model.profile)
    freezing = os.environ.get("MEDGEMMA2_FREEZE") == "1"
    table = json.loads(GATES.read_text())
    rows, observed = table["gates"], table.setdefault("observed", {})
    frozen = [k for k in (*rows, *observed) if k.startswith(prefix) and ":" not in k[len(prefix):]]
    if not freezing and not frozen:
        pytest.fail(f"no frozen gate for {prefix} (source {source}, profile {model.profile})")
    seen, report = {}, {}
    for split, samples in SAMPLES.items():
        for sample in samples:
            m = measure(model, source, sample)
            report[sample] = m
            for metric, direction in METRICS.items():
                seen[f"{prefix}{split}.{sample}_{metric}"] = (m[metric], direction, metric)
    out = Path(os.environ.get("MEDGEMMA2_E2E_OUT", "e2e.json"))
    out.write_text(json.dumps({"profile": model.profile, "source": source, "gate_prefix": prefix, "samples": report},
                              indent=1))
    if freezing and not frozen:
        stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        new_rows, new_observed = freeze_rows(seen, stamp)
        rows.update(new_rows)
        observed.update(new_observed)
        GATES.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    fails = [f"{k}: {v:.6g} vs {rows[k]['threshold']:.6g}" for k, (v, d, _) in seen.items() if k in rows
             and not (v >= rows[k]["threshold"] if d == "min" else v <= rows[k]["threshold"])]
    missing = [k for k in seen if k not in rows and k not in observed]
    assert not missing, f"no frozen gate for {missing}"
    assert not fails, fails


TRACE_SEQUENCE = ("text_question", "vqa_rad_test_0000", "text_long")


def test_trace_lifecycle_text_image_text(model):
    """16 tokens per request, stop tokens ignored, so every request decodes 15 steps."""
    import torch

    from tt_medgemma2.api import build_messages
    from tt_medgemma2.host.preprocess import encode

    session = model._runner.__self__

    def run(traced: bool) -> list[tuple[list[int], list[torch.Tensor]]]:
        session.engine.trace_decode = traced
        runs = []
        for sample in TRACE_SEQUENCE:
            req = _request(sample)
            image = Path(__file__).parents[1] / "samples" / req["image_file"] if req.get("image_file") else None
            rows = []
            gen = session.generate(encode(model.processor, build_messages(req["prompt"], image, req.get("system"))),
                                   16, set(), lambda name, t: rows.append(t.clone()))
            runs.append((gen.tokens, rows))
        assert not session.engine.traced, "a trace outlived its request"
        return runs

    try:
        traced, eager = run(True), run(False)
    finally:
        session.engine.trace_decode = True
    for sample, (t_ids, t_rows), (e_ids, e_rows) in zip(TRACE_SEQUENCE, traced, eager):
        assert t_ids == e_ids, sample
        assert len(t_rows) == len(e_rows) == 16, sample
        bad = [k for k, (x, y) in enumerate(zip(t_rows, e_rows)) if not torch.equal(x, y)]
        assert not bad, f"{sample}: traced logits differ from eager at steps {bad}"
