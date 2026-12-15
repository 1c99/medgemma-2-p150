#!/usr/bin/env python3
"""Smoke test of a running medgemma-2-p150 server. Standard library only, any Python 3.9+.

    python3 code/tt_medgemma2/server/smoke_test.py --url http://127.0.0.1:20000 --wait 600 \
        --expect-backend cpu_fp32 --profile accurate --out smoke.json
    # a served container package, one serve profile (what code/scripts/container_smoke.sh runs):
    python3 code/tt_medgemma2/server/smoke_test.py --url http://127.0.0.1:20000 --wait 1800 \
        --manifest <out>/medgemma-2-p150/tt_kernel_manifest.json [--profile NAME] --expect-backend tt

Prints one line, ``PASS ...`` or ``FAIL ...``, and exits 0 or 1. Checks:
  * ``/health`` reports ``ok`` within ``--wait`` seconds; ``/info`` and ``/v1/models`` answer;
  * ``/info.backend == --expect-backend`` and ``/info.profile == --profile`` (or the manifest's default profile);
  * ``POST /predict`` of a shipped sample (``--sample image``, ``text`` or ``cxr``) answers 200 with the documented keys;
  * the output agrees with the ``<sample>.<source>.reference.json`` whose ``weights`` are the served ones (the fp32
    CPU reference of the same weights) within
    ``REFERENCE_GATES`` (the first generated token); the ``cpu_fp32`` backend must reproduce the reference tokens
    exactly; a missing reference file is a FAIL;
  * ``POST /v1/chat/completions`` of the same sample returns the same text (skipped with ``--skip-chat``);
  * malformed requests answer 400.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import client  # noqa: E402

MODEL = "medgemma-2-p150"
SAMPLES = HERE.parent / "samples"
SAMPLE_STEMS = {"image": "vqa_rad_test_0000", "text": "text_question", "text_long": "text_long", "cxr": "cxr_describe"}
REFERENCE_GATES = {"first_token_match": 1.0}
PREDICT_KEYS = ("model", "weights", "backend", "profile", "text", "token_ids", "finish_reason", "usage", "timing_ms")
TIMING_KEYS = ("decode", "model_call", "total")


def wait_ready(url: str, wait_s: float) -> Dict[str, Any]:
    deadline, last = time.time() + wait_s, {"status": "unreachable"}
    while True:
        try:
            code, body = client.call(url, "/health", timeout=30)
            if code == 200 and isinstance(body, dict):
                last = body
                if body.get("status") in ("ok", "error"):
                    return body
        except (OSError, urllib.error.URLError) as e:
            last = {"status": "unreachable", "error": str(e)}
        if time.time() >= deadline:
            return last
        time.sleep(5)


def manifest_default_profile(path: Path) -> Optional[str]:
    m = json.loads(path.read_text())
    c = m.get("container") or m
    profiles = c.get("serve_profiles") or [{}]
    return c.get("default_profile") or profiles[0].get("name")


def compare_reference(body: Dict[str, Any], ref: Dict[str, Any], backend: str) -> tuple:
    got, want = list(body.get("token_ids") or []), list(ref.get("token_ids") or [])
    prefix = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
    metrics = {"first_token_match": float(bool(got) and bool(want) and got[0] == want[0]), "prefix_tokens": prefix,
               "tokens": len(got), "reference_tokens": len(want), "all_tokens_match": got == want}
    fails = [f"{k} {metrics[k]} < {v}" for k, v in REFERENCE_GATES.items() if metrics[k] < v]
    if backend == "cpu_fp32" and got != want[:len(got)]:
        fails.append(f"cpu_fp32 tokens {got} differ from the reference {want[:len(got)]}")
    return metrics, fails


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--sample", choices=sorted(SAMPLE_STEMS), default="text")
    ap.add_argument("--max-new-tokens", type=int, help="override the sample's max_new_tokens")
    ap.add_argument("--expect-backend", default="tt", choices=["tt", "cpu_fp32"])
    ap.add_argument("--profile", help="serve profile under test (default: --manifest's default_profile)")
    ap.add_argument("--manifest", type=Path, help="staged tt_kernel_manifest.json")
    ap.add_argument("--skip-chat", action="store_true", help="do not repeat the sample on /v1/chat/completions")
    ap.add_argument("--wait", type=float, default=0.0, help="seconds to wait for /health == ok")
    ap.add_argument("--out", type=Path, help="write the evidence (info, responses, metrics) here")
    ap.add_argument("--request", type=Path, help="send this <name>.request.json instead of --sample's (needs --reference)")
    ap.add_argument("--reference", type=Path, help="fp32 reference .json for --request")
    a = ap.parse_args(argv)
    if a.request and not a.reference:
        ap.error("--request needs --reference")
    return a


def request_and_reference(a: argparse.Namespace, weights: str) -> tuple:
    """The request file, and the fp32 reference whose ``weights`` (repo@revision) is the served one, or None."""
    if a.request:
        return a.request, a.reference
    stem = SAMPLE_STEMS[a.sample]
    refs = [p for p in sorted(SAMPLES.glob(f"{stem}.*.reference.json"))
            if json.loads(p.read_text()).get("weights") == weights]
    return SAMPLES / f"{stem}.request.json", (refs[0] if refs else None)


def main(argv: Optional[List[str]] = None) -> int:
    a = parse_args(argv)
    url, fails, evidence = a.url.rstrip("/"), [], {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    health = wait_ready(url, a.wait)
    evidence["health"] = health
    if health.get("status") != "ok":
        print(f"FAIL {MODEL} /health status={health.get('status')!r} after {a.wait:.0f} s: {health.get('error')}")
        return 1
    code_i, info = client.call(url, "/info", timeout=60)
    code_m, models = client.call(url, "/v1/models", timeout=60)
    evidence.update(info=info, models=models)
    if code_i != 200 or code_m != 200:
        fails.append(f"/info HTTP {code_i}, /v1/models HTTP {code_m}")
        info = info if isinstance(info, dict) else {}
    profile = a.profile or (manifest_default_profile(a.manifest) if a.manifest else None)
    if info.get("backend") != a.expect_backend:
        fails.append(f"/info backend {info.get('backend')!r} != {a.expect_backend!r}")
    if profile and info.get("profile") != profile:
        fails.append(f"/info profile {info.get('profile')!r} != {profile!r}")

    w = info.get("weights") or {}
    request_path, ref_path = request_and_reference(a, f"{w.get('repo')}@{w.get('revision')}")
    stem = request_path.name.removesuffix(".request.json")
    request = client.sample_request(request_path, a.max_new_tokens)
    t0 = time.perf_counter()
    code, body = client.call(url, "/predict", request)
    rtt_ms = (time.perf_counter() - t0) * 1e3
    evidence.update(sample=stem, predict_status=code, predict=body, predict_rtt_ms=round(rtt_ms, 1))
    metrics: Dict[str, Any] = {}
    if code != 200 or not isinstance(body, dict):
        fails.append(f"/predict HTTP {code}: {str(body)[:300]}")
        body = {}
    else:
        fails += [f"/predict missing key {k!r}" for k in PREDICT_KEYS if k not in body]
        fails += [f"/predict timing_ms missing {k!r}" for k in TIMING_KEYS if k not in body.get("timing_ms", {})]
        ref = json.loads(ref_path.read_text()) if ref_path and ref_path.is_file() else {}
        if not ref:
            fails.append(f"no fp32 CPU reference for {stem} and the served weights {w.get('repo')}@{w.get('revision')}")
        evidence.update(request_file=str(request_path), reference_file=str(ref_path), reference_token_ids=ref.get("token_ids"))
        metrics, more = compare_reference(body, ref, a.expect_backend)
        fails += more
    evidence["reference_metrics"] = metrics

    if not a.skip_chat and body:
        code_c, chat = client.call(url, "/v1/chat/completions", client.chat_request(request))
        evidence.update(chat_status=code_c, chat=chat)
        if code_c != 200 or not isinstance(chat, dict):
            fails.append(f"/v1/chat/completions HTTP {code_c}: {str(chat)[:300]}")
        else:
            msg = (chat.get("choices") or [{}])[0].get("message", {}).get("content")
            if chat.get("object") != "chat.completion" or msg != body.get("text"):
                fails.append(f"/v1/chat/completions content {msg!r} != /predict text {body.get('text')!r}")

    bad = [("/predict", {"prompt": "x", "image": {"data": "not base64!"}}),
           ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "temperature": 0.7})]
    for path, req in bad:
        code_b, resp = client.call(url, path, req, timeout=60)
        evidence.setdefault("bad_requests", []).append({"path": path, "status": code_b, "body": resp})
        if code_b != 400:
            fails.append(f"malformed {path} answered {code_b}, expected 400")

    summary = (f"backend={info.get('backend')} profile={info.get('profile')} sample={stem} "
               f"tokens={metrics.get('tokens')} first_token_match={metrics.get('first_token_match')} "
               f"all_tokens_match={metrics.get('all_tokens_match')} "
               f"text={body.get('text')!r}")
    line = (f"FAIL {MODEL} {summary}: " + "; ".join(fails)) if fails else f"PASS {MODEL} {summary}"
    evidence.update(result="FAIL" if fails else "PASS", fails=fails, line=line)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(evidence, indent=1) + "\n")
    print(line)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
