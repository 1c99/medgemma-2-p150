#!/usr/bin/env python3
"""Build (and optionally send) a request to medgemma-2-p150. Standard library only, any Python 3.9+.

    # /predict with an image: write the body, then send it with curl
    python3 code/tt_medgemma2/server/client.py --image code/tt_medgemma2/samples/vqa_rad_test_0000.png \
        --system "You are an expert radiologist." \
        --prompt "is there evidence of an aortic aneurysm?" --out req.json
    curl -s localhost:20000/predict -H 'Content-Type: application/json' -d @req.json

    # a shipped sample request, sent directly; --chat sends the same as /v1/chat/completions
    python3 code/tt_medgemma2/server/client.py --sample code/tt_medgemma2/samples/text_question.request.json \
        --url http://127.0.0.1:20000 [--chat]
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def predict_request(prompt: str, image: Optional[Path] = None, system: Optional[str] = None,
                    max_new_tokens: Optional[int] = None) -> Dict[str, Any]:
    body: Dict[str, Any] = {"prompt": prompt}
    if image is not None:
        body["image"] = {"data": base64.b64encode(Path(image).read_bytes()).decode()}
    if system:
        body["system"] = system
    if max_new_tokens is not None:
        body["max_new_tokens"] = max_new_tokens
    return body


def sample_request(path: Path, max_new_tokens: Optional[int] = None) -> Dict[str, Any]:
    """A shipped ``<sample>.request.json`` ({prompt, system, image_file, max_new_tokens}) -> a /predict body."""
    spec = json.loads(Path(path).read_text())
    image = Path(path).parent / spec["image_file"] if spec.get("image_file") else None
    n = max_new_tokens if max_new_tokens is not None else spec.get("max_new_tokens")
    return predict_request(spec["prompt"], image, spec.get("system"), n)


def chat_request(predict_body: Dict[str, Any], model: str = "google/medgemma-2-26B-A4B-it") -> Dict[str, Any]:
    """The same request as /v1/chat/completions (OpenAI shape, image as a data URL)."""
    user: Any = predict_body["prompt"]
    if "image" in predict_body:
        # Image before text, the order /predict renders, so both routes send the model the same prompt.
        user = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + predict_body["image"]["data"]}},
                {"type": "text", "text": predict_body["prompt"]}]
    msgs = ([{"role": "system", "content": predict_body["system"]}] if predict_body.get("system") else [])
    body: Dict[str, Any] = {"model": model, "messages": msgs + [{"role": "user", "content": user}], "temperature": 0}
    if predict_body.get("max_new_tokens") is not None:
        body["max_tokens"] = predict_body["max_new_tokens"]
    return body


def call(url: str, path: str, body: Optional[Dict[str, Any]] = None, timeout: float = 86400) -> Tuple[int, Any]:
    """GET (body None) or POST JSON; returns (HTTP status, parsed JSON or text)."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            code, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        code, raw = e.code, e.read()
    try:
        return code, json.loads(raw)
    except ValueError:
        return code, raw.decode(errors="replace")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--sample", type=Path, help="a shipped <sample>.request.json")
    src.add_argument("--prompt")
    ap.add_argument("--image", type=Path)
    ap.add_argument("--system")
    ap.add_argument("--max-new-tokens", type=int)
    ap.add_argument("--chat", action="store_true", help="build a /v1/chat/completions request instead")
    ap.add_argument("--out", type=Path, help="write the request body here")
    ap.add_argument("--url", help="send it and print the response")
    a = ap.parse_args(argv)
    body = sample_request(a.sample, a.max_new_tokens) if a.sample else \
        predict_request(a.prompt, a.image, a.system, a.max_new_tokens)
    if a.chat:
        body = chat_request(body)
    if a.out:
        a.out.write_text(json.dumps(body))
    if a.url:
        code, resp = call(a.url, "/v1/chat/completions" if a.chat else "/predict", body)
        print(json.dumps(resp, indent=1) if not isinstance(resp, str) else resp)
        return 0 if code == 200 else 1
    if not a.out:
        print(json.dumps(body))
    return 0


if __name__ == "__main__":
    sys.exit(main())
