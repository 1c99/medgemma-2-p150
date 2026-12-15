"""Stage breakdown of warm calls through the Python API: preprocess (processor, chat template), generate (device),
postprocess (detokenize) and end to end, p50 / p99 over --iters calls of a shipped sample, after one untimed call.

    python code/scripts/bench.py --host-only --sample image          # processor and detokenize only, no model built
    flock ~/.p150.lock python code/scripts/bench.py --backend tt --profile accurate --sample text --max-new-tokens 16

The `generate` stage of the tt backend includes the engine's own sub-timings (see MedGemma2Output.timing_ms); they
are reported as they come.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

SAMPLES = ROOT / "code" / "tt_medgemma2" / "samples"
STEMS = {"image": "vqa_rad_test_0000", "text": "text_question", "text_long": "text_long", "cxr": "cxr_describe"}


def pct(xs, q):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))], 3)


def summary(samples: dict) -> dict:
    return {k: {"p50": pct(v, 50), "p99": pct(v, 99), "min": round(min(v), 3), "max": round(max(v), 3), "n": len(v)}
            for k, v in samples.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", default="tt", choices=["tt", "cpu_fp32"])
    ap.add_argument("--profile", default="accurate", choices=["fast", "accurate"])
    ap.add_argument("--sample", default="text", choices=sorted(STEMS))
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--host-only", action="store_true", help="time the processor and detokenize only")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    from tt_medgemma2.api import MedGemma2, build_messages
    from tt_medgemma2.host.preprocess import decode, encode

    spec = json.loads((SAMPLES / f"{STEMS[a.sample]}.request.json").read_text())
    image = SAMPLES / spec["image_file"] if spec.get("image_file") else None
    stages: dict[str, list[float]] = {}
    if a.host_only:
        from transformers import AutoProcessor

        path, _ = MedGemma2.resolve_weights()
        processor = AutoProcessor.from_pretrained(path)
        for _ in range(a.iters + 1):
            t0 = time.perf_counter()
            batch = encode(processor, build_messages(spec["prompt"], image, spec.get("system")))
            t1 = time.perf_counter()
            decode(processor, batch["input_ids"][0, -a.max_new_tokens:].tolist())
            t2 = time.perf_counter()
            stages.setdefault("preprocess", []).append((t1 - t0) * 1e3)
            stages.setdefault("postprocess", []).append((t2 - t1) * 1e3)
        stages = {k: v[1:] for k, v in stages.items()}
        label, device = "host", None
    else:
        with MedGemma2.from_pretrained(backend=a.backend, profile=a.profile) as model:
            kwargs = dict(image=image, system=spec.get("system"), max_new_tokens=a.max_new_tokens)
            model(spec["prompt"], **kwargs)
            for _ in range(a.iters):
                t0 = time.perf_counter()
                out = model(spec["prompt"], **kwargs)
                e2e = (time.perf_counter() - t0) * 1e3
                for k, v in out.timing_ms.items():
                    stages.setdefault(k, []).append(v)
                stages.setdefault("e2e", []).append(e2e)
                stages.setdefault("generated_tokens", []).append(len(out.token_ids))
            label, device = ("device" if a.backend == "tt" else "host"), model.device_info
    result = {"label": label, "backend": None if a.host_only else a.backend, "profile": a.profile,
              "sample": STEMS[a.sample], "max_new_tokens": a.max_new_tokens, "iters": a.iters, "device": device,
              "stages_ms": summary(stages)}
    print(json.dumps(result, indent=1))
    if a.out:
        a.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
