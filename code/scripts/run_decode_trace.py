"""Traced decode against eager decode (bit for bit), and the speed rows: warm TTFT and decode tokens/s.

  flock ~/.p150.lock python code/scripts/run_decode_trace.py --sample text_question --new-tokens 64 \
      --out packaging/evidence/p150/decode_trace.gemma4.bfp8.text_question.json

1. Warm prefill of the sample prompt (the image samples go through the device vision tower and the image mask), timed.
2. Eager greedy decode of --new-tokens tokens (EOS does not stop it), every step's logits kept.
3. Prefill again, capture one decode step as a metal trace, then replay it feeding the same tokens. Every replayed
   step's logits must equal the eager ones exactly.
Times are wall clock on the host and include reading the 262k logits back and the host argmax.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_text_stages import DATA, load_golden, run_vision  # noqa: E402
from tt_medgemma2.host_kernels import pin  # noqa: E402

TRACE_REGION = 200_000_000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="gemma4")
    ap.add_argument("--sample", default="text_question")
    ap.add_argument("--profile", default="bfp8")
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pin()
    a.control = "none"

    import ttnn
    from transformers import AutoConfig

    from tt_medgemma2.tt.model import build, model_dir_for, open_p150

    golden, meta = load_golden(a.source, a.sample)
    prompt = golden["input/input_ids"][0]
    p = prompt.shape[0]
    report = {"source": a.source, "sample": a.sample, "profile": a.profile, "prompt_len": p,
              "new_tokens": a.new_tokens}
    mesh = open_p150(TRACE_REGION)
    try:
        model, args, kv, page_table, _ = build(mesh, model_dir_for(a.source), DATA / "tt_cache" / a.source, a.profile)
        from tt_medgemma2.tt.engine import Engine

        image_token_id = AutoConfig.from_pretrained(model_dir_for(a.source)).image_token_id
        engine = Engine(mesh, model, args, kv, page_table, image_token_id)
        mm, features = golden.get("input/mm_token_type_ids"), None
        if "input/pixel_values" in golden:
            features, report["vision"] = run_vision(mesh, a, golden, engine)

        def prefill() -> tuple[torch.Tensor, float]:
            t = time.perf_counter()
            logits = engine.prefill(engine.to_device(engine.host_embeds(prompt, features)), p, mm)
            return logits[-1], time.perf_counter() - t

        prefill()  # compile
        ttft = [prefill()[1] for _ in range(3)]
        report["prefill_seconds_warm"] = ttft

        first, _ = prefill()
        tokens, eager_logits, eager_times = [int(first.argmax())], [], []
        for s in range(a.new_tokens - 1):
            t = time.perf_counter()
            out = engine.decode(tokens[-1], p + s)
            nxt = int(out.argmax())
            eager_times.append(time.perf_counter() - t)
            eager_logits.append(out)
            tokens.append(nxt)

        # Traced: the engine's captured step (captured at the first decode position with the first eager token, as
        # Engine.generate does), replayed with the eager tokens from that same step on.
        prefill()
        engine.capture_decode(tokens[0], p)
        traced_times, mismatches, max_diff = [], 0, 0.0
        try:
            for s in range(a.new_tokens - 1):
                t = time.perf_counter()
                out = engine.decode(tokens[s], p + s)
                int(out.argmax())
                traced_times.append(time.perf_counter() - t)
                if not torch.equal(out, eager_logits[s]):
                    mismatches += 1
                    max_diff = max(max_diff, float((out - eager_logits[s]).abs().max()))
        finally:
            engine.release_trace()

        def tps(times):
            return 1.0 / statistics.median(times)

        report |= {"tokens": tokens, "eager_step_seconds_median": statistics.median(eager_times),
                   "traced_step_seconds_median": statistics.median(traced_times),
                   "eager_tokens_per_second": tps(eager_times), "traced_tokens_per_second": tps(traced_times),
                   "traced_vs_eager_mismatched_steps": mismatches, "traced_vs_eager_max_abs_diff": max_diff,
                   "steps_compared": a.new_tokens - 1}
        ttnn.synchronize_device(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ("tokens",)}))


if __name__ == "__main__":
    main()
