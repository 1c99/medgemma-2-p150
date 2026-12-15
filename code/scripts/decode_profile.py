"""Where one traced decode step spends its time on the p150. Two runs of the same captured step (text_question prompt):

host split (no profiler): per-phase wall time of a replayed step, the device-only step time of back-to-back replays,
and the readback and host argmax alone.

  flock ~/.p150.lock python code/scripts/decode_profile.py --profile bfp8 --out <dir>/host.bfp8.json

device ops: one replay between tracy signposts "start" and "stop", for the ops CSV that profile_summary.py reads.

  TT_METAL_DEVICE_PROFILER=1 flock ~/.p150.lock python -m tracy -p -r -v --op-support-count 20000 \
      code/scripts/decode_profile.py --device-ops --profile bfp8 --out <dir>/ops_run.bfp8.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_text_stages import DATA, load_golden  # noqa: E402
from tt_medgemma2.host_kernels import pin  # noqa: E402

TRACE_REGION = 200_000_000
PHASES = ("inputs_host", "h2d_copy", "enqueue", "device_wait", "readback", "to_fp32", "argmax")


def stats(xs: list[float]) -> dict:
    ms = sorted(1e3 * x for x in xs)
    return {"n": len(ms), "p50_ms": round(statistics.median(ms), 3), "min_ms": round(ms[0], 3),
            "max_ms": round(ms[-1], 3)}


def host_split(engine, mesh, prompt_len: int, first: int, steps: int) -> dict:
    import ttnn

    trace, dev, out = engine._trace
    vocab = engine.args.vocab_size
    split = {k: [] for k in PHASES}
    token = first
    for s in range(steps):
        t = [time.perf_counter()]
        host = engine._decode_inputs(token, prompt_len + s)
        t.append(time.perf_counter())
        for h, d in zip(host, dev):
            ttnn.copy_host_to_device_tensor(h, d)
        t.append(time.perf_counter())
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        t.append(time.perf_counter())
        ttnn.synchronize_device(mesh)
        t.append(time.perf_counter())
        raw = ttnn.to_torch(out)
        t.append(time.perf_counter())
        logits = raw.float().reshape(-1)[:vocab]
        t.append(time.perf_counter())
        token = int(logits.argmax())
        t.append(time.perf_counter())
        for k, a, b in zip(PHASES, t, t[1:]):
            split[k].append(b - a)
    return {k: stats(v[2:]) for k, v in split.items()}


def production_steps(engine, prompt_len: int, first: int, steps: int) -> dict:
    token, times = first, []
    for s in range(steps):
        t = time.perf_counter()
        token = int(engine.decode(token, prompt_len + s).argmax())
        times.append(time.perf_counter() - t)
    return stats(times[2:])


def back_to_back(mesh, trace, replays: int) -> float:
    """Seconds per replay with the host only enqueueing: the device-bound step time."""
    import ttnn

    ttnn.synchronize_device(mesh)
    t = time.perf_counter()
    for _ in range(replays):
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    return (time.perf_counter() - t) / replays


def readback_alone(mesh, out, vocab: int, n: int) -> dict:
    import ttnn

    ttnn.synchronize_device(mesh)
    rb, conv, am = [], [], []
    for _ in range(n):
        t0 = time.perf_counter()
        raw = ttnn.to_torch(out)
        t1 = time.perf_counter()
        logits = raw.float().reshape(-1)[:vocab]
        t2 = time.perf_counter()
        int(logits.argmax())
        t3 = time.perf_counter()
        rb.append(t1 - t0), conv.append(t2 - t1), am.append(t3 - t2)
    return {"to_torch": stats(rb), "to_fp32": stats(conv), "argmax": stats(am),
            "host_tensor": {"shape": list(raw.shape), "dtype": str(raw.dtype)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="medgemma2")
    ap.add_argument("--sample", default="text_question")
    ap.add_argument("--profile", default="bfp8")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--device-ops", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pin()

    import ttnn

    from tt_medgemma2.tt.engine import Engine
    from tt_medgemma2.tt.model import build, model_dir_for, open_p150

    golden, _ = load_golden(a.source, a.sample)
    prompt = golden["input/input_ids"][0]
    p = prompt.shape[0]
    report = {"source": a.source, "sample": a.sample, "profile": a.profile, "prompt_len": p, "batch": 1}
    mesh = open_p150(TRACE_REGION)
    try:
        model, args, kv, page_table, _ = build(mesh, model_dir_for(a.source), DATA / "tt_cache" / a.source, a.profile)
        engine = Engine(mesh, model, args, kv, page_table, image_token_id=-1)

        def prefill() -> int:
            return int(engine.prefill(engine.to_device(engine.host_embeds(prompt)), p)[-1].argmax())

        prefill()
        first = prefill()
        engine.capture_decode(first, p)
        trace, _, out = engine._trace
        report["logits_device"] = {"shape": list(out.shape), "dtype": str(out.dtype), "layout": str(out.layout),
                                   "memory": str(out.memory_config().buffer_type)}
        try:
            if a.device_ops:
                from tracy import signpost

                for _ in range(2):
                    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                ttnn.ReadDeviceProfiler(mesh)
                signpost("start")
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                ttnn.synchronize_device(mesh)
                signpost("stop")
                ttnn.ReadDeviceProfiler(mesh)
                report["device_ops"] = "one replay between signposts start and stop"
            else:
                report["host_split_synced"] = host_split(engine, mesh, p, first, a.steps)
                report["production_step"] = production_steps(engine, p + a.steps, first, a.steps)
                b2b = [back_to_back(mesh, trace, 16) for _ in range(5)]
                report["back_to_back_replay_ms"] = {"per_step_ms": [round(1e3 * x, 3) for x in b2b],
                                                    "p50_ms": round(1e3 * statistics.median(b2b), 3)}
                report["readback_alone"] = readback_alone(mesh, out, args.vocab_size, 20)
        finally:
            engine.release_trace()
        ttnn.synchronize_device(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
