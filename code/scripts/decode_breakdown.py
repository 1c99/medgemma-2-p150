"""Where a traced decode step spends its time: the step is re-captured with one module class replaced by a cheap
stand-in of the same output shape, and the drop in median step time is that module's cost. The outputs of the
modified runs are meaningless; only their timing is reported.

  flock ~/.p150.lock python code/scripts/decode_breakdown.py --out decode_breakdown.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_text_stages import DATA  # noqa: E402

PARTS = ("none", "experts", "router", "shared_mlp", "attention")


def stand_in(part: str, layer):
    import ttnn

    if part == "experts":
        layer.moe.experts = lambda h, r, *a, **k: ttnn.mul(h, 0.0)
    elif part == "router":
        inner = layer.moe.router
        cache = {}

        def router(x, *a, **k):
            if "out" not in cache:
                cache["out"] = inner(x, *a, **k)
            out = cache["out"]
            if isinstance(out, tuple):
                return type(out)(*(ttnn.clone(t) for t in out))
            return ttnn.clone(out)

        layer.moe.router = router
    elif part == "shared_mlp":
        layer.shared_mlp = lambda h, *a, **k: ttnn.mul(h, 0.0)
    elif part == "attention":
        layer.self_attn = _AttnStandIn(layer.self_attn)


class _AttnStandIn:
    def __init__(self, inner):
        object.__setattr__(self, "_inner", inner)

    def __call__(self, x, *a, **k):
        import ttnn

        return ttnn.mul(x, 0.0)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="bfp8")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import ttnn
    from transformers import AutoConfig

    from tt_medgemma2.tt.engine import Engine
    from tt_medgemma2.tt.model import build, model_dir_for
    from tt_medgemma2.tt.session import open_mesh

    report = {"profile": a.profile, "steps": a.steps, "median_step_ms": {}}
    mesh = open_mesh()
    try:
        model, args, kv, page_table, _ = build(mesh, model_dir_for("gemma4"), DATA / "tt_cache" / "gemma4", a.profile)
        engine = Engine(mesh, model, args, kv, page_table, AutoConfig.from_pretrained(model_dir_for("gemma4")).image_token_id)
        originals = [(lay.moe.experts, lay.moe.router, lay.shared_mlp, lay.self_attn) for lay in model.layers]
        for part in PARTS:
            for lay, (ex, ro, sm, at) in zip(model.layers, originals):
                lay.moe.experts, lay.moe.router, lay.shared_mlp, lay.self_attn = ex, ro, sm, at
                stand_in(part, lay)
            engine.capture_decode(2, 64)
            times = []
            for s in range(a.steps):
                t = time.perf_counter()
                engine.decode(2, 64 + s)
                times.append(time.perf_counter() - t)
            engine.release_trace()
            report["median_step_ms"][part] = 1e3 * statistics.median(times[2:])
            print(part, round(report["median_step_ms"][part], 2), flush=True)
        full = report["median_step_ms"]["none"]
        report["cost_ms"] = {p: full - v for p, v in report["median_step_ms"].items() if p != "none"}
    finally:
        ttnn.close_mesh_device(mesh)
    a.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
