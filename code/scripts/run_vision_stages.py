"""Vision tower and projector on the p150 against the fp32 goldens of an image sample.

  flock ~/.p150.lock python code/scripts/run_vision_stages.py --source gemma4 --sample vqa_rad_test_0000 \
      --out packaging/evidence/p150/vision_stages.gemma4.vqa_rad_test_0000.json

Two runs: chained (the device feeds itself) and isolated (each encoder layer fed its golden input, by running the
layers one at a time from the golden tensors). --control zero_pos drops the position table and must fail.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_medgemma2.compare import metric  # noqa: E402
from tt_medgemma2.host_kernels import pin  # noqa: E402
from run_text_stages import load_golden  # noqa: E402


def build_tower(mesh, source: str, weight_dtype: str, residual_fp32: bool = True):
    import ttnn
    from transformers import AutoConfig

    from tt_medgemma2.reference.streaming import Checkpoint
    from tt_medgemma2.tt.model import model_dir_for
    from tt_medgemma2.tt.vision import TtVisionTower
    from tt_medgemma2.vision_prep import VisionShape

    model_dir = model_dir_for(source)
    ckpt = Checkpoint(model_dir)
    shape = VisionShape.from_config(AutoConfig.from_pretrained(model_dir).vision_config)
    dtype = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b}[weight_dtype]
    return TtVisionTower(mesh, lambda k: ckpt.get(k, torch.float32), shape, dtype, residual_fp32=residual_fp32), shape


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="gemma4")
    ap.add_argument("--sample", default="vqa_rad_test_0000")
    ap.add_argument("--weights", choices=("bf16", "bfp8"), default="bf16")
    ap.add_argument("--residual", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--control", choices=("none", "zero_pos"), default="none")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pin()

    import ttnn

    from tt_medgemma2.tt.model import open_p150
    from tt_medgemma2.tt.taps import to_host

    golden, meta = load_golden(a.source, a.sample)
    pixels = golden["input/pixel_values"][0]
    positions = golden["input/image_position_ids"][0]
    report = {"source": a.source, "sample": a.sample, "weights": a.weights, "residual": a.residual,
              "control": a.control,
              "patches": int(positions.shape[0]), "padding_patches": int((positions == -1).all(-1).sum())}
    mesh = open_p150()
    try:
        t = time.perf_counter()
        tower, shape = build_tower(mesh, a.source, a.weights, a.residual == "fp32")
        if a.control == "zero_pos":
            tower.table = torch.zeros_like(tower.table)
        report["build_seconds"] = time.perf_counter() - t
        img = tower.prepare(pixels, positions)
        n = positions.shape[0]
        stages = {}

        def keep(name, x):
            h = to_host(x)
            stages[name] = h.reshape(-1, h.shape[-1])

        tower(img, keep)  # compile
        t = time.perf_counter()
        out = tower(img)
        ttnn.synchronize_device(mesh)
        report["tower_seconds_warm"] = time.perf_counter() - t
        stages = {}
        tower(img, keep)
        rows = []
        for name, got in stages.items():
            g = golden[f"stage/{name}"]
            g = g.reshape(-1, g.shape[-1])
            rows.append(metric(name, got[: g.shape[0]], g).row())
        report["chained"] = rows

        iso = []
        for i in range(shape.layers):
            gin = golden["stage/vision.patch_embed" if i == 0 else f"stage/vision.layer.{i - 1}"].reshape(n, -1)
            x = tower._host(torch.nn.functional.pad(gin, (0, 0, 0, img.mask.shape[-1] - n)), tower.residual_dtype)
            got = to_host(tower.layer(x, tower.layers[i], img)).reshape(-1, shape.hidden)[:n]
            iso.append(metric(f"vision.layer.{i}", got, golden[f"stage/vision.layer.{i}"].reshape(n, -1)).row())
        report["isolated"] = iso
        del out
    finally:
        ttnn.close_mesh_device(mesh)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    worst = min(r["pcc"] for r in report["chained"])
    print(json.dumps({k: v for k, v in report.items() if k not in ("chained", "isolated")} | {"min_chained_pcc": worst}))


if __name__ == "__main__":
    main()
