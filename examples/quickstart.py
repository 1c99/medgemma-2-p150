#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Quickstart: the model card's Python snippet on a shipped sample.

    pip install -e .                                  # once, from the repo root, in an environment that has ttnn
    python examples/quickstart.py [--backend tt|cpu_fp32] [--profile fast|accurate] [--sample vqa_rad_test_0000]

Writes <out-dir>/quickstart.json (the same JSON as POST /predict, minus the server's timings). The default input is
the shipped VQA-RAD sample code/tt_medgemma2/samples/vqa_rad_test_0000.png (CC0-1.0), found relative to this file.
`--backend cpu_fp32` runs the fp32 CPU reference of the same weights (streamed layer by layer, about 10 GB of RAM,
minutes per answer) on any machine.
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SAMPLES = REPO / "code" / "tt_medgemma2" / "samples"
ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="tt", choices=["tt", "cpu_fp32"])
ap.add_argument("--profile", default=None, choices=["fast", "accurate"])
ap.add_argument("--sample", default="vqa_rad_test_0000", help="a shipped <sample>.request.json stem")
ap.add_argument("--max-new-tokens", type=int, help="default: the sample's")
ap.add_argument("--out-dir", default=str(REPO / "examples" / "output"))
args = ap.parse_args()
spec = json.loads((SAMPLES / f"{args.sample}.request.json").read_text())
image = SAMPLES / spec["image_file"] if spec.get("image_file") else None

# --- the model card snippet ----------------------------------------------------------------------------------------
from tt_medgemma2 import MedGemma2  # noqa: E402

with MedGemma2.from_pretrained(backend=args.backend, profile=args.profile) as model:   # weights, device, warm-up
    out = model(spec["prompt"], image=image, system=spec.get("system"),
                max_new_tokens=args.max_new_tokens or spec["max_new_tokens"])
print(out.text)
# --------------------------------------------------------------------------------------------------------------------

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "quickstart.json").write_text(json.dumps(out.to_dict(), indent=1) + "\n")
print(f"{out.finish_reason}, {len(out.token_ids)} tokens -> {out_dir / 'quickstart.json'}")
