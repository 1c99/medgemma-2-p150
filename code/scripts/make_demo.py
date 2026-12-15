"""Render media/ from the shipped VQA-RAD sample through the Python API: the image with its question and the model's
answer, and a JSON record of the call (timings written as "..."). Adds or replaces its row in media/ATTRIBUTION.md.

    flock ~/.p150.lock python code/scripts/make_demo.py --backend tt --profile accurate
    python code/scripts/make_demo.py --backend cpu_fp32          # fp32 CPU reference, about 10 GB of RAM
"""

import argparse
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

SAMPLES = ROOT / "code" / "tt_medgemma2" / "samples"
MEDIA = ROOT / "media"
DATASET_ANSWER = "yes"  # VQA-RAD test row 0 (samples/README.md)
HEADER = ["# Media attribution", "", "Every file in `media/`, with its source, licence and how it was made.", "",
          "| file | source | licence | changes | size | backend, profile, hardware |", "| --- | --- | --- | --- | --- | --- |"]


def render(image_path: Path, question: str, answer: str, caption: str):
    from PIL import Image, ImageDraw

    img = Image.open(image_path).convert("RGB")
    img.thumbnail((512, 512))
    lines = textwrap.wrap(f"Q: {question}", 70) + textwrap.wrap(f"A: {answer}", 70) + [""] + textwrap.wrap(caption, 80)
    canvas = Image.new("RGB", (max(img.width, 560), img.height + 16 * len(lines) + 20), "white")
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        draw.text((8, img.height + 10 + 16 * i), line, fill="black")
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", default="tt", choices=["tt", "cpu_fp32"])
    ap.add_argument("--profile", default="accurate", choices=["fast", "accurate"])
    a = ap.parse_args()
    from tt_medgemma2 import MedGemma2

    spec = json.loads((SAMPLES / "vqa_rad_test_0000.request.json").read_text())
    image = SAMPLES / spec["image_file"]
    with MedGemma2.from_pretrained(backend=a.backend, profile=a.profile, warmup=False) as model:
        out = model(spec["prompt"], image=image, system=spec.get("system"), max_new_tokens=spec["max_new_tokens"])
    where = "fp32 CPU reference" if a.backend == "cpu_fp32" else f"tt backend, {a.profile} profile, p150"
    stem = "demo_cpu_fp32" if a.backend == "cpu_fp32" else f"demo_tt_{a.profile}"
    MEDIA.mkdir(exist_ok=True)
    png = MEDIA / f"{stem}.png"
    render(image, spec["prompt"].split("\n")[0], out.text,
           f"medgemma-2-p150 ({out.weights.split('@')[0]}), {where}. VQA-RAD test row 0 (CC0-1.0); "
           f"the dataset's answer is '{DATASET_ANSWER}'.").save(png)
    body = out.to_dict()
    body["timing_ms"] = {k: "..." for k in body["timing_ms"]}
    (MEDIA / f"{stem}.json").write_text(json.dumps(body, indent=1) + "\n")
    hardware = "none (CPU)" if a.backend == "cpu_fp32" else "p150"
    row = (f"| `{png.name}`, `{stem}.json` | `code/tt_medgemma2/samples/vqa_rad_test_0000.png` (VQA-RAD test row 0, "
           f"`flaviagiammarino/vqa-rad`) | CC0-1.0 | downscaled to fit 512 px, question and answer text added | "
           f"{png.stat().st_size // 1024} KB | {a.backend}, {a.profile}, {hardware} |")
    att = MEDIA / "ATTRIBUTION.md"
    lines = att.read_text().splitlines() if att.is_file() else HEADER
    lines = [x for x in lines if not x.startswith(f"| `{png.name}`") and "No media files" not in x]
    att.write_text("\n".join(lines + [row]) + "\n")
    print(png, repr(out.text))


if __name__ == "__main__":
    main()
