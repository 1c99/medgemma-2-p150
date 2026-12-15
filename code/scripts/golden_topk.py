"""The fp32 CPU reference's top-k first answer tokens of a sample, from its golden (the first-step logits).

  python code/scripts/golden_topk.py --sample vqa_rad_test_0000 --out packaging/evidence/fp32/vqa_rad_test_0000.top3.json

The card's statement that the fp32 reference ranks the VQA-RAD answers close comes from this file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_text_stages import DATA  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="gemma4")
    ap.add_argument("--sample", default="vqa_rad_test_0000")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from safetensors import safe_open
    from transformers import AutoTokenizer

    from tt_medgemma2.tt.model import model_dir_for

    d = DATA / "goldens" / a.source / f"{a.sample}.float32"
    with safe_open(str(d / "golden.safetensors"), "pt") as f:
        first = f.get_slice("step_logits")[0].float().reshape(-1)
    meta = json.loads((d / "golden.json").read_text())
    tok = AutoTokenizer.from_pretrained(model_dir_for(a.source))
    values, ids = first.topk(a.k)
    rows = [{"token_id": int(i), "token": tok.decode([int(i)]), "logit": round(float(v), 4)} for v, i in zip(values, ids)]
    report = {"source": a.source, "sample": a.sample, "golden": f"$MEDGEMMA2_DATA/goldens/{a.source}/{d.name}",
              "prompt_len": meta["prompt_len"], "answer": meta["answer"], "top": rows,
              "spread_logit": round(float(values[0] - values[-1]), 4)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
