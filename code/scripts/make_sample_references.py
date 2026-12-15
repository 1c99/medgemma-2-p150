"""Write code/tt_medgemma2/samples/<sample>.<source>.reference.json: the /predict body the cpu_fp32 backend gives for each
sample request, taken from its fp32 golden (the same layer-streamed reference generate), timings removed.

  python code/scripts/make_sample_references.py --source medgemma2

The server smoke test picks the file whose `weights` are the served ones.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_medgemma2 import SOURCES  # noqa: E402
from tt_medgemma2.api import MedGemma2  # noqa: E402
from run_text_stages import DATA  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[1] / "tt_medgemma2" / "samples"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=sorted(SOURCES), required=True)
    a = ap.parse_args()
    src = SOURCES[a.source]
    snap = json.loads((DATA / "hf" / a.source / "snapshot.json").read_text())
    eos = json.loads((DATA / "hf" / a.source / snap["revision"] / "generation_config.json").read_text())["eos_token_id"]
    for req in sorted(SAMPLES.glob("*.request.json")):
        name = req.name.removesuffix(".request.json")
        meta = json.loads((DATA / "goldens" / a.source / f"{name}.float32" / "golden.json").read_text())
        ids = meta["sequence"][meta["prompt_len"]:]
        body = {"model": MedGemma2.MODEL_NAME, "weights": f"{src.repo}@{snap['revision']}", "backend": "cpu_fp32",
                "profile": MedGemma2.DEFAULT_PROFILE, "text": meta["answer"].strip(), "token_ids": ids,
                "finish_reason": "stop" if ids and ids[-1] in eos else "length",
                "usage": {"prompt_tokens": meta["prompt_len"], "completion_tokens": len(ids),
                          "total_tokens": meta["prompt_len"] + len(ids)}}
        (SAMPLES / f"{name}.{a.source}.reference.json").write_text(json.dumps(body, indent=1) + "\n")
        print(name, len(ids), body["finish_reason"])


if __name__ == "__main__":
    main()
