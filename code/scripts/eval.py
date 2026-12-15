"""Medical eval on the frozen splits: VQA-RAD and MedQA, on the p150 (`tt`) or the fp32 CPU reference (`cpu_fp32`).

  python code/scripts/eval.py run --backend cpu_fp32 --source medgemma2 --task medqa --split gate --out DIR
  python code/scripts/eval.py run --backend tt --profile bfp8 --source medgemma2 --task vqa_rad --split gate --out DIR
  python code/scripts/eval.py compare --reference DIR/cpu_fp32.medqa.gate.jsonl --device DIR/tt-bfp8.medqa.gate.jsonl

Each finished item is appended to <out>/<backend>.<task>.<split>.jsonl, and a rerun skips the rows already there,
so a long CPU run can be split into --limit chunks that each release ~/.ram.lock. VQA-RAD decodes greedily up to
--max-new-tokens (default 8) or an eos id. MedQA takes the argmax over the four letter logits after the forced
prefix `Final Answer: (` (one prefill per item). Datasets: the parquet files of the medgemma-4b port under
$MEDGEMMA2_EVAL_DATA (default ~/data/medgemma-4b-p150).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_medgemma2.eval_tasks import (MEDQA_ANSWER_PREFIX, MEDQA_LETTERS, agreement, medqa_messages,  # noqa: E402
                                     vqa_messages)
from tt_medgemma2.host_kernels import pin  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EVAL_DATA = Path(os.environ.get("MEDGEMMA2_EVAL_DATA", Path.home() / "data" / "medgemma-4b-p150"))
PARQUET = {"vqa_rad": "vqa-rad/data/test-00000-of-00001-e5bc3d208bb4deeb.parquet",
           "medqa": "medqa/data/test-00000-of-00001.parquet"}


def letter_ids(processor) -> list[int]:
    ids = [processor.tokenizer.encode(c, add_special_tokens=False) for c in MEDQA_LETTERS]
    if not all(len(x) == 1 for x in ids):
        raise ValueError(f"option letters must be single tokens: {ids}")
    return [x[0] for x in ids]


def medqa_batch(processor, messages) -> dict:
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return dict(processor.tokenizer(text + MEDQA_ANSWER_PREFIX, add_special_tokens=False, return_tensors="pt"))


class CpuBackend:
    def __init__(self, model_dir: Path, stops: list[int]):
        import torch

        from tt_medgemma2.reference.streaming import build

        self.stream, self.stops = build(model_dir, torch.float32), stops

    def generate(self, batch: dict, n: int) -> list[int]:
        import torch

        with torch.inference_mode():
            out = self.stream.model.generate(**batch, max_new_tokens=n, do_sample=False, eos_token_id=self.stops)
        return out[0, batch["input_ids"].shape[1]:].tolist()

    def last_logits(self, batch: dict):
        import torch

        with torch.inference_mode():
            return self.stream.model(**batch).logits[0, -1].float()

    def close(self):
        pass


class TtBackend:
    def __init__(self, model_dir: Path, stops: list[int], profile: str, source: str):
        from tt_medgemma2.tt.session import TTSession

        cache = Path(os.environ.get("MEDGEMMA2_CACHE") or model_dir.parents[2] / "tt_cache" / source)
        self.session, self.stops = TTSession(profile, model_dir, cache, source=source), set(stops)

    def generate(self, batch: dict, n: int) -> list[int]:
        return self.session.generate(batch, n, self.stops).tokens

    def last_logits(self, batch: dict):
        from tt_medgemma2.tt.engine import Request

        e, r = self.session.engine, Request.from_batch(batch)
        features = e.image_features(r) if r.has_image else None
        return e.prefill(e.to_device(e.host_embeds(r.input_ids, features)), r.input_ids.shape[0],
                         r.mm_token_type_ids)[-1]

    def close(self):
        self.session.close()


def run(a) -> None:
    import pandas as pd
    from PIL import Image
    from transformers import AutoProcessor

    from tt_medgemma2.host.preprocess import decode, encode, stop_token_ids
    from tt_medgemma2.tt.model import model_dir_for

    rows = json.loads((ROOT / "eval" / "splits.json").read_text())[a.task][a.split]
    name = "cpu_fp32" if a.backend == "cpu_fp32" else f"tt-{a.profile}"
    out = a.out / f"{name}.{a.task}.{a.split}.jsonl"
    done = {json.loads(line)["row"] for line in out.read_text().splitlines()} if out.is_file() else set()
    todo = [r for r in rows if r not in done][: a.limit or None]
    if not todo:
        print(f"{out.name}: all {len(rows)} rows done")
        return
    model_dir = model_dir_for(a.source)
    processor = AutoProcessor.from_pretrained(model_dir)
    stops = stop_token_ids(model_dir)
    backend = CpuBackend(model_dir, stops) if a.backend == "cpu_fp32" else TtBackend(model_dir, stops, a.profile,
                                                                                     a.source)
    table = pd.read_parquet(EVAL_DATA / PARQUET[a.task])
    letters = letter_ids(processor) if a.task == "medqa" else None
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        for row in todo:
            r, t = table.iloc[row], time.perf_counter()
            if a.task == "vqa_rad":
                image = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
                batch = encode(processor, vqa_messages(image, r["question"]))
                ids = backend.generate(batch, a.max_new_tokens)
                item = {"row": row, "gold": r["answer"], "pred": decode(processor, ids), "token_ids": ids,
                        "prompt_tokens": int(batch["input_ids"].shape[1])}
            else:
                d = r["data"]
                batch = medqa_batch(processor, medqa_messages(d["Question"], {k: d["Options"][k] for k in MEDQA_LETTERS}))
                logits = backend.last_logits(batch)[letters]
                item = {"row": row, "gold": d["Correct Option"], "pred": MEDQA_LETTERS[int(logits.argmax())],
                        "letter_logits": logits.tolist(), "prompt_tokens": int(batch["input_ids"].shape[1])}
            item["s"] = round(time.perf_counter() - t, 3)
            with out.open("a") as f:
                f.write(json.dumps(item) + "\n")
            print(json.dumps({k: item[k] for k in ("row", "gold", "pred", "s")}), flush=True)
    finally:
        backend.close()


def compare(a) -> None:
    def load(p: Path) -> list[dict]:
        return [json.loads(line) for line in p.read_text().splitlines()]

    task = a.reference.name.split(".")[1]
    result = {"reference": a.reference.name, "device": a.device.name, "task": task,
              **agreement(task, load(a.reference), load(a.device))}
    text = json.dumps(result, indent=1)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    r.add_argument("--backend", choices=("tt", "cpu_fp32"), required=True)
    r.add_argument("--profile", default="bfp8", help="tt only: a precision row of tt/model.py PROFILES")
    r.add_argument("--source", default="medgemma2")
    r.add_argument("--task", choices=sorted(PARQUET), required=True)
    r.add_argument("--split", choices=("gate", "heldout"), default="gate")
    r.add_argument("--limit", type=int, default=0, help="at most this many new rows in this run")
    r.add_argument("--max-new-tokens", type=int, default=8)
    r.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--reference", type=Path, required=True)
    c.add_argument("--device", type=Path, required=True)
    c.add_argument("--out", type=Path)
    a = ap.parse_args()
    pin()
    run(a) if a.mode == "run" else compare(a)


if __name__ == "__main__":
    main()
