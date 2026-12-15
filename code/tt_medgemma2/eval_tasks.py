"""Medical eval items and scoring: VQA-RAD (greedy short answer) and MedQA 4-option (answer letter after a forced
prefix), on the frozen splits of the medgemma-4b port (`eval/splits.json`, seed 20261021, 100 rows per split).

Prompts follow the medgemma-4b port with one change: the image goes before the text, as the MedGemma 2 model card
recommends. The MedQA user template and answer prefix are from Google-Health/medgemma
notebooks/evaluate_on_medqa.ipynb (Copyright 2026 Google LLC, Apache-2.0). The VQA-RAD answer instruction is a port
choice (the MedGemma VQA-RAD eval prompt is not published), kept fixed so the CPU and p150 runs compare.

Pure functions over strings and dicts; the backends live in code/scripts/eval.py.
"""

from __future__ import annotations

import re
import string
from collections import Counter

IMAGE_SYSTEM = "You are an expert radiologist."
TEXT_SYSTEM = "You are a helpful medical assistant."
VQA_SUFFIX = "Answer with a single word or short phrase."
MEDQA_TEMPLATE = """Answer the given question. Think step by step.
You can directly provide the answer (A single letter), without further additions. E.g. "Final Answer: (A)".
Question: {question}
{options}
"""
MEDQA_LETTERS = "ABCD"
MEDQA_ANSWER_PREFIX = "Final Answer: ("

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def _sys(text: str) -> dict:
    return {"role": "system", "content": [{"type": "text", "text": text}]}


def vqa_messages(image, question: str) -> list[dict]:
    return [_sys(IMAGE_SYSTEM), {"role": "user", "content": [{"type": "image", "image": image},
                                                             {"type": "text", "text": f"{question}\n{VQA_SUFFIX}"}]}]


def medqa_messages(question: str, options: dict[str, str]) -> list[dict]:
    opts = " ".join(f"({k}) {options[k]}" for k in MEDQA_LETTERS)
    text = MEDQA_TEMPLATE.format(question=question, options=opts)
    return [_sys(TEXT_SYSTEM), {"role": "user", "content": [{"type": "text", "text": text}]}]


def normalize_answer(text: str) -> str:
    text = text.lower().translate(_PUNCT)
    return " ".join(_ARTICLES.sub(" ", text).split())


def is_closed(answer: str) -> bool:
    return normalize_answer(answer) in ("yes", "no")


def closed_prediction(text: str) -> str | None:
    words = normalize_answer(text).split()
    return words[0] if words and words[0] in ("yes", "no") else None


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or common == 0:
        return float(p == g)
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def score_vqa(item: dict) -> dict:
    """Adds the task score of one VQA-RAD item {gold, pred}: closed accuracy or open exact match and token F1."""
    if is_closed(item["gold"]):
        return {**item, "kind": "closed",
                "correct": float(closed_prediction(item["pred"]) == normalize_answer(item["gold"]))}
    return {**item, "kind": "open", "em": float(normalize_answer(item["pred"]) == normalize_answer(item["gold"])),
            "f1": token_f1(item["pred"], item["gold"])}


def agreement(task: str, ref: list[dict], dev: list[dict]) -> dict:
    """Device vs reference over the rows both ran: same answer (MedQA letter; VQA-RAD normalized answer text), same
    greedy tokens (VQA-RAD), and each side's task score on those rows."""
    r, d = {x["row"]: x for x in ref}, {x["row"]: x for x in dev}
    rows = sorted(set(r) & set(d))
    out = {"n": len(rows)}
    if not rows:
        return out
    if task == "medqa":
        out["answer_agreement"] = sum(r[k]["pred"] == d[k]["pred"] for k in rows) / len(rows)
        out["accuracy_reference"] = sum(r[k]["pred"] == r[k]["gold"] for k in rows) / len(rows)
        out["accuracy_device"] = sum(d[k]["pred"] == d[k]["gold"] for k in rows) / len(rows)
        return out
    out["answer_agreement"] = sum(normalize_answer(r[k]["pred"]) == normalize_answer(d[k]["pred"])
                                  for k in rows) / len(rows)
    out["token_agreement"] = sum(r[k]["token_ids"] == d[k]["token_ids"] for k in rows) / len(rows)
    closed = [k for k in rows if is_closed(r[k]["gold"])]
    out["n_closed"] = len(closed)
    if closed:
        for side, items in (("reference", r), ("device", d)):
            out[f"closed_accuracy_{side}"] = sum(score_vqa(items[k])["correct"] for k in closed) / len(closed)
    opened = [k for k in rows if k not in closed]
    out["n_open"] = len(opened)
    if opened:
        for side, items in (("reference", r), ("device", d)):
            out[f"open_token_f1_{side}"] = sum(score_vqa(items[k])["f1"] for k in opened) / len(opened)
    return out
