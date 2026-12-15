"""Golden capture: greedy decode with per-stage prefill tensors, then a teacher-forced pass over prompt + answer."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import save_file

from .stages import StageRecorder
from .streaming import StreamingGemma4

SEQUENCE_KEYS = {"input_ids": None, "attention_mask": 1, "mm_token_type_ids": 0, "token_type_ids": 0}


@dataclass
class GoldenRun:
    prompt_len: int
    sequence: torch.Tensor  # [1, prompt_len + new]
    stages: dict[str, torch.Tensor]
    step_logits: torch.Tensor  # [new, vocab]
    teacher_forced_logits: torch.Tensor  # [1, prompt_len + new, vocab]
    seconds: dict[str, float]


def extend_inputs(inputs: dict[str, torch.Tensor], sequence: torch.Tensor) -> dict[str, torch.Tensor]:
    """Inputs for a teacher-forced forward over `sequence`: generated tokens are text, attended, not image."""
    out = dict(inputs)
    extra = sequence.shape[1] - inputs["input_ids"].shape[1]
    out["input_ids"] = sequence
    for key, fill in SEQUENCE_KEYS.items():
        if fill is not None and key in inputs:
            pad = torch.full((inputs[key].shape[0], extra), fill, dtype=inputs[key].dtype)
            out[key] = torch.cat([inputs[key], pad], dim=1)
    return out


@torch.no_grad()
def capture(stream: StreamingGemma4, inputs: dict[str, torch.Tensor], max_new_tokens: int) -> GoldenRun:
    t0 = time.perf_counter()
    with StageRecorder(stream.model) as rec:
        sequence = stream.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    t1 = time.perf_counter()
    tf_logits = stream.model(**extend_inputs(inputs, sequence)).logits
    t2 = time.perf_counter()
    return GoldenRun(inputs["input_ids"].shape[1], sequence, rec.stages, torch.cat(rec.step_logits),
                     tf_logits, {"generate": t1 - t0, "teacher_forced": t2 - t1})


def save(run: GoldenRun, inputs: dict[str, torch.Tensor], out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {f"stage/{k}": v.contiguous() for k, v in run.stages.items()}
    tensors |= {f"input/{k}": v.contiguous() for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    tensors |= {"sequence": run.sequence.contiguous(), "step_logits": run.step_logits.contiguous(),
                "teacher_forced_logits": run.teacher_forced_logits.contiguous()}
    save_file(tensors, out_dir / "golden.safetensors")
    meta = {**meta, "prompt_len": run.prompt_len, "new_tokens": run.sequence.shape[1] - run.prompt_len,
            "sequence": run.sequence[0].tolist(), "seconds": run.seconds, "stages": sorted(run.stages)}
    (out_dir / "golden.json").write_text(json.dumps(meta, indent=1))
