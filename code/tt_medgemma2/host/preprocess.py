"""Host-side prompt encoding with the processor of the weights snapshot, shared by both backends."""

from __future__ import annotations

import json
from pathlib import Path

import torch


def encode(processor, messages: list[dict]) -> dict[str, torch.Tensor]:
    """input_ids, attention_mask and, with an image, pixel_values [1, patches, 768], image_position_ids and
    mm_token_type_ids, as the official chat template and image processor produce them."""
    batch = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                          return_tensors="pt")
    return {k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}


def stop_token_ids(model_dir: Path) -> list[int]:
    """The eos ids of the snapshot's generation_config.json (end of text, end of turn)."""
    eos = json.loads((Path(model_dir) / "generation_config.json").read_text())["eos_token_id"]
    return sorted({eos} if isinstance(eos, int) else set(eos))


def decode(processor, token_ids: list[int]) -> str:
    return processor.decode(token_ids, skip_special_tokens=True).strip()
