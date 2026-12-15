from __future__ import annotations

import copy

import pytest
import torch

from tt_medgemma2.memory_plan import load_config

PATCH = 16
POOL = 3
SOFT_TOKENS = 4


def tiny_config_dict() -> dict:
    """The 26B-A4B config with every size shrunk and every structural switch kept (k_eq_v, MoE + dense MLP,
    proportional partial rope, sliding/full mix, vision 2D rope and pooling, softcap, tied embeddings)."""
    c = copy.deepcopy(load_config())
    t = c["text_config"]
    t.update(hidden_size=64, intermediate_size=48, moe_intermediate_size=32, num_experts=8, top_k_experts=2,
             num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=1, head_dim=16,
             global_head_dim=32, num_hidden_layers=4, sliding_window=8, vocab_size=320,
             vocab_size_per_layer_input=320,
             layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"])
    v = c["vision_config"]
    v.update(hidden_size=48, intermediate_size=64, num_attention_heads=2, num_key_value_heads=2, head_dim=24,
             global_head_dim=24, num_hidden_layers=2, position_embedding_size=64)
    c.update(image_token_id=300, boi_token_id=301, eoi_token_id=302, video_token_id=303, audio_token_id=304,
             boa_token_id=305, eoa_token_id=306, eoa_token_index=306, vision_soft_tokens_per_image=SOFT_TOKENS)
    return c


@pytest.fixture(scope="session")
def tiny_config():
    from transformers import Gemma4Config

    return Gemma4Config(**tiny_config_dict())


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory, tiny_config):
    """A random-weight Gemma4ForConditionalGeneration saved as sharded safetensors, like the real snapshot."""
    from transformers import Gemma4ForConditionalGeneration

    torch.manual_seed(0)
    model = Gemma4ForConditionalGeneration(tiny_config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("router.per_expert_scale", "router.scale")) or "layernorm" in name or "norm.weight" in name:
                p.uniform_(0.5, 1.5)
            else:
                p.normal_(0.0, 0.08)
        for layer in model.model.language_model.layers:
            layer.layer_scalar.fill_(0.9)
        model.model.vision_tower.std_bias.normal_(0.0, 0.1)
        model.model.vision_tower.std_scale.uniform_(0.5, 1.5)
    path = tmp_path_factory.mktemp("tiny-gemma4")
    model.save_pretrained(path, max_shard_size="200KB")
    return path


@pytest.fixture(scope="session")
def tiny_inputs(tiny_config):
    """One image (6x6 patches pooled 3x3 to 4 soft tokens) inside a short text prompt, as the processor lays it out."""
    side = 2 * POOL
    xs, ys = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="xy")
    positions = torch.stack([xs.flatten(), ys.flatten()], dim=-1)[None]
    g = torch.Generator().manual_seed(1)
    pixel_values = torch.rand(1, side * side, 3 * PATCH * PATCH, generator=g)
    c = tiny_config
    ids = [2, 10, 11, c.boi_token_id, *[c.image_token_id] * SOFT_TOKENS, c.eoi_token_id, 12, 13, 14, 15, 16, 17]
    input_ids = torch.tensor([ids])
    mm = torch.tensor([[1 if t == c.image_token_id else 0 for t in ids]])
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "pixel_values": pixel_values,
            "image_position_ids": positions, "mm_token_type_ids": mm}
