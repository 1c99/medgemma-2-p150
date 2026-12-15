import math

import torch

from tt_medgemma2.memory_plan import (
    PROFILES, Group, Placement, Runtime, first_fit, inventory, kv_bytes, load_config, load_tensors, plan,
)

MEDGEMMA2_PARAMS = 25_805_936_206  # HF API safetensors.parameters.BF16 for google/medgemma-2-26B-A4B-it


def test_public_tensor_list_has_medgemma2_parameter_count():
    inv = inventory(load_tensors(), load_config())
    assert inv.total_params == MEDGEMMA2_PARAMS
    assert inv.params[Group.EXPERTS] == 30 * 128 * (2 * 704 * 2816 + 2816 * 704)
    assert inv.params[Group.LM_HEAD] == inv.params[Group.EMBED] == 262144 * 2816


def test_global_layers_have_no_v_proj_and_wider_heads():
    tensors, config = load_tensors(), load_config()
    globals_ = [i for i, t in enumerate(config["text_config"]["layer_types"]) if t == "full_attention"]
    assert globals_ == [5, 11, 17, 23, 29]
    for i in globals_:
        assert f"model.language_model.layers.{i}.self_attn.v_proj.weight" not in tensors
        assert tensors[f"model.language_model.layers.{i}.self_attn.k_proj.weight"] == [2 * 512, 2816]


def test_tensor_names_and_shapes_match_official_module_tree():
    """Every checkpoint tensor maps to a parameter or persistent buffer of the official class with the same shape."""
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration

    from tt_medgemma2.reference.streaming import params_on_meta

    with params_on_meta():
        model = Gemma4ForConditionalGeneration(Gemma4Config(**load_config()))
    shapes = {k: list(v.shape) for k, v in model.state_dict().items()}
    tensors = load_tensors()
    assert {k: shapes.get(k) for k in tensors} == tensors
    assert set(shapes) - set(tensors) == {"lm_head.weight"}


def test_inventory_matches_official_numel_on_tiny_config(tiny_config):
    from transformers import Gemma4ForConditionalGeneration

    from tt_medgemma2.reference.streaming import params_on_meta
    from tt_medgemma2.tests.conftest import tiny_config_dict

    with params_on_meta():
        model = Gemma4ForConditionalGeneration(tiny_config)
    sd = {k: list(v.shape) for k, v in model.state_dict().items() if k != "lm_head.weight"}
    assert inventory(sd, tiny_config_dict()).total_params == sum(math.prod(s) for s in sd.values())


def test_first_fitting_profile_is_bfp8_with_headroom():
    config = load_config()
    inv = inventory(load_tensors(), config)
    plans = [plan(p, inv, config) for p in PROFILES]
    assert [p.profile.name for p in plans] == ["bf16", "bfp8", "bfp4-experts"]
    assert not plans[0].fits
    chosen = first_fit(plans)
    assert chosen.profile.name == "bfp8"
    assert 28e9 < chosen.weight_bytes < 28.5e9
    assert chosen.headroom > 4e9


def test_kv_cache_bounded_ring_vs_unbounded():
    config = load_config()
    bfp8 = PROFILES[1]
    bounded = kv_bytes(config, bfp8, Runtime(max_seq_len=8192))
    unbounded = kv_bytes(config, type(bfp8)(bfp8.name, bfp8.placement, bfp8.kv, False), Runtime(max_seq_len=8192))
    per_token_global = 5 * 2 * 2 * 512 * 2
    per_token_sliding = 25 * 2 * 8 * 256 * 2
    assert unbounded == 8192 * (per_token_global + per_token_sliding)
    assert bounded == 8192 * per_token_global + 1152 * per_token_sliding


def test_bfp_byte_sizes_are_tile_formats():
    from tt_medgemma2.memory_plan import BYTES_PER_ELEMENT

    assert BYTES_PER_ELEMENT[Placement.BFP8] * 1024 == 1088
    assert BYTES_PER_ELEMENT[Placement.BFP4] * 1024 == 576
    assert torch.finfo(torch.bfloat16).bits // 8 == BYTES_PER_ELEMENT[Placement.BF16]


def test_header_reader_lists_the_tiny_checkpoint(tiny_checkpoint, tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "scripts" / "snapshot_tensor_shapes.py"
    out = tmp_path / "tiny.tensors.json"
    subprocess.run([sys.executable, str(script), "--local", str(tiny_checkpoint), "--out", str(out)], check=True)
    listed = {k: v["shape"] for k, v in json.loads(out.read_text()).items()}
    from safetensors import safe_open

    want = {}
    for shard in tiny_checkpoint.glob("*.safetensors"):
        with safe_open(shard, "pt") as f:
            want |= {k: list(f.get_slice(k).get_shape()) for k in f.keys()}
    assert listed == want and len(listed) > 50
