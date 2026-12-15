import torch

from tt_medgemma2.reference.streaming import Checkpoint
from tt_medgemma2.tt.lazy_state import LazyStateDict, substate

LAYER = "model.language_model.layers.1."


def test_real_mode_serves_checkpoint_tensors_in_bf16(tiny_checkpoint):
    ckpt = Checkpoint(tiny_checkpoint)
    sd = LazyStateDict(ckpt)
    key = f"{LAYER}experts.gate_up_proj"
    got = sd[key]
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, ckpt.get(key, torch.bfloat16))
    assert set(sd) == set(ckpt.keys())


def test_substate_filters_by_prefix_without_loading_other_tensors(tiny_checkpoint, monkeypatch):
    ckpt = Checkpoint(tiny_checkpoint)
    loaded = []
    real_get = ckpt.get
    monkeypatch.setattr(ckpt, "get", lambda k, d: loaded.append(k) or real_get(k, d))
    layer = substate(LazyStateDict(ckpt), LAYER.rstrip("."))
    experts = substate(layer, "experts")
    assert sorted(experts) == ["down_proj", "gate_up_proj"]
    assert loaded == []
    experts["down_proj"]
    assert loaded == [f"{LAYER}experts.down_proj"]


def test_substate_on_a_plain_dict_keeps_upstream_behaviour():
    assert substate({"a.b": 1, "a.c": 2, "d": 3}, "a") == {"b": 1, "c": 2}


def test_placeholder_mode_serves_shapes_and_keeps_host_weights_real(tiny_checkpoint):
    ckpt = Checkpoint(tiny_checkpoint)
    sd = LazyStateDict(ckpt, placeholders=True)
    w = sd[f"{LAYER}experts.gate_up_proj"]
    assert w.shape == ckpt.get(f"{LAYER}experts.gate_up_proj", torch.bfloat16).shape
    for key in (f"{LAYER}layer_scalar", "model.language_model.embed_tokens.weight"):
        assert torch.equal(sd[key], ckpt.get(key, torch.bfloat16))
