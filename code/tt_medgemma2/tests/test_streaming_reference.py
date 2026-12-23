import torch

from tt_medgemma2.reference.stages import StageRecorder, stage_names
from tt_medgemma2.reference.streaming import build


def _official(path):
    from transformers import Gemma4ForConditionalGeneration

    return Gemma4ForConditionalGeneration.from_pretrained(path, dtype=torch.float32, attn_implementation="eager").eval()


def test_streaming_prefill_matches_official_loader_bit_for_bit(tiny_checkpoint, tiny_inputs):
    stream = build(tiny_checkpoint)
    with torch.no_grad():
        got = stream.model(**tiny_inputs).logits
        want = _official(tiny_checkpoint)(**tiny_inputs).logits
    assert torch.equal(got, want), f"max abs diff {(got - want).abs().max().item()}"
    assert stream.stats.layer_loads == len(stream.layers)


def test_layers_hold_no_weights_between_forwards(tiny_checkpoint, tiny_inputs):
    stream = build(tiny_checkpoint)
    with torch.no_grad():
        stream.model(**tiny_inputs)
    for layer in stream.layers:
        assert all(p.device.type == "meta" for p in layer.parameters())
    resident = [n for n, p in stream.model.named_parameters() if ".language_model.layers." not in n]
    assert resident and all(p.device.type == "cpu" for n, p in stream.model.named_parameters() if n in resident)


def test_streaming_greedy_decode_matches_official(tiny_checkpoint, tiny_inputs):
    stream = build(tiny_checkpoint)
    kw = dict(max_new_tokens=5, do_sample=False, return_dict_in_generate=True, output_logits=True)
    with torch.no_grad():
        got = stream.model.generate(**tiny_inputs, **kw)
        want = _official(tiny_checkpoint).generate(**tiny_inputs, **kw)
    assert torch.equal(got.sequences, want.sequences)
    for a, b in zip(got.logits, want.logits):
        assert torch.equal(a, b)


def test_recorder_captures_every_named_stage_once(tiny_checkpoint, tiny_inputs, tiny_config):
    stream = build(tiny_checkpoint)
    with torch.no_grad(), StageRecorder(stream.model) as rec:
        out = stream.model.generate(**tiny_inputs, max_new_tokens=3, do_sample=False)
    t, v = tiny_config.text_config, tiny_config.vision_config
    assert sorted(rec.stages) == sorted(stage_names(v.num_hidden_layers, t.num_hidden_layers, with_vision=True))
    seq = tiny_inputs["input_ids"].shape[1]
    assert rec.stages["logits"].shape == (1, 1, t.vocab_size)  # generate() keeps only the last position
    assert torch.equal(rec.stages["logits"][:, -1], rec.step_logits[0])
    assert rec.stages[f"text.{t.num_hidden_layers - 1}.out"].shape == (1, seq, t.hidden_size)
    assert rec.stages["text.0.router.top_k_index"].shape == (seq, t.top_k_experts)
    assert rec.stages["vision.soft_tokens"].shape[-1] == t.hidden_size
    assert len(rec.step_logits) == 3
    assert torch.equal(rec.step_logits[0].argmax(-1), out[0, seq:seq + 1])


def test_image_tokens_attend_bidirectionally(tiny_checkpoint, tiny_inputs):
    """Gemma-4 'vision' bidirectional mask: an image token sees later image tokens only when mm_token_type_ids is
    passed. The device port must reproduce this, so the golden must carry mm_token_type_ids."""
    stream = build(tiny_checkpoint)
    no_mm = {k: v for k, v in tiny_inputs.items() if k != "mm_token_type_ids"}
    with torch.no_grad():
        with_mm = stream.model(**tiny_inputs).logits
        without = stream.model(**no_mm).logits
    first_image = tiny_inputs["input_ids"][0].tolist().index(300)
    torch.testing.assert_close(with_mm[:, :first_image], without[:, :first_image], atol=1e-5, rtol=0)
    assert (with_mm[:, first_image] - without[:, first_image]).abs().max() > 0.1


def _odd_hidden_checkpoint(tmp_path_factory):
    """The tiny checkpoint with a text hidden size of 72: sqrt(72) = 8.4853 is not a bfloat16 value (it rounds to 8.5),
    as sqrt(2816) = 53.066 of the 26B-A4B rounds to 53.0. The shipped config says dtype bfloat16, as the real one does."""
    from tt_medgemma2.tests import conftest
    from transformers import Gemma4Config

    d = conftest.tiny_config_dict()
    d["text_config"]["hidden_size"] = 72
    config = Gemma4Config(**d)
    assert config.dtype == torch.bfloat16
    return config, conftest.tiny_checkpoint.__wrapped__(tmp_path_factory, config), conftest.tiny_inputs.__wrapped__(config)


def test_fp32_build_keeps_non_persistent_buffers_in_fp32(tmp_path_factory):
    """The non-persistent buffers (embed_scale, rotary inv_freq) are not in the checkpoint, so load_state_dict never
    replaces them: build(float32) must make them as from_pretrained(dtype=float32) does, not in the config's bf16."""
    _, path, inputs = _odd_hidden_checkpoint(tmp_path_factory)
    stream, official = build(path), _official(path)
    ours = dict(stream.model.named_buffers())
    for name, want in official.named_buffers():
        if ".language_model.layers." in name:
            continue   # persistent layer buffers come from the checkpoint at each layer's forward
        got = ours[name]
        assert got.dtype == want.dtype and torch.equal(got, want), f"{name}: {got.dtype} {got} vs {want.dtype} {want}"
    scale = stream.model.model.language_model.embed_tokens.embed_scale
    assert scale.dtype == torch.float32 and scale.item() == torch.tensor(72 ** 0.5).item()
    with torch.no_grad():
        got = stream.model(**inputs).logits
        want = official(**inputs).logits
    assert torch.equal(got, want), f"max abs diff {(got - want).abs().max().item()}"


def test_bf16_build_unchanged_by_the_fp32_fix(tmp_path_factory):
    """build(bfloat16) still makes its buffers from the shipped (bf16) config, so ref_bf16 is the computation it was."""
    _, path, _ = _odd_hidden_checkpoint(tmp_path_factory)
    stream = build(path, torch.bfloat16)
    assert stream.model.model.language_model.embed_tokens.embed_scale.dtype == torch.bfloat16
    assert stream.model.model.language_model.embed_tokens.embed_scale.item() == 8.5
