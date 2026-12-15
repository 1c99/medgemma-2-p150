import json

import torch
from safetensors.torch import load_file

from tt_medgemma2.reference.goldens import capture, extend_inputs, save
from tt_medgemma2.reference.streaming import build


def test_teacher_forced_pass_reproduces_greedy_decode(tiny_checkpoint, tiny_inputs):
    run = capture(build(tiny_checkpoint), tiny_inputs, max_new_tokens=4)
    p = run.prompt_len
    assert run.sequence.shape[1] == p + 4
    tf = run.teacher_forced_logits[0]
    assert torch.equal(tf[p - 1:-1].argmax(-1), run.sequence[0, p:])
    torch.testing.assert_close(tf[p - 1:-1], run.step_logits, atol=1e-4, rtol=0)


def test_extend_inputs_marks_generated_tokens_as_attended_text(tiny_inputs):
    seq = torch.cat([tiny_inputs["input_ids"], torch.tensor([[20, 21]])], dim=1)
    ext = extend_inputs(tiny_inputs, seq)
    assert ext["attention_mask"][0, -2:].tolist() == [1, 1]
    assert ext["mm_token_type_ids"][0, -2:].tolist() == [0, 0]
    assert torch.equal(ext["pixel_values"], tiny_inputs["pixel_values"])


def test_saved_golden_round_trips(tmp_path, tiny_checkpoint, tiny_inputs):
    run = capture(build(tiny_checkpoint), tiny_inputs, max_new_tokens=2)
    save(run, tiny_inputs, tmp_path, {"model": "tiny"})
    t = load_file(tmp_path / "golden.safetensors")
    meta = json.loads((tmp_path / "golden.json").read_text())
    assert torch.equal(t["sequence"], run.sequence)
    assert torch.equal(t["stage/text.3.out"], run.stages["text.3.out"])
    assert meta["new_tokens"] == 2 and meta["model"] == "tiny" and "text.0.router.top_k_index" in meta["stages"]
