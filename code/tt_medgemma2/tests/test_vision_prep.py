import torch

from tt_medgemma2.reference.streaming import Checkpoint
from tt_medgemma2.vision_prep import VisionShape, emulate, pool_matrix, rotate_matrix


def _official(path):
    from transformers import Gemma4ForConditionalGeneration

    return Gemma4ForConditionalGeneration.from_pretrained(path, dtype=torch.float32, attn_implementation="eager").eval()


def test_rotate_matrix_is_rotate_half_per_axis():
    x = torch.randn(3, 24)
    want = torch.cat([torch.cat([-p[..., 6:], p[..., :6]], -1) for p in x.split(12, -1)], -1)
    got = (torch.nn.functional.pad(x, (0, 8)) @ rotate_matrix(24, 32))
    assert torch.equal(got[:, :24], want) and not got[:, 24:].any()


def test_pool_matrix_rows_average_k_by_k_blocks():
    xs, ys = torch.meshgrid(torch.arange(6), torch.arange(6), indexing="xy")
    pm = pool_matrix(torch.stack([xs.flatten(), ys.flatten()], -1), 3, 4)
    assert torch.allclose(pm.sum(1), torch.ones(4)) and int((pm > 0).sum()) == 36


def test_emulated_device_dataflow_matches_the_official_vision_tower(tiny_checkpoint, tiny_inputs):
    model = _official(tiny_checkpoint)
    with torch.no_grad():
        want = model.model.get_image_features(tiny_inputs["pixel_values"], tiny_inputs["image_position_ids"],
                                              return_dict=True).pooler_output
    ckpt = Checkpoint(tiny_checkpoint)
    shape = VisionShape.from_config(model.config.vision_config)
    got = emulate(lambda k: ckpt.get(k, torch.float32), shape, tiny_inputs["pixel_values"][0],
                  tiny_inputs["image_position_ids"][0])
    want = want.reshape(got.shape)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), (got - want).abs().max()
