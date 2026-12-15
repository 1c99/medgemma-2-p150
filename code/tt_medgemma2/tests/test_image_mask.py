import torch

from tt_medgemma2.image_mask import allowed


def _hf_masks(config, mm, n):
    from transformers.masking_utils import create_masks_for_generate
    from transformers.models.gemma4.modeling_gemma4 import get_block_sequence_ids_for_mask

    text = config.get_text_config()
    text._attn_implementation = "eager"
    embeds = torch.zeros(1, n, text.hidden_size)
    masks = create_masks_for_generate(config=text, inputs_embeds=embeds, attention_mask=torch.ones(1, n, dtype=torch.long),
                                      past_key_values=None, position_ids=torch.arange(n)[None],
                                      block_sequence_ids=get_block_sequence_ids_for_mask(mm, embeds.device))
    return {k: (v[0, 0] == 0) if v.dtype != torch.bool else v[0, 0] for k, v in masks.items()}


def test_mask_matches_the_official_full_and_sliding_masks(tiny_config, tiny_inputs):
    mm = tiny_inputs["mm_token_type_ids"]
    n = mm.shape[1]
    hf = _hf_masks(tiny_config, mm, n)
    window = tiny_config.get_text_config().sliding_window
    assert torch.equal(allowed(mm, None, n), hf["full_attention"])
    assert torch.equal(allowed(mm, window, n), hf["sliding_attention"])


def test_image_tokens_see_later_tokens_of_their_own_block_only():
    mm = torch.tensor([0, 1, 1, 0, 1, 1, 0])
    a = allowed(mm, None, 8)
    assert a[1, 2] and a[4, 5] and not a[1, 4] and not a[0, 1] and not a[3, 4]
    assert a[7, 6] and not a[6, 7]
