from tt_medgemma2.eval_tasks import agreement, medqa_messages, score_vqa, vqa_messages


def test_vqa_prompt_puts_the_image_before_the_text():
    content = vqa_messages("IMG", "Is there a fracture?")[1]["content"]
    assert [p["type"] for p in content] == ["image", "text"]


def test_medqa_prompt_lists_the_four_options_in_order():
    text = medqa_messages("Q?", {"A": "a", "B": "b", "C": "c", "D": "d"})[1]["content"][0]["text"]
    assert "Question: Q?\n(A) a (B) b (C) c (D) d\n" in text


def test_vqa_scoring_closed_and_open():
    assert score_vqa({"gold": "Yes", "pred": "yes, there is"})["correct"] == 1.0
    assert score_vqa({"gold": "no", "pred": "Yes."})["correct"] == 0.0
    open_item = score_vqa({"gold": "left lung", "pred": "the left lung"})
    assert open_item["kind"] == "open" and open_item["em"] == 1.0 and open_item["f1"] == 1.0


def test_agreement_counts_only_rows_both_sides_ran():
    ref = [{"row": 1, "gold": "A", "pred": "A"}, {"row": 2, "gold": "B", "pred": "C"}, {"row": 3, "gold": "D", "pred": "D"}]
    dev = [{"row": 1, "gold": "A", "pred": "A"}, {"row": 2, "gold": "B", "pred": "B"}]
    assert agreement("medqa", ref, dev) == {"n": 2, "answer_agreement": 0.5, "accuracy_reference": 0.5,
                                            "accuracy_device": 1.0}


def test_vqa_agreement_separates_answer_text_from_tokens():
    ref = [{"row": 1, "gold": "yes", "pred": "Yes.", "token_ids": [1, 2]},
           {"row": 2, "gold": "liver", "pred": "Liver", "token_ids": [3]}]
    dev = [{"row": 1, "gold": "yes", "pred": "yes", "token_ids": [1]},
           {"row": 2, "gold": "liver", "pred": "Spleen", "token_ids": [4]}]
    out = agreement("vqa_rad", ref, dev)
    assert out["answer_agreement"] == 0.5 and out["token_agreement"] == 0.0
    assert out["closed_accuracy_reference"] == out["closed_accuracy_device"] == 1.0
    assert out["open_token_f1_reference"] == 1.0 and out["open_token_f1_device"] == 0.0
