import json
import math
from pathlib import Path

import pytest

from tt_medgemma2.gates import VacuousGate, bound, check, freeze, observe, vacuous

TESTS = Path(__file__).parent


def _report(pcc=0.999, nrmse=0.02, overlap=0.97, prefix=3):
    rows = [{"stage": f"text.{i}.attn", "pcc": pcc, "nrmse": nrmse} for i in range(2)]
    rows.append({"stage": "text.1.router", "overlap": overlap, "weights_pcc": 0.98, "tokens_all_match": 0.7})
    rows.append({"stage": "logits", "pcc": pcc, "nrmse": nrmse, "top1": 1.0})
    return {"runs": {"chained": rows,
                     "decode": {"min_step_pcc": pcc, "step_top1": [1, 1], "step_near_tie": [1.0, 1.0],
                                "greedy_prefix_match": prefix}}}


def test_observe_takes_the_worst_layer_per_stage_kind():
    r = _report()
    r["runs"]["chained"][0]["pcc"] = 0.9
    seen = observe(r)
    assert seen["chained.attn.pcc"] == (0.9, "min")
    assert seen["chained.router.overlap"] == (0.97, "min")
    assert seen["decode.greedy_prefix_match"] == (3.0, "min")


def test_bounds_keep_margin_for_similarity_and_none_for_token_agreement():
    assert bound("chained.attn.pcc", 0.998, "min") == pytest.approx(0.997)
    assert bound("chained.attn.nrmse", 0.02, "max") == pytest.approx(0.03)
    assert bound("decode.greedy_prefix_match", 3, "min") == 3


def test_frozen_gates_pass_their_own_run_and_trip_on_a_worse_one():
    gates, _ = freeze(_report())
    assert check(_report(), gates) == []
    fails = check(_report(pcc=0.99, prefix=1), gates)
    assert any(f.startswith("chained.attn.pcc") for f in fails)
    assert any(f.startswith("decode.greedy_prefix_match") for f in fails)


def test_gates_are_never_refrozen_and_nan_never_freezes():
    gates, _ = freeze(_report())
    with pytest.raises(ValueError):
        freeze(_report(), gates)
    with pytest.raises(ValueError):
        freeze(_report(pcc=math.nan))


def test_a_missing_number_fails_unless_the_report_is_a_partial_control():
    gates, _ = freeze(_report())
    partial = {"runs": {"decode": _report()["runs"]["decode"]}}
    assert check(partial, gates)
    assert check(partial, gates, require_all=False) == []


def test_a_bound_that_cannot_fail_is_refused():
    with pytest.raises(VacuousGate):
        bound("decode.step_top1_all", 0.0, "min")
    with pytest.raises(VacuousGate):
        bound("chained.mlp.nrmse", 0.8, "max")
    assert bound("chained.mlp.nrmse", 0.6, "max") == pytest.approx(0.9)
    assert bound("trace.mismatched_steps", 0, "max") == 0


def test_freeze_records_a_number_that_cannot_gate_as_observed_only():
    r = _report(prefix=0, nrmse=0.7)
    gates, observed = freeze(r)
    assert "decode.greedy_prefix_match" not in gates and observed["decode.greedy_prefix_match"]["observed"] == 0
    assert "chained.attn.nrmse" in observed and "chained.attn.pcc" in gates
    with pytest.raises(ValueError, match="already"):
        freeze(r, gates, observed)
    assert check(r, gates) == []


def _frozen_rows():
    pcc = json.loads((TESTS / "test_pcc_device.gates.json").read_text())
    for report, gates in pcc["reports"].items():
        for name, g in gates.items():
            yield f"{report}/{name}", name, g["bound"], g["direction"]
    for key, g in json.loads((TESTS / "test_e2e_device.gates.json").read_text())["gates"].items():
        yield key, g["metric"], g["threshold"], g["direction"]


def test_no_frozen_gate_can_pass_every_value():
    assert [k for k, name, b, d in _frozen_rows() if vacuous(name, b, d)] == []


def test_e2e_token_agreement_freezes_exactly():
    """The e2e prefix and near_tie rows freeze at their value, like the stage token-agreement gates; PCC keeps margin."""
    from tt_medgemma2.tests.test_e2e_device import freeze_rows, gate_prefix

    p = gate_prefix("medgemma2", "7b3cfd24a9", "fast")
    seen = {f"{p}gate.vqa_rad_test_0000_near_tie": (2 / 3, "min", "near_tie"),
            f"{p}gate.vqa_rad_test_0000_prefix": (1 / 3, "min", "prefix"),
            f"{p}gate.vqa_rad_test_0000_step_pcc": (0.98, "min", "step_pcc")}
    rows, observed = freeze_rows(seen, "t")
    assert rows[f"{p}gate.vqa_rad_test_0000_near_tie"]["threshold"] == 2 / 3
    assert rows[f"{p}gate.vqa_rad_test_0000_prefix"]["threshold"] == 1 / 3
    assert rows[f"{p}gate.vqa_rad_test_0000_step_pcc"]["threshold"] == 0.97
    assert not observed


def test_committed_e2e_rows_of_token_agreement_are_exact():
    table = json.loads((Path(__file__).with_name("test_e2e_device.gates.json")).read_text())
    loose = {k: r for k, r in table["gates"].items() if r["metric"] in ("prefix", "near_tie")
             and r["threshold"] != r["value_at_freeze"]}
    assert not loose
