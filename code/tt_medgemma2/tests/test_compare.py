import math

import torch

from tt_medgemma2.compare import metric, near_tie_agreement, pcc, router_agreement, top1_agreement


def test_pcc_of_a_constant_side_is_nan_so_it_cannot_pass_a_gate():
    assert math.isnan(pcc(torch.ones(8), torch.arange(8.0)))
    assert pcc(torch.arange(8.0), 2 * torch.arange(8.0) + 1) > 0.999999


def test_metric_uses_the_golden_norm_and_reshapes_the_device_side():
    golden = torch.arange(6.0).reshape(1, 2, 3)
    m = metric("s", golden.reshape(1, 1, 2, 3) + 1, golden)
    assert abs(m.nrmse - math.sqrt(6) / golden.norm().item()) < 1e-6


def test_router_agreement_counts_set_overlap_and_compares_dense_weights():
    idx = torch.tensor([[0, 1], [2, 3]])
    w = torch.tensor([[0.6, 0.4], [0.5, 0.5]])
    dense = torch.zeros(2, 4)
    dense[0, 0], dense[0, 1], dense[1, 2], dense[1, 1] = 0.6, 0.4, 0.5, 0.5
    r = router_agreement(dense, idx, w)
    assert r["overlap"] == 0.75
    assert r["tokens_all_match"] == 0.5
    perfect = router_agreement(torch.zeros(2, 4).scatter(1, idx, w), idx, w)
    assert perfect["overlap"] == 1.0 and perfect["weights_pcc"] > 0.999999


def test_top1_agreement_over_positions():
    a = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 2.0]])
    b = torch.tensor([[0.0, 3.0], [0.0, 1.0], [0.0, 1.0]])
    assert abs(top1_agreement(a, b) - 2 / 3) < 1e-6


def test_near_tie_counts_a_runner_up_within_the_tie_but_not_a_distant_one():
    golden = torch.tensor([[5.0, 4.8, 1.0], [5.0, 4.8, 1.0]])
    got = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert near_tie_agreement(got, golden) == 0.5
    assert near_tie_agreement(golden, golden) == 1.0
