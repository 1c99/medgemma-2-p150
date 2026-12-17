"""The clean-room v2 adapter (code/scripts/cleanroom_v2_port.py): every row has a pre-registered v2 type, the rows are
those of test_e2e_device.py for both weight sources, and an output scored against itself sits at distance 0."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "scripts"))
port = pytest.importorskip("cleanroom_v2_port")
torch = pytest.importorskip("torch")


def test_every_gate_row_has_a_v2_type():
    for split in port.SPLITS:
        for metric in port.METRICS[split]:
            assert port.gates_v2.metric_type(metric) in ("similarity", "agreement")


def test_the_rows_are_those_of_test_e2e_device():
    table = json.loads((ROOT / "code" / "tt_medgemma2" / "tests" / "test_e2e_device.gates.json").read_text())
    frozen = {*table["gates"], *table.get("observed", {})}
    tag = {"medgemma2": "medgemma2@7b3cfd24", "gemma4": "gemma4@4d7ae498"}
    rows = {f"{tag[port.SOURCE_OF[s]]}:{'' if p == 'accurate' else p + ':'}{s.split('-')[0]}.{m}"
            for p in port.PROFILES for s in port.SPLITS for m in port.METRICS[s]}
    assert rows == frozen


def test_an_output_against_itself_is_at_distance_zero():
    g = torch.Generator().manual_seed(0)
    steps, tokens = torch.randn(5, 50, generator=g), [3, 1, 4, 1, 5]
    m = port.sample_metrics(steps, tokens, steps, tokens)
    for kind, v in m.items():
        assert port.gates_v2._DISTANCE[port.gates_v2.metric_type(kind)](v) == pytest.approx(0.0, abs=1e-12), kind


def test_bf16_col_major_rhs_keeps_dtypes_and_values_and_restores_the_ops():
    import torch.nn.functional as F

    g = torch.Generator().manual_seed(0)
    a = torch.randn(2, 3, 40, 24, generator=g).bfloat16()
    b = torch.randn(2, 3, 24, 16, generator=g).bfloat16()
    want = a.float() @ b.float()
    orig = (torch.matmul, torch.Tensor.__matmul__, F.grouped_mm)
    with port.bf16_col_major_rhs():
        for got in (torch.matmul(a, b), a @ b):
            assert got.dtype == torch.bfloat16
            assert torch.allclose(got.float(), want, rtol=1e-2, atol=1e-2)
        assert torch.equal(a.float() @ b.float(), want)
    assert (torch.matmul, torch.Tensor.__matmul__, F.grouped_mm) == orig
