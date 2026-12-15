"""profile_summary.weight_bytes: a sparse matmul streams K x N for each active expert, counted from its nnz, or in
indexed mode from its ids operand, never from all the experts of the weight tensor."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "profile_summary.py"
spec = importlib.util.spec_from_file_location("profile_summary", SCRIPT)
profile_summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile_summary)


def row(attrs, ids=None):
    r = {"OP CODE": "SparseMatmulDeviceOperation", "INPUT_1_W_PAD[LOGICAL]": "1[1]",
         "INPUT_1_Z_PAD[LOGICAL]": "128[128]", "INPUT_1_Y_PAD[LOGICAL]": "704[704]",
         "INPUT_1_X_PAD[LOGICAL]": "2816[2816]", "INPUT_1_DATATYPE": "BFLOAT8_B", "ATTRIBUTES": attrs}
    if ids is not None:
        r["INPUT_3_X_PAD[LOGICAL]"] = f"{ids}[{ids}]"
    return r


PER_EXPERT = 704 * 2816 * 1088 / 1024


def test_nnz_counts_the_active_experts():
    assert profile_summary.weight_bytes(row("{'nnz': '8'; 'use_indices': 'false'}")) == 8 * PER_EXPERT


def test_indexed_mode_counts_the_ids():
    assert profile_summary.weight_bytes(row("{'nnz': 'std::nullopt'; 'use_indices': 'true'}", ids=8)) == 8 * PER_EXPERT
