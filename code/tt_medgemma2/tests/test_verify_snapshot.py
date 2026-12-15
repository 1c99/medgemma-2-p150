import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from verify_snapshot import config_diff, tensor_digests  # noqa: E402


def test_config_diff_names_added_removed_and_changed_keys():
    want = {"a": 1, "b": {"c": 2, "d": 3}, "gone": 0}
    got = {"a": 1, "b": {"c": 5, "d": 3, "e": None}}
    assert config_diff(want, got) == [
        {"key": "b.c", "change": "changed", "expected": 2, "value": 5},
        {"key": "b.e", "change": "added", "value": None},
        {"key": "gone", "change": "removed", "expected": 0},
    ]


def test_tensor_digests_match_only_identical_bytes(tmp_path):
    x, y = torch.arange(6.0).reshape(2, 3), torch.ones(4)
    for d, yy in (("a", y), ("b", y), ("c", y * 2)):
        (tmp_path / d).mkdir()
        save_file({"x": x, "y": yy}, tmp_path / d / "model.safetensors")
    a, b, c = (tensor_digests(tmp_path / d) for d in "abc")
    assert a == b
    assert a["x"] == c["x"] and a["y"] != c["y"]
