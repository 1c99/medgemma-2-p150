"""Compare a downloaded snapshot with the phase-0 expected config and tensor list, and optionally with another
snapshot tensor by tensor.

  python code/scripts/verify_snapshot.py --snapshot <dir> --out report.json [--against <other snapshot dir>]

Writes the config differences (added, removed and changed keys), the tensor list differences (names, dtypes,
shapes), and with --against the names of tensors whose bytes are identical in both snapshots, grouped by module.
Nothing in the report comes from tensor values except that equality bit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from snapshot_tensor_shapes import local  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "tt_medgemma2" / "configs"
MODULES = ("model.vision_tower", "model.embed_vision", "model.language_model.embed_tokens", "model.language_model")


def config_diff(want: dict, got: dict, prefix: str = "") -> list[dict]:
    out = []
    for k in sorted(set(want) | set(got)):
        name = prefix + k
        if k not in got:
            out.append({"key": name, "change": "removed", "expected": want[k]})
        elif k not in want:
            out.append({"key": name, "change": "added", "value": got[k]})
        elif isinstance(want[k], dict) and isinstance(got[k], dict):
            out += config_diff(want[k], got[k], name + ".")
        elif want[k] != got[k]:
            out.append({"key": name, "change": "changed", "expected": want[k], "value": got[k]})
    return out


def tensors(snapshot: Path) -> dict:
    out: dict = {}
    for shard in sorted(snapshot.glob("*.safetensors")):
        out |= local(shard)
    return out


def tensor_digests(snapshot: Path) -> dict[str, str]:
    """name -> sha256 of the tensor's bytes, read with the shard header offsets."""
    import struct

    out = {}
    for shard in sorted(snapshot.glob("*.safetensors")):
        with shard.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            for name, v in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
                start, end = v["data_offsets"]
                f.seek(8 + n + start)
                h, left = hashlib.sha256(), end - start
                while left:
                    chunk = f.read(min(left, 64 << 20))
                    h.update(chunk)
                    left -= len(chunk)
                out[name] = h.hexdigest()
    return out


def module(name: str) -> str:
    return next((m for m in MODULES if name.startswith(m)), "other")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--expected", default="gemma4_26b_a4b_it", help="stem of the files under tt_medgemma2/configs")
    ap.add_argument("--against", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    want_cfg = json.loads((CONFIGS / f"{a.expected}.config.json").read_text())
    want_t = json.loads((CONFIGS / f"{a.expected}.tensors.json").read_text())
    got_t = tensors(a.snapshot)
    report = {
        "expected": a.expected,
        "config": config_diff(want_cfg, json.loads((a.snapshot / "config.json").read_text())),
        "tensors": {"expected": len(want_t), "found": len(got_t),
                    "missing": sorted(set(want_t) - set(got_t)), "extra": sorted(set(got_t) - set(want_t)),
                    "changed": {k: {"expected": want_t[k], "found": got_t[k]}
                                for k in sorted(set(want_t) & set(got_t)) if want_t[k] != got_t[k]}},
    }
    if a.against:
        mine, other = tensor_digests(a.snapshot), tensor_digests(a.against)
        same = [k for k in mine if other.get(k) == mine[k]]
        report["identical_to_against"] = {
            "count": len(same), "of": len(mine),
            "by_module": {m: {"identical": c, "total": Counter(module(k) for k in mine)[m]}
                          for m, c in sorted(Counter(module(k) for k in same).items())},
        }
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    t = report["tensors"]
    print(json.dumps({"config_differences": len(report["config"]), "missing": len(t["missing"]),
                      "extra": len(t["extra"]), "changed": len(t["changed"]),
                      **({"identical": report["identical_to_against"]} if a.against else {})}))


if __name__ == "__main__":
    main()
