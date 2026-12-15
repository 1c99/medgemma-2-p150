"""Freeze gates from green device reports, or check reports against the frozen gates.

  python code/scripts/gates.py freeze --gates code/tt_medgemma2/gates/gemma4.bfp8.json REPORT.json ...
  python code/scripts/gates.py check  --gates code/tt_medgemma2/gates/gemma4.bfp8.json REPORT.json ...

A report named <base>.<control>.json, with <control> one of the negative controls, is checked against the gates of
<base>.json and must FAIL at least one of them; every other report must pass all of its gates. Numbers under
"observed" (bounds that could not fail, tt_medgemma2/gates.py) are never checked.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_medgemma2.gates import check, freeze  # noqa: E402

CONTROLS = ("router_shift", "experts_next_layer", "causal_image", "zero_soft_tokens", "zero_pos")


def split(path: Path) -> tuple[str, str | None]:
    stem = path.name.removesuffix(".json")
    base, _, last = stem.rpartition(".")
    return (base, last) if last in CONTROLS else (stem, None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("freeze", "check"))
    ap.add_argument("--gates", type=Path, required=True)
    ap.add_argument("--meta", default="{}", help="JSON object stored with newly frozen gates")
    ap.add_argument("reports", type=Path, nargs="+")
    a = ap.parse_args()
    table = json.loads(a.gates.read_text()) if a.gates.is_file() else {"meta": {}, "reports": {}}
    table.setdefault("observed", {})
    if a.mode == "freeze":
        for path in a.reports:
            key, control = split(path)
            if control:
                raise SystemExit(f"{path.name}: a negative control never freezes gates")
            gates, observed = freeze(json.loads(path.read_text()), table["reports"].get(key),
                                     table["observed"].get(key))
            table["reports"][key] = gates
            if observed:
                table["observed"][key] = observed
        table["meta"] |= json.loads(a.meta)
        a.gates.parent.mkdir(parents=True, exist_ok=True)
        a.gates.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
        print(f"froze {sum(len(g) for g in table['reports'].values())} gates for {len(table['reports'])} reports")
        return 0
    bad = 0
    for path in a.reports:
        key, control = split(path)
        gates = table["reports"].get(key)
        if gates is None:
            print(f"NO GATES {path.name}")
            bad += 1
            continue
        fails = check(json.loads(path.read_text()), gates, require_all=control is None)
        if control:
            ok = bool(fails)
            print(f"{'TRIPS' if ok else 'DOES NOT TRIP'} {path.name}: {len(fails)} gates fail, e.g. {fails[:3]}")
        else:
            ok = not fails
            print(f"{'PASS' if ok else 'FAIL'} {path.name} ({len(gates)} gates){'' if ok else ': ' + '; '.join(fails)}")
        bad += not ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
