"""Corrected-reference re-score (docs/V2_REFERENCE_FIX_PREREG.md): cleanroom_v2.py refs and score, unchanged, with
the paths redirected so nothing of the first result or its references is touched.

    python code/scripts/cleanroom_v2_reffix.py refs     # canonical CPU environment, under ~/.ram.lock
    python code/scripts/cleanroom_v2_reffix.py score    # light: re-scores the saved device outputs

refs: ref_fp32 and ref_bf16 of the same four splits and samples, with the fixed streaming.build, into
eval/cache/v2-reffix/ (git-ignored), and their manifest into the evidence folder below.
score: for each saved device-output set (DEVICE_SETS), check its files against the sha256 its original results file
recorded, check that the regenerated ref_fp32 answer tokens equal the original ones, and score with the unchanged
gates_v2 code into rescore.<set>.json beside a summary. Paths of the originals come from environment variables, so
the test PC's folders are not written into the repo.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cleanroom_v2 as c  # noqa: E402

port, refmanifest = c.port, c.refmanifest
ROOT = c.ROOT
LABEL = "corrected-reference re-score"
# REFFIX_CACHE / REFFIX_OUT / REFFIX_MANIFEST override the three for the self-check only (the original references
# scored through this script must give the original results, row for row).
NEW_CACHE = Path(os.environ.get("REFFIX_CACHE", ROOT / "eval" / "cache" / "v2-reffix"))
OUT = Path(os.environ.get("REFFIX_OUT", ROOT / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x" / "cleanroom-v2"
                          / "corrected-reference-2026-12-23"))
NEW_MANIFEST = Path(os.environ.get("REFFIX_MANIFEST", OUT / "reference_manifest.v2.json"))
ORIG_MANIFEST = ROOT / "eval" / "v2" / "reference_manifest.v2.json"
EVID = ROOT / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x" / "cleanroom-v2"
# set name -> (original results file, env var naming the folder of its device outputs, file pattern in that folder)
DEVICE_SETS = {
    "2026-12-17-first": (EVID / "results.json", "REFFIX_DEV_1217", "{split}.device.{profile}.safetensors"),
    "2026-12-18-fix": (EVID / "results.2026-12-18-fix.json", "REFFIX_DEV_1218", "{split}.device.{profile}.safetensors"),
}


def _redirect() -> None:
    c.CACHE = NEW_CACHE
    port.CACHE = NEW_CACHE          # ref_bf16 is teacher-forced on the ref_fp32 answer it reads from here
    c.MANIFEST = NEW_MANIFEST


def refs() -> None:
    _redirect()
    NEW_CACHE.mkdir(parents=True, exist_ok=True)
    c.refs(type("A", (), {"jobs": 1, "resume": False})())


def _old_ref(split: str, role: str) -> Path:
    return Path(os.environ["REFFIX_OLD_CACHE"]) / f"{split}.{role}.safetensors"


def _checks() -> dict:
    """Inputs, old reference files and answer tokens of the new references against the originals."""
    from safetensors.torch import load_file

    old, new = json.loads(ORIG_MANIFEST.read_text()), json.loads(NEW_MANIFEST.read_text())
    out = {"inputs_equal": old["inputs"] == new["inputs"], "old_files_match_manifest": True, "tensor_sha256": {},
           "answer_unchanged": {}, "fp32_max_abs_logit_change": {}}
    for e in old["entries"]:
        f = _old_ref(e["split"], e["role"])
        if refmanifest.file_sha256(f) != e["sha256"]:
            out["old_files_match_manifest"] = False
    newe = {(e["role"], e["split"]): e for e in new["entries"]}
    for e in old["entries"]:
        n = newe[(e["role"], e["split"])]
        out["tensor_sha256"][f"{e['split']}.{e['role']}"] = {"old": e["tensor_sha256"], "new": n["tensor_sha256"],
                                                             "same": e["tensor_sha256"] == n["tensor_sha256"]}
    for split in port.SPLITS:
        a, b = load_file(str(_old_ref(split, "fp32"))), load_file(str(NEW_CACHE / f"{split}.fp32.safetensors"))
        for k, name in enumerate(port.load_split(split).names):
            same = a[f"{k}.tokens"].shape == b[f"{k}.tokens"].shape and bool((a[f"{k}.tokens"] == b[f"{k}.tokens"]).all())
            out["answer_unchanged"][f"{split}.{name}"] = same
            if same:
                out["fp32_max_abs_logit_change"][f"{split}.{name}"] = float(
                    (a[f"{k}.step_logits"] - b[f"{k}.step_logits"]).abs().max())
    return out


def score() -> None:
    _redirect()
    OUT.mkdir(parents=True, exist_ok=True)
    checks = _checks()
    if not (checks["inputs_equal"] and checks["old_files_match_manifest"]):
        sys.exit(f"inputs or original references do not match: {checks}")
    summary = {"label": LABEL, "procedure": "docs/V2_REFERENCE_FIX_PREREG.md", "checks": checks, "sets": {}}
    for name, (orig_file, env, pattern) in DEVICE_SETS.items():
        orig = json.loads(orig_file.read_text())
        folder = Path(os.environ[env])
        c._dev_path = lambda split, profile, folder=folder, pattern=pattern: folder / pattern.format(split=split,
                                                                                                    profile=profile)
        got = {f"{s}.{p}": refmanifest.file_sha256(c._dev_path(s, p)) for p in port.PROFILES for s in port.SPLITS}
        if got != orig["device_outputs"]:
            sys.exit(f"{name}: device outputs do not hash as {orig_file.name} records")
        tmp = OUT / f".score-{name}"
        c.EVIDENCE = tmp
        c.score(None)
        res = json.loads((tmp / "results.json").read_text())
        (tmp / "results.json").unlink()
        tmp.rmdir()
        bad = {k for k, v in checks["answer_unchanged"].items() if not v}   # "<split>.<sample>"
        for r in res["rows"]:
            r["rescorable"] = not any(r["key"].split(":", 1)[1].startswith(b + "_") for b in bad)
        ok = [r for r in res["rows"] if r["rescorable"]]
        res.update({"label": LABEL, "device_outputs_from": {"results_file": orig_file.relative_to(ROOT).as_posix(),
                                                           "port_commit": orig["port_commit"], "scored": orig["scored"]},
                    "reference_commit": res["port_commit"], "rescorable_rows": len(ok),
                    "counts_rescorable": {v: sum(r["verdict"] == v for r in ok) for v in res["counts"]},
                    "rescore_status": "COMPLETE" if len(ok) == len(res["rows"]) else "PARTIAL"})
        (OUT / f"rescore.{name}.json").write_text(json.dumps(res, indent=1) + "\n")
        per = {p: sum(r["verdict"] == "PASS" for r in ok if r["profile"] == p) for p in port.PROFILES}
        summary["sets"][name] = {"verdict": res["verdict"], "counts": res["counts"],
                                 "counts_rescorable": res["counts_rescorable"], "pass_by_profile": per,
                                 "status": res["rescore_status"], "original_counts": orig["counts"]}
        print(f"{LABEL} {name}: {res['verdict']} {res['counts']} pass {per} ({res['rescore_status']})", flush=True)
    summary["scored"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    {"refs": refs, "score": score}[sys.argv[1]]()
