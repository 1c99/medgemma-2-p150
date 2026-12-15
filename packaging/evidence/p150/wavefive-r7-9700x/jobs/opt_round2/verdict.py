"""verdict.py <staged ev>: the accuracy contract of one lever against the committed WAVEFIVE baseline.
Gate misses must be a subset of the 3 known teacher.logits.top1 misses, every control must trip, every job exits 0,
traced == eager on every decode trace, and N=100 agreement may drop by at most 3 answers per row (the repo has no
frozen eval threshold; this is the rounds' declared rule), against both the evidence before the lever and the
WAVEFIVE baseline before any optimization (commit 6e3dee2), so drops cannot add up across levers."""
import glob
import json
import re
import subprocess
import sys
from pathlib import Path

EV = Path(sys.argv[1])
R = Path.home() / "ports/medgemma-2-p150"
B = R / "packaging/evidence/p150/wavefive-r7-9700x"
KNOWN = {("text_stages.medgemma2.bfp8.cxr_describe.json", "teacher.logits.top1"),
         ("text_stages.medgemma2.bfp4-experts.cxr_describe.json", "teacher.logits.top1"),
         ("text_stages.medgemma2.bfp4-experts.vqa_rad_test_0000.json", "teacher.logits.top1")}
ok = True


def bad(msg):
    global ok
    ok = False
    print("CONTRACT FAIL:", msg)


def ms(x):
    return f"{x * 1e3:.2f}"


reports = sorted(glob.glob(f"{EV}/text_stages.*.json") + glob.glob(f"{EV}/fast/text_stages.*.json")
                 + glob.glob(f"{EV}/vision_stages.*.json") + glob.glob(f"{EV}/decode_trace.*.json")
                 + glob.glob(f"{EV}/fast/decode_trace.*.json"))
out = subprocess.run([sys.executable, "code/scripts/gates.py", "check", "--gates",
                      "code/tt_medgemma2/tests/test_pcc_device.gates.json", *reports],
                     cwd=R, capture_output=True, text=True).stdout
(EV / "gates.check.log").write_text(out)
n_gates = n_fail = trips = 0
for line in out.splitlines():
    m = re.match(r"(PASS|FAIL) (\S+) \((\d+) gates\)(?:: (.*))?", line)
    if m:
        n_gates += int(m[3])
        for f in m[4].split("; ") if m[4] else []:
            n_fail += 1
            if (m[2], f.split(":")[0]) in KNOWN:
                print("known miss", m[2], f)
            else:
                bad(f"new miss {m[2]}: {f}")
    elif line.startswith("TRIPS"):
        trips += 1
    elif line.strip():
        bad(line)
print(f"per-stage gates {n_gates - n_fail}/{n_gates} over {len(reports)} reports; controls tripping {trips}")
if trips != 9:
    bad(f"{trips} controls trip, want 9")
for f in sorted(glob.glob(f"{EV}/logs/*.exit")):
    rc = open(f).read().strip()
    if rc != "0":
        bad(f"{Path(f).name} = {rc}")
for p in ("accurate", "fast"):
    log = (EV / f"logs/e2e.check.{p}.log").read_text()
    s = [x for x in log.splitlines() if re.search(r"\d+ passed", x)]
    print("e2e", p, s[-1] if s else "NO SUMMARY")
    if not s or "failed" in s[-1]:
        bad(f"e2e {p}")
for f in sorted(glob.glob(f"{EV}/decode_trace.*.json") + glob.glob(f"{EV}/fast/decode_trace.*.json")):
    d = json.load(open(f))
    rel = Path(f).relative_to(EV)
    b = json.load(open(B / rel))
    print(f"{rel}: traced {ms(b['traced_step_seconds_median'])} -> {ms(d['traced_step_seconds_median'])} ms, "
          f"eager {ms(b['eager_step_seconds_median'])} -> {ms(d['eager_step_seconds_median'])}, "
          f"trace vs eager mismatched {d['traced_vs_eager_mismatched_steps']}/{d['steps_compared']} "
          f"max diff {d['traced_vs_eager_max_abs_diff']}")
    if d["traced_vs_eager_mismatched_steps"] or d["traced_vs_eager_max_abs_diff"]:
        bad(f"trace != eager {rel}")
for t in ("medqa", "vqa_rad"):
    ref = B / f"eval/cpu_fp32.{t}.gate.jsonl"
    for p in ("bfp8", "bfp4-experts"):
        dev = EV / f"eval/tt-{p}.{t}.gate.jsonl"
        o = EV / f"eval/agreement.tt-{p}.{t}.gate.json"
        subprocess.run([sys.executable, "code/scripts/eval.py", "compare", "--reference", str(ref), "--device",
                        str(dev), "--out", str(o)], cwd=R, capture_output=True)
        a, b = json.load(open(o)), json.load(open(B / f"eval/agreement.tt-{p}.{t}.gate.json"))
        keys = [k for k in a if isinstance(a[k], (int, float)) and k != "n"]
        print(f"eval {p} {t} n={a['n']}: " + ", ".join(f"{k} {b.get(k)} -> {round(a[k], 4)}" for k in keys))
        if a["n"] != 100:
            bad(f"eval {p} {t} n={a['n']}")
        b0 = json.loads(subprocess.run(["git", "show", f"6e3dee2:{(B / f'eval/agreement.tt-{p}.{t}.gate.json').relative_to(R)}"],
                                       cwd=R, capture_output=True, text=True, check=True).stdout)
        for k in ("answer_agreement", "token_agreement"):
            for base_name, base in (("before", b), ("6e3dee2", b0)):
                if k in a and a[k] < base[k] - 0.03 - 1e-9:
                    bad(f"eval {p} {t} {k} {base_name} {base[k]} -> {a[k]}")
            if k in a:
                print(f"  {k} at 6e3dee2 {b0[k]}")
print("CONTRACT", "PASS" if ok else "FAIL")
