"""verdict.py <staged ev>: the accuracy contract of one lever against the committed WAVEFIVE baseline.
Gate misses must be a subset of the 3 known teacher.logits.top1 misses, every control must trip, every job exits 0,
traced == eager on every decode trace, and N=100 agreement may drop by at most 3 answers per row (the repo has no
frozen eval threshold; this is the rounds' declared rule), against both the evidence before the lever and the
WAVEFIVE baseline before any optimization (commit 6e3dee2), so drops cannot add up across levers.
The staged folder must hold exactly the contract's reports, traces, e2e, eval and serve jobs, each with exit 0; the
per-stage gate count must equal 6e3dee2's, the controls that trip must be the 9 control reports, and each known miss
may not be further from its bound than at 6e3dee2.
Usage: verdict.py <staged ev> [<before ev>] (before defaults to the committed evidence)."""
import json
import re
import subprocess
import sys
from pathlib import Path

EV = Path(sys.argv[1])
R = Path.home() / "ports/medgemma-2-p150"
B = R / "packaging/evidence/p150/wavefive-r7-9700x"
BEFORE = Path(sys.argv[2]) if len(sys.argv) > 2 else B
BASE = "6e3dee2"
CONTROLS = {f"text_stages.medgemma2.{p}.{c}.json" for p in ("bfp8", "bfp4-experts")
            for c in ("text_question.router_shift", "text_question.experts_next_layer",
                      "vqa_rad_test_0000.causal_image", "vqa_rad_test_0000.zero_soft_tokens")}
CONTROLS.add("vision_stages.medgemma2.vqa_rad_test_0000.zero_pos.json")
REPORTS = sorted(["vision_stages.medgemma2.vqa_rad_test_0000.json"]
                 + [f"{'fast/' if p == 'bfp4-experts' else ''}text_stages.medgemma2.{p}.{s}.json"
                    for p in ("bfp8", "bfp4-experts") for s in ("text_question", "vqa_rad_test_0000", "text_long",
                                                                  "cxr_describe")]
                 + [f"{'fast/' if c.startswith('text_stages.medgemma2.bfp4') else ''}{c}" for c in CONTROLS])
TRACES = [f"{'fast/' if p == 'bfp4-experts' else ''}decode_trace.medgemma2.{p}.{s}.json"
          for p in ("bfp8", "bfp4-experts") for s in ("text_question", "vqa_rad_test_0000")]
JOBS = ([Path(r).name[:-5] for r in REPORTS + TRACES] + [f"e2e.check.{p}" for p in ("accurate", "fast")]
        + [f"eval.{p}.{t}.{c}" for p in ("bfp8", "bfp4-experts") for t in ("medqa", "vqa_rad") for c in (1, 2)]
        + [f"serve.{p}" for p in ("accurate", "fast")])
MISS = re.compile(r"(\S+): (\S+) vs bound (\S+) \((min|max)\)")


def git_show(rel):
    return subprocess.run(["git", "show", f"{BASE}:{rel}"], cwd=R, capture_output=True, text=True, check=True).stdout


def parse_gates(out):
    """{report: (gate count, {gate: (value, bound, direction)})} of the FAIL/PASS lines, and the set of TRIPS reports."""
    res, trips = {}, set()
    for line in out.splitlines():
        m = re.match(r"(PASS|FAIL) (\S+) \((\d+) gates\)(?:: (.*))?", line)
        if m:
            fails = {}
            for f in m[4].split("; ") if m[4] else []:
                g = MISS.match(f)
                fails[g[1]] = (float(g[2]), float(g[3]), g[4])
            res[m[2]] = (int(m[3]), fails)
        elif line.startswith("TRIPS "):
            trips.add(line.split()[1].rstrip(":"))
    return res, trips


BASE_GATES, _ = parse_gates(git_show((B / "gates.check.log").relative_to(R)))
ok = True


def bad(msg):
    global ok
    ok = False
    print("CONTRACT FAIL:", msg)


def ms(x):
    return f"{x * 1e3:.2f}"


for rel in REPORTS + TRACES:
    if not (EV / rel).is_file():
        bad(f"missing report {rel}")
for job in JOBS:
    f = EV / f"logs/{job}.log.exit"
    rc = f.read_text().strip() if f.is_file() else "missing"
    if rc != "0":
        bad(f"{job} exit {rc}")
reports = [str(EV / r) for r in REPORTS + TRACES if (EV / r).is_file()]
run = subprocess.run([sys.executable, "code/scripts/gates.py", "check", "--gates",
                      "code/tt_medgemma2/tests/test_pcc_device.gates.json", *reports],
                     cwd=R, capture_output=True, text=True)
out = run.stdout
(EV / "gates.check.log").write_text(out)
if run.returncode not in (0, 1) or run.stderr.strip():
    bad(f"gates.py exit {run.returncode}: {run.stderr.strip()[-300:]}")
got, trips = parse_gates(out)
for line in out.splitlines():
    if line.strip() and not re.match(r"(PASS|FAIL|TRIPS) ", line):
        bad(line)
for name, (n, fails) in got.items():
    base_n, base_fails = BASE_GATES.get(name, (None, {}))
    if n != base_n:
        bad(f"{name}: {n} gates, {base_n} at {BASE}")
    for gate, (v, bound, d) in fails.items():
        if gate not in base_fails:
            bad(f"new miss {name}: {gate} {v} vs bound {bound} ({d})")
            continue
        v0 = base_fails[gate][0]
        worse = v < v0 if d == "min" else v > v0
        print(f"known miss {name} {gate}: {v} vs bound {bound} ({d}), {v0} at {BASE}{' WORSE' if worse else ''}")
        if worse or bound != base_fails[gate][1]:
            bad(f"known miss {name} {gate} {v0} -> {v} (bound {base_fails[gate][1]} -> {bound})")
n_gates = sum(n for n, _ in got.values())
n_fail = sum(len(f) for _, f in got.values())
base_total = sum(n for n, _ in BASE_GATES.values())
print(f"per-stage gates {n_gates - n_fail}/{n_gates} over {len(reports)} reports ({base_total} at {BASE}); "
      f"controls tripping {len(trips)}")
if n_gates != base_total or set(got) != set(BASE_GATES):
    bad(f"gate reports {sorted(set(BASE_GATES) ^ set(got))}, {n_gates} gates vs {base_total}")
if trips != CONTROLS:
    bad(f"controls not tripping {sorted(CONTROLS - trips)}")
for p in ("accurate", "fast"):
    log = (EV / f"logs/e2e.check.{p}.log").read_text()
    s = [x for x in log.splitlines() if re.search(r"\d+ passed", x)]
    print("e2e", p, s[-1] if s else "NO SUMMARY")
    if not s or "failed" in s[-1]:
        bad(f"e2e {p}")
for rel in TRACES:
    if not (EV / rel).is_file():
        continue
    d = json.load(open(EV / rel))
    b = json.load(open(BEFORE / rel))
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
                        str(dev), "--out", str(o)], cwd=R, capture_output=True, check=True)
        a, b = json.load(open(o)), json.load(open(BEFORE / f"eval/agreement.tt-{p}.{t}.gate.json"))
        keys = [k for k in a if isinstance(a[k], (int, float)) and k != "n"]
        print(f"eval {p} {t} n={a['n']}: " + ", ".join(f"{k} {b.get(k)} -> {round(a[k], 4)}" for k in keys))
        if a["n"] != 100:
            bad(f"eval {p} {t} n={a['n']}")
        b0 = json.loads(git_show((B / f"eval/agreement.tt-{p}.{t}.gate.json").relative_to(R)))
        for k in ("answer_agreement", "token_agreement"):
            for base_name, base in (("before", b), (BASE, b0)):
                if k in a and a[k] < base[k] - 0.03 - 1e-9:
                    bad(f"eval {p} {t} {k} {base_name} {base[k]} -> {a[k]}")
            if k in a:
                print(f"  {k} at {BASE} {b0[k]}")
print("CONTRACT", "PASS" if ok else "FAIL")
