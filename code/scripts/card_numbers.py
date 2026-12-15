"""Print the card's accuracy and per-stage numbers from the committed p150 evidence, with the file and key of each.

  python code/scripts/card_numbers.py [--source medgemma2|gemma4]      # from the repo root

Every number in card.performance comes from this output (packaging/CARD_SOURCES.md records it).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GATES = ROOT / "code" / "tt_medgemma2" / "tests"
# Per source: its evidence directory, and the directory of the accurate profile's speed traces.
LAYOUT = {"gemma4": ("", "dense_prefill"), "medgemma2": ("wavefive-r7-9700x", "")}
SRC, EV, PROFILES, SPEED = "", Path(), {}, Path()
SPLITS = {"gate": ("text_question", "vqa_rad_test_0000"), "held-out": ("text_long", "cxr_describe")}


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def stages(profile: str, sample: str) -> dict:
    prec, d = PROFILES[profile]
    return load(d / f"text_stages.{SRC}.{prec}.{sample}.json")


def worst(rows, kind, key="pcc"):
    xs = [r[key] for r in rows if r["stage"].endswith(kind)]
    return min(xs)


def main() -> None:
    global SRC, EV, PROFILES, SPEED
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=sorted(LAYOUT), default="medgemma2")
    SRC = ap.parse_args().source
    EV = ROOT / "packaging" / "evidence" / "p150" / LAYOUT[SRC][0]
    PROFILES = {"accurate": ("bfp8", EV), "fast": ("bfp4-experts", EV / "fast")}
    SPEED = EV / LAYOUT[SRC][1]
    e2e = {p: load(EV / "e2e" / f"e2e.{p}.json")["samples"] for p in PROFILES}
    print(f"## accuracy (source: {EV.relative_to(ROOT)}/e2e/e2e.<profile>.json and text_stages.*.json)")
    for split, samples in SPLITS.items():
        for p in PROFILES:
            first = sum(int(e2e[p][s]["_tokens"][:1] == e2e[p][s]["_golden_tokens"][:1]) for s in samples)
            prefix = [f"{round(e2e[p][s]['prefix'] * len(e2e[p][s]['_golden_tokens']))}/{len(e2e[p][s]['_golden_tokens'])}"
                      for s in samples]
            tie = [f"{e2e[p][s]['near_tie']:.3g}" for s in samples]
            teacher = min(stages(p, s)["runs"]["teacher"]["pcc"] for s in samples)
            print(f"{split:8s} {p:8s} first {first}/{len(samples)} prefix {', '.join(prefix)} near_tie {', '.join(tie)} "
                  f"teacher_min {teacher:.4f}")
    print(f"## per stage (min over the four samples; vision from vision_stages.{SRC}.vqa_rad_test_0000.json)")
    v = load(EV / f"vision_stages.{SRC}.vqa_rad_test_0000.json")
    print(f"vision.layer isolated min {min(r['pcc'] for r in v['isolated']):.5f}; soft_tokens chained "
          f"{[r for r in v['chained'] if r['stage'] == 'vision.soft_tokens'][0]['pcc']:.5f}; "
          f"tower {v['tower_seconds_warm'] * 1e3:.0f} ms warm")
    samples = SPLITS["gate"] + SPLITS["held-out"]
    for p in PROFILES:
        reps = [stages(p, s)["runs"] for s in samples]
        print(f"{p:8s} layer.out isolated {min(worst(r['isolated'], '.out') for r in reps):.5f}  "
              f"router overlap isolated {min(worst(r['isolated'], '.router', 'overlap') for r in reps):.4f}  "
              f"logits chained {min(worst(r['chained'], 'logits') for r in reps):.5f}  "
              f"decode step {min(r['decode']['min_step_pcc'] for r in reps):.5f}")
    drift = [r for p in PROFILES for s in ("vqa_rad_test_0000", "cxr_describe")
             for r in stages(p, s)["runs"]["chained"] if r["stage"].endswith((".experts", ".mlp")) and r["nrmse"] >= 1]
    if drift:
        print(f"chained experts/mlp at NRMSE >= 1 on the image prompts: {len(drift)} rows, NRMSE "
              f"{min(r['nrmse'] for r in drift):.2f} to {max(r['nrmse'] for r in drift):.2f}, PCC as low as "
              f"{min(r['pcc'] for r in drift):.2f}")
    g = load(GATES / "test_pcc_device.gates.json")["reports"]
    for p, (prec, _) in PROFILES.items():
        keys = [k for k in g if k.startswith(f"text_stages.{SRC}.{prec}.")]
        print(f"{p:8s} gates: layer.out {min(g[k]['isolated.out.pcc']['bound'] for k in keys):.5f} "
              f"router {min(g[k]['isolated.router.overlap']['bound'] for k in keys):.4f} "
              f"logits {min(g[k]['chained.logits.pcc']['bound'] for k in keys):.5f} "
              f"decode {min(g[k]['decode.step_logits.pcc']['bound'] for k in keys):.5f}")
    vg = g[f"vision_stages.{SRC}.vqa_rad_test_0000"]
    print(f"vision gates: layer {vg['vision_isolated.vision.layer.pcc']['bound']:.5f} "
          f"soft_tokens {vg['vision_chained.vision.soft_tokens.pcc']['bound']:.5f}")
    pg, eg = load(GATES / "test_pcc_device.gates.json"), load(GATES / "test_e2e_device.gates.json")
    mine = {k: v for k, v in pg["reports"].items() if f".{SRC}." in k}
    rows = [k for k in eg["gates"] if k.startswith(f"{SRC}@")]
    n_stage, n_e2e = sum(map(len, mine.values())), len(rows)
    n_obs = (sum(len(v) for k, v in pg.get("observed", {}).items() if f".{SRC}." in k)
             + sum(k.startswith(f"{SRC}@") for k in eg.get("observed", {})))
    print(f"gates ({SRC}): {n_stage + n_e2e} frozen ({n_stage} per-stage in {len(mine)} reports, {n_e2e} end-to-end); "
          f"{n_obs} observed only")
    top = EV / "fp32" / "vqa_rad_test_0000.top3.json" if SRC != "gemma4" else EV.parent / "fp32" / "vqa_rad_test_0000.top3.json"
    if top.is_file():
        top = load(top)
        print(f"vqa_rad fp32 top-3 first tokens {[r['token'] for r in top['top']]} within {top['spread_logit']:.4f} logit")
    print("## controls (accurate unless named)")
    for name, sample in (("router_shift", "text_question"), ("experts_next_layer", "text_question"),
                         ("causal_image", "vqa_rad_test_0000"), ("zero_soft_tokens", "vqa_rad_test_0000")):
        r = load(EV / f"text_stages.{SRC}.bfp8.{sample}.{name}.json")["runs"]
        print(f"{name}: chained layer.out min {worst(r['chained'], '.out'):.4f}, router overlap "
              f"{worst(r['chained'], '.router', 'overlap'):.4f}, logits {worst(r['chained'], 'logits'):.4f}, "
              f"greedy {r['decode']['greedy_tokens']}")
    zp = load(EV / f"vision_stages.{SRC}.vqa_rad_test_0000.zero_pos.json")
    print(f"zero_pos: soft_tokens {[r for r in zp['chained'] if r['stage'] == 'vision.soft_tokens'][0]['pcc']:.4f}")
    print("## medical eval (eval/agreement.*.json)")
    for prec in ("bfp8", "bfp4-experts"):
        for task in ("medqa", "vqa_rad"):
            a = load(EV / "eval" / f"agreement.tt-{prec}.{task}.gate.json")
            print(f"{prec:13s} {task:8s} " + " ".join(f"{k} {v:.3g}" for k, v in a.items() if isinstance(v, (int, float))))
    print("## speed (decode_trace.*.json; vision and TTFT from serve/bench.*.image_first_token.json)")
    for p in PROFILES:
        b = load(EV / "serve" / f"bench.{p}.image_first_token.json")["stages_ms"]
        print(f"{p:8s} vision p50 {b['vision']['p50']:.0f} ms ({b['vision']['min']:.0f} to {b['vision']['max']:.0f}, "
              f"n {b['vision']['n']}); model_total p50 {b['model_total']['p50']:.0f} ms")
    for p, d in (("accurate", SPEED), ("fast", EV / "fast")):
        prec = PROFILES[p][0]
        for s in ("text_question", "vqa_rad_test_0000"):
            t = load(d / f"decode_trace.{SRC}.{prec}.{s}.json")
            print(f"{p:8s} {s:18s} prompt {t['prompt_len']:3d} "
                  f"prefill {statistics.median(t['prefill_seconds_warm']) * 1e3:.0f} ms (median) "
                  f"decode {t['traced_step_seconds_median'] * 1e3:.1f} ms/token ({t['traced_tokens_per_second']:.1f} tok/s)")


if __name__ == "__main__":
    main()
