"""Summary tables of rootcause_device.py jsonl files: per row, the mean over the samples, against bf16 CPU.

    python code/scripts/rootcause_table.py $EV/rootcause/*.jsonl [--layers 0,5,11,17,23,29]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--layers", default="")
    a = ap.parse_args()
    recs = [json.loads(line) for f in a.files for line in f.read_text().splitlines() if line.strip()]
    bf = {r["sample"]: r for r in recs if r["row"] == "bf16_cpu"}
    rows = defaultdict(dict)
    for r in recs:
        if r["row"] != "bf16_cpu":
            rows[r["row"]][r["sample"]] = r
    samples = sorted(bf)
    nl = len(next(iter(bf.values()))["local"])
    print(f"samples: {', '.join(samples)}\n")
    print("| row | prefill L%d last-row err dev / bf16 | prefill L%d all-rows err dev / bf16 | layer-local ratio dev/bf16 "
          "mean (max) | first-step 1-PCC dev / bf16 | max-step 1-PCC dev / bf16 | mean KL dev / bf16 | top-1 = fp32 |"
          % (nl - 1, nl - 1))
    print("|---|---|---|---|---|---|---|---|")
    b_last = mean(bf[s]["chain_last"][-1] for s in samples)
    b_all = mean(bf[s]["chain_all"][-1] for s in samples)
    b_first = mean(bf[s]["logits"]["first_1mpcc"] for s in samples)
    b_max = mean(bf[s]["logits"]["max_1mpcc"] for s in samples)
    b_kl = mean(bf[s]["logits"]["mean_kl"] for s in samples)
    b_top = sum(bf[s]["logits"]["top1"] for s in samples)
    steps = sum(bf[s]["logits"]["steps"] for s in samples)
    for name, per in rows.items():
        if sorted(per) != samples:
            continue
        last = mean(per[s]["chain_last"][-1] for s in samples)
        allr = mean(per[s]["chain_all"][-1] for s in samples)
        ratios = [mean(per[s]["local"][i] / bf[s]["local"][i] for s in samples) for i in range(nl)]
        first = mean(per[s]["logits"]["first_1mpcc"] for s in samples)
        mx = mean(per[s]["logits"]["max_1mpcc"] for s in samples)
        kl = mean(per[s]["logits"]["mean_kl"] for s in samples)
        top = sum(per[s]["logits"]["top1"] for s in samples)
        print(f"| {name} | {last:.4f} / {b_last:.4f} ({last / b_last:.2f}x) | {allr:.4f} / {b_all:.4f} ({allr / b_all:.2f}x)"
              f" | {mean(ratios):.2f} ({max(ratios):.2f}) | {first:.5f} / {b_first:.5f} ({first / b_first:.1f}x) | "
              f"{mx:.5f} / {b_max:.5f} ({mx / b_max:.1f}x) | {kl:.4f} / {b_kl:.4f} | {top}/{steps} / {b_top}/{steps} |")
    if a.layers:
        layers = [int(x) for x in a.layers.split(",")]
        names = [n for n in rows if sorted(rows[n]) == samples]
        print("\nper layer, prefill chain all-rows err (mean over samples): " + " / ".join(names) + " / bf16 CPU")
        print("| layer | chain all rows | layer-local |\n|---|---|---|")
        for i in layers:
            c = " / ".join(f"{mean(rows[n][s]['chain_all'][i] for s in samples):.4f}" for n in names)
            loc = " / ".join(f"{mean(rows[n][s]['local'][i] for s in samples):.4f}" for n in names)
            print(f"| {i} | {c} / {mean(bf[s]['chain_all'][i] for s in samples):.4f} | {loc} / "
                  f"{mean(bf[s]['local'][i] for s in samples):.4f} |")


if __name__ == "__main__":
    main()
