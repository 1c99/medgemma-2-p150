"""Device kernel time per op code, or per op category, from a tt-metal profiler ops CSV (ops_perf_results_<ts>.csv).

    python code/scripts/profile_summary.py --csv ops_perf_results_<ts>.csv [--top 15] [--out summary.md]
    python code/scripts/profile_summary.py --csv ops_perf_results_<ts>.csv --between start stop --json step.json

The CSV comes from a p150 run under the tt-metal device profiler (TT_METAL_DEVICE_PROFILER=1, then
tt-metal's process_ops_logs). This script only reads it. `--between` keeps the ops after the last signpost named
START and before the signpost STOP that follows it (one traced decode step in `decode_profile.py --device-ops`), and
`--json` writes the per-category split with the weight bytes each matmul streams and the rate it reached, and the
weight-streaming roofline of the step at `--dram-gbps` (default 512, the p150a GDDR6 specification). `--step-csv`
writes the kept ops, one row each, with the columns in STEP_COLUMNS and the category.
"""

import argparse
import collections
import csv
import json
import re
from pathlib import Path

KERNEL = "DEVICE KERNEL DURATION [ns]"
GAP = "OP TO OP LATENCY [ns]"
DTYPE_BYTES = {"BFLOAT16": 2.0, "FLOAT32": 4.0, "BFLOAT8_B": 1088 / 1024, "BFLOAT4_B": 576 / 1024, "UINT32": 4.0}
VOCAB_MIN = 100_000
STEP_COLUMNS = ("OP CODE", "CORE COUNT", "MATH FIDELITY", KERNEL, GAP, "INPUT_0_Z_PAD[LOGICAL]",
                "INPUT_0_Y_PAD[LOGICAL]", "INPUT_0_X_PAD[LOGICAL]", "INPUT_0_DATATYPE", "INPUT_0_MEMORY",
                "INPUT_1_Z_PAD[LOGICAL]", "INPUT_1_Y_PAD[LOGICAL]", "INPUT_1_X_PAD[LOGICAL]", "INPUT_1_DATATYPE",
                "INPUT_1_MEMORY", "OUTPUT_0_MEMORY")

# First matching rule names the category. Matmul rules look at the weight operand (INPUT_1).
CATEGORIES = (
    ("expert matmul (sparse)", lambda r: r["OP CODE"].startswith("SparseMatmul")),
    ("lm_head matmul", lambda r: r["OP CODE"].startswith("Matmul") and dim(r, 1, "X") >= VOCAB_MIN),
    ("router matmul", lambda r: r["OP CODE"].startswith("Matmul") and dim(r, 1, "X") == 128),
    ("dense matmul (attention, shared MLP)", lambda r: r["OP CODE"].startswith("Matmul")),
    ("MoE routing (softmax, top-k, scatter)", lambda r: r["OP CODE"].startswith(("TopK", "Scatter", "Softmax"))),
    ("attention (SDPA, KV update, head split/concat)",
     lambda r: r["OP CODE"].startswith(("SdpaDecode", "PagedUpdateCache", "NLPCreateQKVHeads", "NLPConcatHeads"))),
    ("norms", lambda r: r["OP CODE"].startswith("LayerNorm")),
    ("rotary (incl. cos/sin lookup)", lambda r: r["OP CODE"].startswith(("RotaryEmbedding", "Embeddings"))),
    ("eltwise and reduce", lambda r: r["OP CODE"].startswith(("BinaryNg", "Unary", "Typecast", "Reduce"))),
    ("layout and reshard", lambda r: r["OP CODE"].startswith(
        ("InterleavedToSharded", "ShardedToInterleaved", "Transpose", "Untilize", "Tilize", "Slice", "Reshape",
         "Copy", "FillPad", "Concat", "Permute", "Pad"))),
)


def dim(r: dict, i: int, axis: str) -> int:
    v = r.get(f"INPUT_{i}_{axis}_PAD[LOGICAL]") or ""
    m = re.search(r"\[(\d+)\]", v)
    return int(m.group(1)) if m else int(v or 0)


def category(r: dict) -> str:
    return next((name for name, rule in CATEGORIES if rule(r)), "other")


def weight_bytes(r: dict) -> float:
    """Bytes of the weight operand a matmul reads once: K x N per expert, times the active experts for a sparse
    matmul (its nnz, or in indexed mode the length of its ids operand, INPUT_3). 0 for other ops."""
    if "Matmul" not in r["OP CODE"]:
        return 0.0
    k, n = dim(r, 1, "Y"), dim(r, 1, "X")
    attrs = r.get("ATTRIBUTES", "")
    m = re.search(r"'nnz': '(\d+)'", attrs)
    if "'use_indices': 'true'" in attrs:
        experts = dim(r, 3, "X")
    else:
        experts = int(m.group(1)) if m else dim(r, 1, "Z") * dim(r, 1, "W")
    return k * n * experts * DTYPE_BYTES.get(r["INPUT_1_DATATYPE"], 0.0)


def ns(r: dict, col: str) -> float:
    return float(r.get(col) or 0)


def load(path: Path, between: tuple[str, str] | None) -> list[dict]:
    rows = list(csv.DictReader(path.open()))
    if not rows:
        raise SystemExit(f"{path}: no rows")
    if KERNEL not in rows[0]:
        raise SystemExit(f"{path}: no '{KERNEL}' column")
    if between:
        start = max(i for i, r in enumerate(rows) if r["OP TYPE"] == "signpost" and r["OP CODE"] == between[0])
        stop = next(i for i in range(start + 1, len(rows))
                    if rows[i]["OP TYPE"] == "signpost" and rows[i]["OP CODE"] == between[1])
        rows = rows[start + 1: stop]
    return [r for r in rows if r["OP TYPE"] != "signpost" and r.get(KERNEL)]


def step_split(rows: list[dict], dram_gbps: float) -> dict:
    """Per-category ops, kernel ms, the op-to-op gaps before them, and weight-stream GB/s. The first op's gap (the
    idle time before the replay started) is left out."""
    acc = collections.defaultdict(lambda: {"ops": 0, "kernel_ms": 0.0, "gap_ms": 0.0, "weight_gb": 0.0,
                                           "op_codes": collections.Counter(), "cores": collections.Counter()})
    for i, r in enumerate(rows):
        c = acc[category(r)]
        c["ops"] += 1
        c["kernel_ms"] += ns(r, KERNEL) / 1e6
        c["gap_ms"] += ns(r, GAP) / 1e6 if i else 0.0
        c["weight_gb"] += weight_bytes(r) / 1e9
        c["op_codes"][r["OP CODE"].removesuffix("DeviceOperation")] += 1
        c["cores"][r["CORE COUNT"]] += 1
    kernel = sum(c["kernel_ms"] for c in acc.values())
    gaps = sum(c["gap_ms"] for c in acc.values())
    weights = sum(c["weight_gb"] for c in acc.values())
    out = {"ops": len(rows), "kernel_ms": round(kernel, 3), "op_to_op_gap_ms": round(gaps, 3),
           "device_span_ms": round(kernel + gaps, 3),
           "roofline": {"weight_gb_per_token": round(weights, 4), "dram_gbps": dram_gbps,
                        "min_step_ms": round(1e3 * weights / dram_gbps, 3),
                        "share_of_device_span": round(1e3 * weights / dram_gbps / (kernel + gaps), 4)},
           "categories": {}}
    for name, c in sorted(acc.items(), key=lambda x: -x[1]["kernel_ms"]):
        out["categories"][name] = {
            "ops": c["ops"], "kernel_ms": round(c["kernel_ms"], 3), "gap_ms": round(c["gap_ms"], 3),
            "share_of_kernel": round(c["kernel_ms"] / kernel, 4),
            "weight_gb": round(c["weight_gb"], 4),
            "weight_gb_per_s": round(c["weight_gb"] / (c["kernel_ms"] / 1e3), 1) if c["weight_gb"] else None,
            "op_codes": dict(c["op_codes"]), "core_counts": dict(c["cores"]),
        }
    return out


def matmul_shapes(rows: list[dict]) -> list[dict]:
    """One line per distinct matmul (weight shape, dtype, cores, program grid): calls, kernel ms, GB/s."""
    acc = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for r in rows:
        if "Matmul" not in r["OP CODE"]:
            continue
        grid = re.search(r"compute_with_storage_grid_size=(\d+-\d+)", r.get("ATTRIBUTES", ""))
        key = (r["OP CODE"].removesuffix("DeviceOperation"), dim(r, 1, "Y"), dim(r, 1, "X"), r["INPUT_1_DATATYPE"],
               r["CORE COUNT"], grid.group(1) if grid else "", r["MATH FIDELITY"])
        acc[key][0] += 1
        acc[key][1] += ns(r, KERNEL) / 1e6
        acc[key][2] += weight_bytes(r) / 1e9
    return [{"op": k[0], "k": k[1], "n": k[2], "weight_dtype": k[3], "cores": int(k[4]), "program_grid": k[5],
             "fidelity": k[6], "calls": v[0], "kernel_ms": round(v[1], 3), "us_per_call": round(1e3 * v[1] / v[0], 1),
             "weight_gb_per_s": round(v[2] / (v[1] / 1e3), 1)}
            for k, v in sorted(acc.items(), key=lambda x: -x[1][1])]


def csv_table(rows: list[dict], name: str, top: int) -> str:
    per_op, n = collections.defaultdict(float), collections.Counter()
    for r in rows:
        per_op[r["OP CODE"]] += ns(r, KERNEL) / 1e3
        n[r["OP CODE"]] += 1
    total = sum(per_op.values())
    out = [f"Device kernel time from `{name}`: {total:.1f} us over {sum(n.values())} ops.", "",
           "| op code | calls | device us | share |", "|---|---|---|---|"]
    for op, us in sorted(per_op.items(), key=lambda x: -x[1])[:top]:
        out.append(f"| {op} | {n[op]} | {us:.1f} | {us / total:.1%} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--between", nargs=2, metavar=("START", "STOP"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--dram-gbps", type=float, default=512.0)
    ap.add_argument("--step-csv", type=Path)
    a = ap.parse_args()
    rows = load(a.csv, tuple(a.between) if a.between else None)
    text = csv_table(rows, a.csv.name, a.top)
    if a.out:
        a.out.write_text(text + "\n")
    if a.json:
        a.json.write_text(json.dumps({"csv": a.csv.name, "between": a.between, "step": step_split(rows, a.dram_gbps),
                                      "matmuls": matmul_shapes(rows)}, indent=1))
    if a.step_csv:
        with a.step_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(("category",) + STEP_COLUMNS)
            w.writerows((category(r),) + tuple(r.get(c, "") for c in STEP_COLUMNS) for r in rows)
    print(text)


if __name__ == "__main__":
    main()
