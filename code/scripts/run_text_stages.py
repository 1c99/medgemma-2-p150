"""Text decoder on the p150 against the fp32 goldens: per-stage, chained, teacher-forced and decode metrics.

  flock ~/.p150.lock python code/scripts/run_text_stages.py --source gemma4 --sample text_question \
      --out packaging/evidence/p150/text_stages.gemma4.bfp8.text_question.json

Runs, all in one device session:
  isolated  every layer fed its golden input; attention, dense MLP, router, layer output per layer
  experts   every MoE block fed the golden expert input and golden routing weights; expert output per layer
  chained   embeddings on device, no golden feeds; every stage and the prompt logits
  golden_embeds  chained from the golden inputs_embeds (image samples: separates vision error from decoder drift)
  teacher   prefill over the golden prompt + answer; logits PCC and top-1 agreement per position
  decode    prefill the prompt, then decode the golden answer tokens one by one (step logits), then free greedy
--control picks a negative control that must fail the gates (see CONTROLS).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_medgemma2.compare import metric, near_tie_agreement, pcc, router_agreement, top1_agreement  # noqa: E402
from tt_medgemma2.host_kernels import pin  # noqa: E402

DATA = Path(os.environ.get("MEDGEMMA2_DATA", Path.home() / "data" / "medgemma-2-p150"))
RUNS = ("isolated", "experts", "chained", "golden_embeds", "teacher", "decode")
# router_shift / experts_next_layer must fail the MoE gates; causal_image (no image-block mask) and zero_soft_tokens
# must fail the image-sample logits gates.
CONTROLS = ("none", "router_shift", "experts_next_layer", "causal_image", "zero_soft_tokens")


def load_golden(source: str, sample: str) -> tuple[dict[str, torch.Tensor], dict]:
    from safetensors.torch import load_file

    d = DATA / "goldens" / source / f"{sample}.float32"
    return load_file(d / "golden.safetensors"), json.loads((d / "golden.json").read_text())


def dense_routing(index: torch.Tensor, weights: torch.Tensor, num_experts: int) -> torch.Tensor:
    return torch.zeros(index.shape[0], num_experts).scatter(1, index.long(), weights.float())


def stage_rows(taps, golden, n_layers: int, num_experts: int) -> list[dict]:
    rows = []
    for i in range(n_layers):
        for name in (f"text.{i}.attn", f"text.{i}.mlp", f"text.{i}.experts", f"text.{i}.out"):
            if name in taps.stages and f"stage/{name}" in golden:
                g = golden[f"stage/{name}"].reshape(-1, golden[f"stage/{name}"].shape[-1])
                row = metric(name, taps.stages[name], g).row()
                if name.endswith(".out"):
                    err = (taps.stages[name][: g.shape[0]] - g).norm(dim=-1) / g.norm(dim=-1).clamp_min(1e-6)
                    row["worst_rows"] = [[int(k), round(float(err[k]), 4)] for k in err.topk(3).indices]
                rows.append(row)
        dense = taps.stages.get(f"text.{i}.router.dense")
        if dense is not None:
            r = router_agreement(dense, golden[f"stage/text.{i}.router.top_k_index"],
                                 golden[f"stage/text.{i}.router.top_k_weights"])
            rows.append({"stage": f"text.{i}.router", **r})
    return rows


def apply_control(model, control: str) -> None:
    """Negative controls. router_shift: chosen expert ids +1 mod E. experts_next_layer: layer i uses layer i+1's experts."""
    if control == "router_shift":
        import ttnn

        from tt_medgemma2.tt.expert_decode import Route

        for layer in model.layers:
            inner = layer.moe.router

            def shifted(*a, _inner=inner, **k):
                out = _inner(*a, **k)
                if isinstance(out, Route):
                    ids = (ttnn.to_torch(out.indices).long() + 1) % _inner.num_experts
                    return out._replace(indices=ttnn.from_torch(ids.to(torch.int32), device=model.mesh_device,
                                                                layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint16))
                host = ttnn.to_torch(out)
                return ttnn.from_torch(torch.roll(host, 1, dims=-1), device=model.mesh_device, layout=ttnn.TILE_LAYOUT,
                                       dtype=out.dtype)

            layer.moe.router = shifted
    elif control == "experts_next_layer":
        weights = [layer.moe.experts.weights for layer in model.layers]
        for i, layer in enumerate(model.layers):
            layer.moe.experts.weights = weights[(i + 1) % len(weights)]


def run_vision(mesh, a, golden, engine) -> tuple[torch.Tensor, dict]:
    """Soft tokens of the golden image from the device tower, and their metrics."""
    from run_vision_stages import build_tower

    from tt_medgemma2.tt.engine import Request

    t = time.perf_counter()
    engine.tower, _ = build_tower(mesh, a.source, "bf16")
    soft = engine.image_features(Request.from_batch({k[6:]: v for k, v in golden.items() if k.startswith("input/")}))
    seconds = time.perf_counter() - t
    if a.control == "zero_soft_tokens":
        soft = torch.zeros_like(soft)
    g = golden["stage/vision.soft_tokens"].reshape(-1, engine.args.hidden_size)
    embeds = engine.host_embeds(golden["input/input_ids"][0], soft)
    ge = golden["stage/text.inputs_embeds"].reshape(-1, engine.args.hidden_size)
    return soft, {"soft_tokens": metric("vision.soft_tokens", soft, g).row(),
                  "inputs_embeds": metric("text.inputs_embeds", embeds, ge).row(),
                  "tower_build_and_run_seconds": seconds}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="gemma4")
    ap.add_argument("--sample", default="text_question")
    ap.add_argument("--profile", default="bfp8")
    ap.add_argument("--layers", type=int, help="first N layers only (smoke)")
    ap.add_argument("--runs", default=",".join(RUNS))
    ap.add_argument("--control", choices=CONTROLS, default="none")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pin()
    runs = a.runs.split(",")

    import ttnn

    from tt_medgemma2.tt.model import build, model_dir_for, open_p150
    from tt_medgemma2.tt.taps import Taps

    golden, meta = load_golden(a.source, a.sample)
    prompt_len = meta["prompt_len"]
    sequence = golden["sequence"][0]
    report = {"source": a.source, "sample": a.sample, "profile": a.profile, "control": a.control,
              "prompt_len": prompt_len, "golden_answer": meta["answer"], "runs": {}}

    mesh = open_p150()
    try:
        t0 = time.perf_counter()
        model, args, kv, page_table, warm = build(mesh, model_dir_for(a.source), DATA / "tt_cache" / a.source,
                                                  a.profile, a.max_seq_len, a.layers)
        report["build_seconds"], report["warm_cache"] = time.perf_counter() - t0, warm
        n = len(model.layers)
        report["layers"] = n
        apply_control(model, a.control)
        taps = Taps(rows=prompt_len, armed=False)
        taps.install(model)
        ids = golden["input/input_ids"][0]
        mm = golden.get("input/mm_token_type_ids")
        if a.control == "causal_image":
            mm = None
        from transformers import AutoConfig

        from tt_medgemma2.tt.engine import Engine

        image_token_id = AutoConfig.from_pretrained(model_dir_for(a.source)).image_token_id
        engine = Engine(mesh, model, args, kv, page_table, image_token_id)
        features = None
        if "input/pixel_values" in golden:
            features, report["vision"] = run_vision(mesh, a, golden, engine)

        def embeds(ids):
            return engine.to_device(engine.host_embeds(ids, features))

        def prefill(x, rows, all_rows=False):
            return engine.prefill(x, rows, mm, all_rows)
        embeds_golden = golden["stage/text.inputs_embeds"].reshape(-1, args.hidden_size)

        def golden_in(i):
            return embeds_golden if i == 0 else golden[f"stage/text.{i - 1}.out"].reshape(-1, args.hidden_size)

        def prefill_with(feed):
            taps.stages, taps.feed, taps.armed = {}, feed, True
            logits = prefill(engine.to_device(embeds_golden), prompt_len)
            taps.armed = False
            return logits

        if "isolated" in runs:
            prefill_with({f"text.{i}.in": golden_in(i) for i in range(n)})
            report["runs"]["isolated"] = stage_rows(taps, golden, n, args.num_experts)
        if "experts" in runs:
            feed = {}
            for i in range(n):
                feed[f"text.{i}.in"] = golden_in(i)
                feed[f"text.{i}.experts_in"] = golden[f"stage/text.{i}.experts_in"].reshape(-1, args.hidden_size)
                feed[f"text.{i}.router.dense"] = dense_routing(golden[f"stage/text.{i}.router.top_k_index"],
                                                               golden[f"stage/text.{i}.router.top_k_weights"],
                                                               args.num_experts)
            prefill_with(feed)
            report["runs"]["experts"] = [r for r in stage_rows(taps, golden, n, args.num_experts)
                                         if r["stage"].endswith(".experts")]
        if "chained" in runs:
            taps.stages, taps.feed, taps.armed = {}, {}, True
            t = time.perf_counter()
            logits = prefill(embeds(ids), prompt_len)
            seconds = time.perf_counter() - t
            taps.armed = False
            rows = stage_rows(taps, golden, n, args.num_experts)
            if n == args.num_hidden_layers or a.layers is None:
                # generate() keeps only the last position's prefill logits.
                g = golden["stage/logits"].reshape(-1, logits.shape[-1])
                got = logits[-g.shape[0]:]
                rows.append({**metric("logits", got, g).row(), "top1": top1_agreement(got, g)})
            report["runs"]["chained"] = rows
            report["chained_prefill_seconds"] = seconds
        if "golden_embeds" in runs and "input/pixel_values" in golden:
            logits = prefill_with({})
            g = golden["stage/logits"].reshape(-1, logits.shape[-1])
            got = logits[-g.shape[0]:]
            rows = stage_rows(taps, golden, n, args.num_experts)
            rows.append({**metric("logits", got, g).row(), "top1": top1_agreement(got, g)})
            report["runs"]["golden_embeds"] = rows
        if a.layers is None and "teacher" in runs:
            logits = prefill(embeds(sequence), sequence.shape[0], all_rows=True)
            g = golden["teacher_forced_logits"].reshape(-1, logits.shape[-1])
            per_pos = [pcc(logits[t], g[t]) for t in range(g.shape[0])]
            report["runs"]["teacher"] = {**metric("teacher_forced_logits", logits, g).row(),
                                         "top1": top1_agreement(logits, g),
                                         "answer_top1": top1_agreement(logits[prompt_len - 1:-1], g[prompt_len - 1:-1]),
                                         "answer_near_tie": near_tie_agreement(logits[prompt_len - 1:-1],
                                                                               g[prompt_len - 1:-1]),
                                         "min_position_pcc": min(per_pos), "positions": len(per_pos),
                                         "position_pcc": per_pos}
        if a.layers is None and "decode" in runs:
            steps = golden["step_logits"]
            logits = prefill(embeds(sequence[:prompt_len]), prompt_len)
            got = [logits[-1]]
            for t in range(1, steps.shape[0]):
                got.append(engine.decode(int(sequence[prompt_len + t - 1]), prompt_len + t - 1))
            step_pcc = [pcc(x, y) for x, y in zip(got, steps)]
            step_top1 = [int(x.argmax() == y.argmax()) for x, y in zip(got, steps)]
            step_near_tie = [near_tie_agreement(x[None], y[None]) for x, y in zip(got, steps)]
            step_gap = [float(y.max() - y[x.argmax()]) for x, y in zip(got, steps)]
            # Free greedy from the same prefill.
            logits = prefill(embeds(sequence[:prompt_len]), prompt_len)
            tokens, nxt = [], int(logits[-1].argmax())
            t = time.perf_counter()
            for s in range(steps.shape[0]):
                tokens.append(nxt)
                if s + 1 < steps.shape[0]:
                    nxt = int(engine.decode(nxt, prompt_len + s).argmax())
            decode_seconds = time.perf_counter() - t
            want = sequence[prompt_len:].tolist()
            prefix = next((k for k, (x, y) in enumerate(zip(tokens, want)) if x != y), min(len(tokens), len(want)))
            report["runs"]["decode"] = {"step_pcc": step_pcc, "min_step_pcc": min(step_pcc),
                                        "step_top1": step_top1, "step_near_tie": step_near_tie,
                                        "step_golden_gap": step_gap, "greedy_tokens": tokens, "golden_tokens": want,
                                        "greedy_prefix_match": prefix, "eager_decode_seconds": decode_seconds}
        ttnn.synchronize_device(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}))


if __name__ == "__main__":
    main()
