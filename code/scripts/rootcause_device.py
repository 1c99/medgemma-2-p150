"""Precision drift localisation, device side: the same samples as rootcause_cpu.py, on the p150, per compute row.

One process per weight source opens the card once (the production session of the API, `accurate` weights, eager
decode) and runs every requested row of `tt/accurate.py` by switching the active row between runs (the rows change
only compute kernel configs, never a weight). Per row and sample:

  local   each decoder layer fed the fp32 output of the layer before (rootcause_cpu.py fp32), prompt rows
  chain   the served prefill (device vision, device embedding, image-block mask) with every layer read back
  steps   prefill + eager KV decode of the ref_fp32 answer: the logits of every step against the v2 ref_fp32 logits

Error of a hidden state: ||dev - fp32|| / ||fp32|| over the prompt rows (and the last prompt row alone), without the
residual channels that carry more than 5% of the fp32 energy. Logits: 1 - PCC (as clean-room v2), KL(fp32 || dev),
top-1 against the ref_fp32 tokens. bf16 CPU numbers come from the same files (rootcause_cpu.py bf16 / bf16local) and
the v2 ref_bf16 logits.

    p150_run.sh log python code/scripts/rootcause_device.py --source medgemma2 --samples heldout:0,heldout:1 \
        --rows old,new --out $EV/rootcause/medgemma2.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "scripts"))
sys.path.insert(0, str(ROOT / "code"))

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

import cleanroom_v2_port as port  # noqa: E402

if os.environ.get("V2_CACHE"):
    port.CACHE = Path(os.environ["V2_CACHE"])

NEW = ("norm", "head_norm", "lm_head", "sdpa_decode")


GELU_TANH = [False]


def gelu_knob() -> None:
    """`+gelu_tanh`: the MLP and expert GELU in the tanh form the checkpoint names (ttnn GeluVariant.Tanh) instead of
    upstream's exact erf form (Accurate). Diagnostic only."""
    import ttnn
    import models.demos.gemma4.tt.experts.operations as ops
    import models.demos.gemma4.tt.shared_mlp as mlp

    for mod in (ops, mlp):
        if not hasattr(mod.gelu_variant, "__wrapped__"):
            up = mod.gelu_variant

            def pick(_up=up):
                return ttnn.GeluVariant.Tanh if GELU_TANH[0] else _up()
            pick.__wrapped__ = up
            mod.gelu_variant = pick


def row(spec: str):
    """old | new | new-<field> | new+<field>[+<field>...] | old+<field>...; `+gelu_tanh` is a probe-only knob."""
    from tt_medgemma2.tt import accurate

    base, *mods = spec.replace("-", " -").replace("+", " +").split()
    r = accurate.Row() if base == "old" else accurate.Row(**{f: True for f in NEW})
    GELU_TANH[0] = "+gelu_tanh" in mods
    for m in mods:
        if m != "+gelu_tanh":
            r = replace(r, **{m[1:]: m[0] == "+"})
    return r


def herr(dev: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor) -> float:
    d, g = dev[:, mask], ref[:, mask]
    return float((d - g).norm() / g.norm().clamp_min(1e-12))


def logit_metrics(steps: torch.Tensor, ref: torch.Tensor, tokens: list[int]) -> dict:
    from tt_medgemma2.compare import pcc

    p = [1 - pcc(x, y) for x, y in zip(steps, ref)]
    kl = [float(torch.nn.functional.kl_div(torch.log_softmax(x.double(), -1), torch.log_softmax(y.double(), -1),
                                           log_target=True, reduction="sum")) for x, y in zip(steps, ref)]
    top1 = [int(int(x.argmax()) == t) for x, t in zip(steps, tokens)]
    return {"first_1mpcc": p[0], "max_1mpcc": max(p), "mean_1mpcc": sum(p) / len(p), "mean_kl": sum(kl) / len(kl),
            "top1": sum(top1), "steps": len(top1), "step_1mpcc": p}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="medgemma2")
    ap.add_argument("--samples", required=True, help="split:k list, all of --source")
    ap.add_argument("--rows", default="old,new")
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from tt_medgemma2 import MedGemma2
    from tt_medgemma2.host_kernels import pin
    from tt_medgemma2.tt import accurate
    from tt_medgemma2.tt.engine import Request
    from tt_medgemma2.tt.taps import Taps

    pin()
    data = Path(os.environ["MEDGEMMA2_DATA"]) / "rootcause"
    samples = [(x.split(":")[0], int(x.split(":")[1])) for x in a.samples.split(",")]
    assert all(port.SOURCE_OF[s] == a.source for s, _ in samples), "one weight source per process"
    t0 = time.perf_counter()
    model = MedGemma2.from_pretrained(backend="tt", profile=a.profile, weights_dir=port.weights(a.source), warmup=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        engine = model._runner.__self__.engine
        engine.release_trace()
        gelu_knob()
        tt = engine.model
        nl = len(tt.layers)
        taps = Taps(rows=0, armed=False)
        taps.install(tt)
        print(json.dumps({"build_seconds": time.perf_counter() - t0, "layers": nl}), flush=True)
        prep = {}
        for split, k in samples:
            s = port.load_split(split)
            name = s.names[k]
            inputs = port._inputs(s.source, name)
            r = Request.from_batch(inputs)
            feats = engine.image_features(r) if r.has_image else None
            stem = f"{split}.{name}"
            cpu = {t: load_file(str(data / f"{stem}.{t}.safetensors")) for t in ("fp32", "bf16", "bf16local")}
            n = r.input_ids.shape[0]
            assert int(cpu["fp32"]["prompt_len"]) == n
            e = sum(cpu["fp32"][f"out.{i}"][:n].double().pow(2).sum(0) for i in range(nl))
            mask = (e / e.sum()) <= 0.05
            v2f, v2b = port._fp32(split), load_file(str(port.CACHE / f"{split}.bf16.safetensors"))
            want = v2f[f"{k}.tokens"].long().tolist()
            prep[(split, k)] = (stem, r, feats, cpu, n, mask, v2f[f"{k}.step_logits"], v2b[f"{k}.step_logits"], want)
            bf = {"chain_all": [herr(cpu["bf16"][f"out.{i}"][:n], cpu["fp32"][f"out.{i}"][:n], mask) for i in range(nl)],
                  "chain_last": [herr(cpu["bf16"][f"out.{i}"][n - 1:n], cpu["fp32"][f"out.{i}"][n - 1:n], mask)
                                 for i in range(nl)],
                  "local": [herr(cpu["bf16local"][f"out.{i}"][:n], cpu["fp32"][f"out.{i}"][:n], mask) for i in range(nl)],
                  "ops": {key[3:]: herr(cpu["bf16local"][key][:n], cpu["fp32"][key][:n], slice(None))
                          for key in cpu["fp32"] if key.startswith("op.") and key in cpu["bf16local"]},
                  "logits": logit_metrics(v2b[f"{k}.step_logits"], v2f[f"{k}.step_logits"], want),
                  "outlier_channels": int((~mask).sum())}
            with a.out.open("a") as f:
                f.write(json.dumps({"sample": stem, "row": "bf16_cpu", **bf}) + "\n")
        for spec in a.rows.split(","):
            accurate._active = row(spec)
            for split, k in samples:
                stem, r, feats, cpu, n, mask, ref_steps, _, want = prep[(split, k)]
                t = time.perf_counter()
                fp = cpu["fp32"]
                taps.rows = n
                # each layer on the fp32 input of the layer before
                taps.stages, taps.feed, taps.armed = {}, {f"text.{i}.in": (fp["embeds"] if i == 0 else fp[f"out.{i - 1}"])[:n]
                                                         for i in range(nl)}, True
                engine.prefill(engine.to_device(fp["embeds"][:n]), n, r.mm_token_type_ids)
                taps.armed = False
                local = [herr(taps.stages[f"text.{i}.out"], fp[f"out.{i}"][:n], mask) for i in range(nl)]
                ops = {f"{i}.{op}": herr(taps.stages[f"text.{i}.{op}"], fp[f"op.{i}.{op}"][:n], slice(None))
                       for i in range(nl) for op in ("attn", "mlp", "experts")
                       if f"op.{i}.{op}" in fp and f"text.{i}.{op}" in taps.stages}
                # served prefill, chained
                taps.stages, taps.feed, taps.armed = {}, {}, True
                first = engine.prefill(engine.to_device(engine.host_embeds(r.input_ids, feats)), n, r.mm_token_type_ids)[-1]
                taps.armed = False
                chain_all = [herr(taps.stages[f"text.{i}.out"], fp[f"out.{i}"][:n], mask) for i in range(nl)]
                chain_last = [herr(taps.stages[f"text.{i}.out"][n - 1:n], fp[f"out.{i}"][n - 1:n], mask) for i in range(nl)]
                steps = [first] + [engine.decode(int(tok), n + j) for j, tok in enumerate(want[:-1])]
                rec = {"sample": stem, "row": spec, "fields": {f.name: getattr(accurate._active, f.name)
                                                               for f in fields(accurate._active)},
                       "chain_all": chain_all, "chain_last": chain_last, "local": local, "ops": ops,
                       "logits": logit_metrics(torch.stack([x.float().reshape(-1) for x in steps]), ref_steps, want),
                       "seconds": time.perf_counter() - t}
                with a.out.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                lg = rec["logits"]
                print(f"{spec:28s} {stem:28s} L{nl - 1} chain {chain_last[-1]:.4f} local max {max(local):.4f} "
                      f"first {lg['first_1mpcc']:.5f} max {lg['max_1mpcc']:.5f} kl {lg['mean_kl']:.4f} "
                      f"top1 {lg['top1']}/{lg['steps']}", flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    main()
