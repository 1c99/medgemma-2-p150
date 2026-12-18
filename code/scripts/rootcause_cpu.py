"""Precision drift localisation, CPU side: per-layer hidden states of the clean-room v2 references, teacher-forced.

For each sample (split:k of cleanroom_v2_port), the ref_fp32 greedy answer is teacher-forced through the same streamed
official Gemma-4 model as the v2 references (cleanroom_v2_port.reference), in one forward over prompt + answer[:-1]:

  fp32       every decoder layer's output, the merged embeddings, the final norm and the step logits
  bf16       the same after model.to(bfloat16), with the v2 ref_bf16 kernel choice (bf16_col_major_rhs)
  bf16local  bfloat16 again, but every decoder layer (and the final norm) is fed the fp32 output of the layer before:
             each layer's own bf16 error, and the head's alone

rootcause_device.py compares the device against these. The tensors are derived from gated weights and stay in
$MEDGEMMA2_DATA/rootcause (never committed). Canonical host environment of GATES_V2_PREREG section 5.

    flock ~/.ram.lock python code/scripts/rootcause_cpu.py --samples heldout:0,heldout:1,heldout-gemma4:0
"""

from __future__ import annotations

import os

CANON = {"ATEN_CPU_CAPABILITY": "avx2", "MKL_CBWR": "AVX2,STRICT", "ONEDNN_MAX_CPU_ISA": "AVX2",
         "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"}
os.environ.update(CANON)

import argparse  # noqa: E402
import contextlib  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "scripts"))
sys.path.insert(0, str(ROOT / "code"))

import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

import cleanroom_v2_port as port  # noqa: E402

torch.set_num_threads(8)
if os.environ.get("V2_CACHE"):
    port.CACHE = Path(os.environ["V2_CACHE"])


def out_dir() -> Path:
    d = Path(os.environ["MEDGEMMA2_DATA"]) / "rootcause"
    d.mkdir(parents=True, exist_ok=True)
    return d


def stem(split: str, k: int) -> str:
    return f"{split}.{port.load_split(split).names[k]}"


@torch.inference_mode()
def run(split: str, k: int, tag: str, model) -> dict[str, torch.Tensor]:
    from tt_medgemma2.reference.goldens import extend_inputs
    from tt_medgemma2.reference.stages import StageRecorder

    s = port.load_split(split)
    dtype = torch.float32 if tag == "fp32" else torch.bfloat16
    inputs = {key: (v.to(dtype) if v.is_floating_point() else v) for key, v in port._inputs(s.source, s.names[k]).items()}
    n = inputs["input_ids"].shape[1]
    want = port._fp32(split)[f"{k}.tokens"].long()
    seq = torch.cat([inputs["input_ids"][0], want[:-1]])[None]
    handles = []
    if tag == "bf16local":
        ref = load_file(str(out_dir() / f"{stem(split, k)}.fp32.safetensors"))
        text = model.model.language_model
        nl = len(text.layers)

        def feed(i):
            src = ref["embeds"] if i == 0 else ref[f"out.{i - 1}"]

            def pre(m, args, kwargs):
                x = src.to(torch.bfloat16)[None]
                if args:
                    return (x, *args[1:]), kwargs
                return args, {**kwargs, "hidden_states": x}
            return pre
        for i in range(nl):
            handles.append(text.layers[i].register_forward_pre_hook(feed(i), with_kwargs=True))
        last = ref[f"out.{nl - 1}"].to(torch.bfloat16)[None]
        handles.append(text.norm.register_forward_pre_hook(lambda m, args: (last,)))
    ctx = port.bf16_col_major_rhs() if dtype == torch.bfloat16 else contextlib.nullcontext()
    try:
        with ctx, StageRecorder(model) as rec:
            logits = model(**extend_inputs(inputs, seq)).logits[0, n - 1:].float()
    finally:
        for h in handles:
            h.remove()
    st = rec.stages
    out = {"embeds": st["text.inputs_embeds"][0].float(), "norm": st["text.norm"][0].float(), "step_logits": logits,
           "prompt_len": torch.tensor([n])}
    i = 0
    while f"text.{i}.out" in st:
        out[f"out.{i}"] = st[f"text.{i}.out"][0].float()
        for op in ("attn", "mlp", "experts"):
            if OPS[0] and f"text.{i}.{op}" in st:
                out[f"op.{i}.{op}"] = st[f"text.{i}.{op}"].reshape(-1, st[f"text.{i}.{op}"].shape[-1]).float()
        i += 1
    return out


OPS = [False]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", default="heldout:0,heldout:1,heldout-gemma4:0")
    ap.add_argument("--tags", default="fp32,bf16,bf16local")
    ap.add_argument("--ops", action="store_true", help="also keep every layer's attention, shared-MLP and expert output")
    a = ap.parse_args()
    OPS[0] = a.ops
    from tt_medgemma2.host_kernels import pin
    from tt_medgemma2.reference.streaming import build

    pin()
    samples = [(x.split(":")[0], int(x.split(":")[1])) for x in a.samples.split(",")]
    for tag in a.tags.split(","):
        dtype = torch.float32 if tag == "fp32" else torch.bfloat16
        loaded = {}
        for split, k in samples:
            src = port.SOURCE_OF[split]
            if src not in loaded:
                loaded.clear()
                gc.collect()
                stream = build(port.weights(src), dtype)
                if dtype == torch.bfloat16:
                    stream.model.to(torch.bfloat16)
                loaded[src] = stream.model
            t = time.perf_counter()
            out = run(split, k, tag, loaded[src])
            path = out_dir() / f"{stem(split, k)}.{tag}.safetensors"
            save_file({key: v.contiguous() for key, v in out.items()}, str(path))
            print(json.dumps({"sample": stem(split, k), "tag": tag, "rows": int(out["embeds"].shape[0]),
                              "steps": int(out["step_logits"].shape[0]), "seconds": round(time.perf_counter() - t, 1)}),
                  flush=True)


if __name__ == "__main__":
    main()
