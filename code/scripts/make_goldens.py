"""Build CPU goldens for one sample request with the official transformers Gemma-4 code, layer-streamed.

  python code/scripts/make_goldens.py --model-dir <snapshot> --sample vqa_rad_test_0000 --out ~/data/medgemma-2-p150/goldens

fp32 is the default. A resident fp32 model would need 103 GB; streaming keeps the peak near 10 GB, so a host with 64 GB of RAM
runs it without bf16. --dtype bfloat16 exists only to compare against bf16 runs. On x86 the goldens run with the package's
canonical CPU kernels and thread count (tt_medgemma2/host_kernels.py), recorded in golden.json as host_kernels.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_medgemma2.host_kernels import pin  # noqa: E402
from tt_medgemma2.reference.goldens import capture, save  # noqa: E402
from tt_medgemma2.reference.streaming import build  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[1] / "tt_medgemma2" / "samples"
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def messages(request: dict) -> list[dict]:
    from PIL import Image

    user = [{"type": "text", "text": request["prompt"]}]
    if request.get("image_file"):
        user.insert(0, {"type": "image", "image": Image.open(SAMPLES / request["image_file"]).convert("RGB")})
    out = [{"role": "user", "content": user}]
    if request.get("system"):
        out.insert(0, {"role": "system", "content": [{"type": "text", "text": request["system"]}]})
    return out


def processor_inputs(model_dir: Path, request: dict) -> tuple[dict[str, torch.Tensor], object]:
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_dir)
    inputs = processor.apply_chat_template(messages(request), add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt")
    return {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}, processor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--sample", required=True, help="request name under code/tt_medgemma2/samples")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dtype", choices=sorted(DTYPES), default="float32")
    ap.add_argument("--max-new-tokens", type=int)
    a = ap.parse_args()

    host_kernels = pin()
    request = json.loads((SAMPLES / f"{a.sample}.request.json").read_text())
    inputs, processor = processor_inputs(a.model_dir, request)
    stream = build(a.model_dir, DTYPES[a.dtype])
    run = capture(stream, inputs, a.max_new_tokens or request["max_new_tokens"])
    answer = processor.decode(run.sequence[0, run.prompt_len:], skip_special_tokens=True)
    import transformers

    meta = {"sample": a.sample, "request": request, "model_dir": a.model_dir.name, "dtype": a.dtype,
            "answer": answer, "transformers": transformers.__version__, "torch": torch.__version__,
            "host": platform.machine(), "host_kernels": host_kernels, "threads": torch.get_num_threads(),
            "layer_loads": stream.stats.layer_loads, "peak_layer_bytes": stream.stats.peak_layer_bytes,
            "max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    save(run, inputs, a.out / f"{a.sample}.{a.dtype}", meta)
    print(json.dumps({k: meta[k] for k in ("sample", "answer", "dtype", "max_rss_bytes")} | {"seconds": run.seconds}))


if __name__ == "__main__":
    main()
