**Research use only. Not a medical device. Not for diagnosis or treatment.**

# MedGemma 2 on Tenstorrent p150a

Google's MedGemma 2 26B-A4B mixture-of-experts vision-language model (`google/medgemma-2-26B-A4B-it`) running on one Tenstorrent Blackhole p150a, with an fp32 CPU reference backend and an HTTP server.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/medgemma-2-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/medgemma-2-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

## What it does

- Answers one text prompt with at most one image (8-bit PNG or JPEG): a 27-layer vision transformer and a 30-layer mixture-of-experts decoder (128 experts, top-8 routing), greedy decoding.
- Runs the TTNN port on the p150a (`tt`) or the fp32 transformers reference on any CPU (`cpu_fp32`), in two precision profiles: `accurate` (every matmul weight in bfloat8_b, the default) and `fast` (the experts in bfloat4_b).
- Serves `POST /predict`, a non-streaming subset of `POST /v1/chat/completions`, `GET /health` and `GET /info` with FastAPI.
- Also runs the public Gemma-4 26B-A4B weights, the same architecture, with `MEDGEMMA2_SOURCE=gemma4`.

## Results on Tenstorrent p150a

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Vision tower and its host inputs, one image, Python API stage (p50, N=5) | 1250 | 1246 | ms |
| Time to first token, Python `model(...)`, VQA-RAD sample (p50, N=5) | 3608 | 3619 | ms |
| Decode, traced, 36-token text prompt (median of 63 steps) | 43.3 | 42.0 | tok/s |

Source: [`decode_trace.medgemma2.bfp8.text_question.json`](packaging/evidence/p150/wavefive-r7-9700x/decode_trace.medgemma2.bfp8.text_question.json), [`fast/decode_trace.medgemma2.bfp4-experts.text_question.json`](packaging/evidence/p150/wavefive-r7-9700x/fast/decode_trace.medgemma2.bfp4-experts.text_question.json), [`serve/bench.accurate.image_first_token.json`](packaging/evidence/p150/wavefive-r7-9700x/serve/bench.accurate.image_first_token.json), [`serve/bench.fast.image_first_token.json`](packaging/evidence/p150/wavefive-r7-9700x/serve/bench.fast.image_first_token.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/medgemma-2-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a**.

Every speed row with its N, p90 and evidence file: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quickstart

**Install.**

```bash
git clone https://github.com/1c99/medgemma-2-p150
cd medgemma-2-p150
pip install -e ".[server]"
hf auth login    # an account that accepted the google/medgemma-2-26B-A4B-it terms
```

**Run.**

```python
from tt_medgemma2 import MedGemma2

with MedGemma2.from_pretrained(device_id=0) as model:    # backend="cpu_fp32" without a p150a
    out = model("is there evidence of an aortic aneurysm?\nAnswer with a single word or short phrase.",
                image="code/tt_medgemma2/samples/vqa_rad_test_0000.png",
                system="You are an expert radiologist.", max_new_tokens=16)
print(out.to_dict())
```

**Serve.**

```bash
MEDGEMMA2_BACKEND=tt MEDGEMMA2_PROFILE=accurate TT_DISPATCH_CORE_TYPE=worker \
  python -m uvicorn --port 20000 --lifespan on tt_medgemma2.server.app:app
```

More: [PYTHON.md](PYTHON.md) (Python API), [SERVING.md](SERVING.md) (HTTP server).

## Validation

**Accuracy validation in progress: the p150a outputs are being compared against fp32 reference outputs, using pass criteria fixed before measurement. Results will be published in v0.2.**

## Limitations

- Research use only. MedGemma 2's own limitations apply: outputs need independent clinical review. Do not use the device numbers as a MedGemma 2 accuracy benchmark.
- Batch 1 on one chip, one request at a time. At most one image per request; prompt plus generated tokens at most 4096. Greedy decoding only: no sampling, streaming, thinking mode, tool calling, audio, video or volume input.
- The weights are gated: accept the Health AI Developer Foundations terms on Hugging Face before the first run.
- The `cpu_fp32` backend streams the decoder layers from disk in about 10 GB of RAM and takes minutes per answer.
- The first start on a chip converts the weights into the tt weight cache before it serves. The package pins `TT_DISPATCH_CORE_TYPE=worker`.

## Citation

Cite the Gemma 4 technical report as its authors give it: [arXiv:2607.02770](https://arxiv.org/abs/2607.02770).
The weights are Google's [MedGemma 2](https://huggingface.co/google/medgemma-2-26B-A4B-it) post-training of
[Gemma-4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it).

## Model licence and weights

- **Weights are not in this repository and are never redistributed.** The code downloads
  [google/medgemma-2-26B-A4B-it](https://huggingface.co/google/medgemma-2-26B-A4B-it) at commit
  `7b3cfd24a9016d61812993108993b225c840f38e` from Hugging Face. Tensors derived from the weights (device weight
  caches, fp32 goldens) and the chat template are not in this repository either.
- **Upstream terms.** The checkpoint is gated and governed by the
  [Health AI Developer Foundations Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms),
  including its use restrictions. Your use of the weights, and of anything you serve with them, is governed by
  those terms. The stand-in [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)
  (`MEDGEMMA2_SOURCE=gemma4`) is Apache-2.0, with the
  [Gemma 4 license page](https://ai.google.dev/gemma/docs/gemma_4_license).
- **Download.** Accept the terms on the model page with your own Hugging Face account, then log in and download the
  pinned commit:

  ```bash
  pip install -U "huggingface_hub[cli]"
  hf auth login          # your own Hugging Face token, from the account that accepted the terms
  hf download google/medgemma-2-26B-A4B-it --revision 7b3cfd24a9016d61812993108993b225c840f38e
  hf download google/gemma-4-26B-A4B-it --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52   # optional stand-in
  ```

- **Code licence.** The code in this repository is Apache-2.0 ([LICENSE](LICENSE)); third-party attributions are in
  [NOTICE](NOTICE).
- **Data.** The two sample images are public and CC0: VQA-RAD test row 0 and a Wikimedia Commons chest X-ray.
  MedQA states no licence, so no MedQA text is shipped. See [NOTICE](NOTICE) and
  `code/tt_medgemma2/samples/README.md`.
