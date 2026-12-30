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
| Vision tower and its host inputs, one image, Python API stage (p50, N=5) | 1250 | 1274 | ms |
| Time to first token, Python `model(...)`, VQA-RAD sample (p50, N=5) | 3608 | 4015 | ms |
| Decode, traced, 36-token text prompt (median of 63 steps) | 43.3 | 41.3 | tok/s |

Source: [`accurate-fix-2026-12-18/bench.accurate.image_first_token.json`](packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/bench.accurate.image_first_token.json), [`accurate-fix-2026-12-18/decode_trace.medgemma2.bfp8.text_question.json`](packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/decode_trace.medgemma2.bfp8.text_question.json), [`fast/decode_trace.medgemma2.bfp4-experts.text_question.json`](packaging/evidence/p150/wavefive-r7-9700x/fast/decode_trace.medgemma2.bfp4-experts.text_question.json), [`serve/bench.fast.image_first_token.json`](packaging/evidence/p150/wavefive-r7-9700x/serve/bench.fast.image_first_token.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/medgemma-2-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a** (it runs; accuracy is in [Accuracy](#accuracy)).

Every speed row and how it was measured: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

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

## Accuracy

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

Accuracy check v2 compares each p150a output with the fp32 output of the same model on a CPU.
The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

| profile | rows | PASS | FAIL | NO-DATA | NOT-GATED | INCONCLUSIVE |
| --- | --- | --- | --- | --- | --- | --- |
| `accurate` | 32 | 17 | 15 | 0 | 0 | 0 |
| `fast` | 32 | 12 | 20 | 0 | 0 | 0 |

Port verdict: **FAIL** (one failed row makes the port FAIL). Scored on 2026-12-17 on the test PC's p150a, code at `11f49be`. This is the first complete run of the check, of the code before the change described below, and it stays the verdict. Accuracy check v2 measures agreement with the same model in fp32 on a CPU, not clinical accuracy. This release ships the changed code; its separate measurement is in the post-fix section below. A defect in the fp32 CPU reference was found on 2026-12-23, after the previous release: the results above stay as recorded, and a re-score with corrected references is a separate result ([details](docs/ACCURACY.md#reference-defect-found-after-the-release)). Corrected-reference re-score, scored 2026-12-23, a separate result that does not replace the results above: First complete run (the recorded result), re-scored: FAIL, 28 of 64 rows pass (PARTIAL), `accurate` 16 PASS, 16 FAIL; `fast` 12 PASS, 20 FAIL; Post-fix measurement, re-scored: FAIL, 36 of 64 rows pass (PARTIAL), `accurate` 24 PASS, 8 FAIL; `fast` 12 PASS, 20 FAIL. PARTIAL: the rows of `gate-gemma4.vqa_rad_test_0000` are marked not rescorable: with the corrected reference, this sample's fp32 answer differs from the old reference's answer (the `embed_scale` error had flipped a near tie at the first step; the corrected fp32 answer is the same as the bf16 CPU answer and the p150a answer of both runs). Its saved p150a step logits were teacher-forced on the old answer, so its `step_pcc` and `near_tie` rows now compare the p150a and fp32 on different text: those verdicts are artefacts and do not measure the p150a. Its `first_pcc` and `prefix` rows need no teacher forcing and are valid. On every row of the other samples, in both runs, the verdict is the same as with the old references; in the post-fix re-score this sample's `accurate` `first_pcc` row changes PASS -> FAIL.

Rows that did not pass:

- `accurate`, gate, text_question_first_pcc: device vs fp32 0.99878, d_device 0.00122 > bound 0.0002872 (e_ref 0.0001848): **FAIL**, outside the bf16 envelope.
- `accurate`, gate, text_question_step_pcc: device vs fp32 0.99878, d_device 0.00122 > bound 0.0003022 (e_ref 0.0001948): **FAIL**, outside the bf16 envelope.
- `accurate`, gate, vqa_rad_test_0000_first_pcc: device vs fp32 0.997076, d_device 0.002924 > bound 0.001224 (e_ref 0.0008094): **FAIL**, outside the bf16 envelope.
- `accurate`, gate, vqa_rad_test_0000_step_pcc: device vs fp32 0.997076, d_device 0.002924 > bound 0.0015 (e_ref 0.0009931): **FAIL**, outside the bf16 envelope.
- `accurate`, heldout, text_long_first_pcc: device vs fp32 0.998775, d_device 0.001225 > bound 0.0001503 (e_ref 9.355e-05): **FAIL**, outside the bf16 envelope.
- `accurate`, heldout, cxr_describe_first_pcc: device vs fp32 0.998114, d_device 0.001886 > bound 0.001676 (e_ref 0.001111): **FAIL**, outside the bf16 envelope.
- `accurate`, heldout, cxr_describe_step_pcc: device vs fp32 0.995114, d_device 0.004886 > bound 0.002756 (e_ref 0.00183): **FAIL**, outside the bf16 envelope.
- `accurate`, gate-gemma4, text_question_first_pcc: device vs fp32 0.998276, d_device 0.001724 > bound 0.0009831 (e_ref 0.0006487): **FAIL**, outside the bf16 envelope.
- `accurate`, gate-gemma4, text_question_step_pcc: device vs fp32 0.991508, d_device 0.008492 > bound 0.0009831 (e_ref 0.0006487): **FAIL**, outside the bf16 envelope.
- `accurate`, gate-gemma4, vqa_rad_test_0000_first_pcc: device vs fp32 0.995165, d_device 0.004835 > bound 0.002241 (e_ref 0.001487): **FAIL**, outside the bf16 envelope.
- `accurate`, gate-gemma4, vqa_rad_test_0000_step_pcc: device vs fp32 0.995165, d_device 0.004835 > bound 0.002973 (e_ref 0.001976): **FAIL**, outside the bf16 envelope.
- `accurate`, heldout-gemma4, text_long_first_pcc: device vs fp32 0.996743, d_device 0.003257 > bound 0.0004708 (e_ref 0.0003072): **FAIL**, outside the bf16 envelope.
- `accurate`, heldout-gemma4, text_long_step_pcc: device vs fp32 0.990096, d_device 0.009904 > bound 0.007584 (e_ref 0.005049): **FAIL**, outside the bf16 envelope.
- `accurate`, heldout-gemma4, cxr_describe_first_pcc: device vs fp32 0.997262, d_device 0.002738 > bound 0.001563 (e_ref 0.001035): **FAIL**, outside the bf16 envelope.
- `accurate`, heldout-gemma4, cxr_describe_step_pcc: device vs fp32 0.99278, d_device 0.00722 > bound 0.004524 (e_ref 0.003009): **FAIL**, outside the bf16 envelope.
- `fast`, gate, text_question_first_pcc: device vs fp32 0.996001, d_device 0.003999 > bound 0.0002872 (e_ref 0.0001848): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, gate, text_question_step_pcc: device vs fp32 0.990822, d_device 0.009178 > bound 0.0003022 (e_ref 0.0001948): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, gate, vqa_rad_test_0000_first_pcc: device vs fp32 0.992518, d_device 0.007482 > bound 0.001224 (e_ref 0.0008094): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, gate, vqa_rad_test_0000_step_pcc: device vs fp32 0.989522, d_device 0.01048 > bound 0.0015 (e_ref 0.0009931): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, gate, vqa_rad_test_0000_near_tie: device vs fp32 0.666667, d_device 0.3333 > bound 0.001 (e_ref 0): **FAIL**, outside the bf16 envelope (by design: bfloat4_b (bfp4) expert weights and bfloat8_b (bfp8) weights for the other matmuls); `accurate` passes this row.
- `fast`, gate, vqa_rad_test_0000_prefix: device vs fp32 0.333333, d_device 0.6667 > bound 0.001 (e_ref 0): **FAIL**, outside the bf16 envelope (by design: bfloat4_b (bfp4) expert weights and bfloat8_b (bfp8) weights for the other matmuls); `accurate` passes this row.
- `fast`, heldout, text_long_first_pcc: device vs fp32 0.991236, d_device 0.008764 > bound 0.0001503 (e_ref 9.355e-05): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, heldout, text_long_step_pcc: device vs fp32 0.978686, d_device 0.02131 > bound 0.0125 (e_ref 0.008329): **FAIL**, outside the bf16 envelope (by design: bfloat4_b (bfp4) expert weights and bfloat8_b (bfp8) weights for the other matmuls); `accurate` passes this row.
- `fast`, heldout, cxr_describe_first_pcc: device vs fp32 0.986301, d_device 0.0137 > bound 0.001676 (e_ref 0.001111): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, heldout, cxr_describe_step_pcc: device vs fp32 0.977812, d_device 0.02219 > bound 0.002756 (e_ref 0.00183): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, gate-gemma4, text_question_first_pcc: device vs fp32 0.994788, d_device 0.005212 > bound 0.0009831 (e_ref 0.0006487): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, gate-gemma4, text_question_step_pcc: device vs fp32 0.977378, d_device 0.02262 > bound 0.0009831 (e_ref 0.0006487): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, gate-gemma4, vqa_rad_test_0000_first_pcc: device vs fp32 0.982371, d_device 0.01763 > bound 0.002241 (e_ref 0.001487): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, gate-gemma4, vqa_rad_test_0000_step_pcc: device vs fp32 0.982371, d_device 0.01763 > bound 0.002973 (e_ref 0.001976): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, gate-gemma4, vqa_rad_test_0000_near_tie: device vs fp32 0.75, d_device 0.25 > bound 0.001 (e_ref 0): **FAIL**, outside the bf16 envelope (by design: bfloat4_b (bfp4) expert weights and bfloat8_b (bfp8) weights for the other matmuls); `accurate` passes this row.
- `fast`, heldout-gemma4, text_long_first_pcc: device vs fp32 0.986431, d_device 0.01357 > bound 0.0004708 (e_ref 0.0003072): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, heldout-gemma4, text_long_step_pcc: device vs fp32 0.953612, d_device 0.04639 > bound 0.007584 (e_ref 0.005049): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, heldout-gemma4, cxr_describe_first_pcc: device vs fp32 0.986229, d_device 0.01377 > bound 0.001563 (e_ref 0.001035): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, heldout-gemma4, cxr_describe_step_pcc: device vs fp32 0.943236, d_device 0.05676 > bound 0.004524 (e_ref 0.003009): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, heldout-gemma4, cxr_describe_near_tie: device vs fp32 0.9375, d_device 0.0625 > bound 0.001 (e_ref 0): **FAIL**, outside the bf16 envelope (by design: bfloat4_b (bfp4) expert weights and bfloat8_b (bfp8) weights for the other matmuls); `accurate` passes this row.

`fast` uses bfloat4_b (bfp4) expert weights and bfloat8_b (bfp8) weights for the other matmuls, which are less precise than bf16 by design, so its rows can fall outside the bf16 envelope. Its agreement with fp32 is the `device vs fp32` value.

`accurate` also misses rows. It is not a bf16 profile: to fit the 26B-parameter model on one card, both profiles store every expert, attention and MLP weight in bfloat8_b (an 8-bit block format) or smaller. After this run a layer-by-layer comparison found where most of the extra difference from fp32 came from: math settings of the `accurate` profile, mainly matrix multiplies that added up their products in 16-bit instead of 32-bit precision. Release v0.1.3 changed them (sections below).

The speed numbers above come from separate runs, not from this check. Commit hashes on this page (for example `11f49be`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

Every row with its numbers: [docs/ACCURACY.md](docs/ACCURACY.md). Evidence: [`cleanroom-v2/results.json`](packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json), [`eval/v2/reference_manifest.v2.json`](eval/v2/reference_manifest.v2.json) (reference manifest).

### What caused the misses, and the fix

After the run above, the p150a was compared with the CPU on the same prompts, layer by layer and operation by operation, with each layer fed the exact fp32 output of the layer before. Three groups of math settings in the `accurate` profile made its answers drift further from fp32 than the bf16 CPU reference does: (1) The mixture-of-experts layers, while reading the prompt, added up their matrix products in 16-bit precision (the tt-metal model this port builds on turns 32-bit accumulation off there). This was the main source: on its own, every layer's expert output differed from fp32 five to ten times as much as the bf16 CPU reference's. (2) The attention and shared-MLP matrix multiplies ran at the library's default math fidelity (HiFi2), and while reading the prompt also added up in 16-bit precision. (3) The normalisation layers of each generated token, the LM head (which turns the last hidden state into a score for every word) and the attention of each generated token ran at the lower defaults too.

The change, first shipped in v0.1.3, runs these at the highest math fidelity (HiFi4) with 32-bit (fp32) accumulation in `accurate`; `fast` is unchanged. It applies to the whole package (Python API, server and scripts). One setting was tried and left off because it made the generated tokens worse: fp32 accumulation in the per-head norms of each generated token. On the three samples studied, the first generated token's scores now differ from fp32 a little more than the bf16 CPU reference's do; before, it was about four times as much. What is left is thought to come from the bfloat8_b weights that both profiles use; that was not changed or measured. Evidence: [`accurate-fix-2026-12-18/rootcause/README.md`](packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/rootcause/README.md).

### Post-fix measurement (separate, not the verdict)

After the run above, the cause of the misses was found and fixed (see [What caused the misses, and the fix](#what-caused-the-misses-and-the-fix)). The fixed code then went through the same check once more: the same steps, reference manifest, fp32 and bf16 references, factor and floors, scored 2026-12-18 with the code at `c6bccda` ([`cleanroom-v2/results.2026-12-18-fix.json`](packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.2026-12-18-fix.json)). It is a second, separate measurement, so it does not replace the verdict above. Its own result: **FAIL**.

| post-fix profile | rows | PASS | FAIL | NO-DATA | NOT-GATED | INCONCLUSIVE |
| --- | --- | --- | --- | --- | --- | --- |
| `accurate` | 32 | 27 | 5 | 0 | 0 | 0 |
| `fast` | 32 | 12 | 20 | 0 | 0 | 0 |

- post-fix `accurate`, gate, text_question_step_pcc: device vs fp32 0.999614, d_device 0.000386 > bound 0.0003022 (e_ref 0.0001948): **FAIL**.
- post-fix `accurate`, gate, vqa_rad_test_0000_first_pcc: device vs fp32 0.998559, d_device 0.001441 > bound 0.001224 (e_ref 0.0008094): **FAIL**.
- post-fix `accurate`, heldout, text_long_first_pcc: device vs fp32 0.999767, d_device 0.0002326 > bound 0.0001503 (e_ref 9.355e-05): **FAIL**.
- post-fix `accurate`, gate-gemma4, text_question_step_pcc: device vs fp32 0.992959, d_device 0.007041 > bound 0.0009831 (e_ref 0.0006487): **FAIL**.
- post-fix `accurate`, heldout-gemma4, text_long_first_pcc: device vs fp32 0.999335, d_device 0.000665 > bound 0.0004708 (e_ref 0.0003072): **FAIL**.
- post-fix `fast`: not changed by the fix. Its outputs are byte-identical to the first run's (the same sha256 of every output file in both results files), so its 32 rows are the same as above.
- The change was chosen by studying three samples that this check also scores: `heldout` text_long and cxr_describe, and `heldout-gemma4` text_long. Those two splits are therefore not an independent check of it. The `gate` and `gate-gemma4` splits were not used to choose anything. On the splits that were not used to find the fix (`gate`, `gate-gemma4`), post-fix `accurate` passes 13 of 16 rows.

### Speed cost of the fix

The fix makes `accurate` slower. p50 on the p150a, before (the earlier `accurate` settings, measured 2026-12-18) -> after (the fixed code, measured 2026-12-18); the speed table at the top of the README shows the fixed code:

| `accurate`, p50 | MedGemma 2 |
| --- | --- |
| Decode, one token, traced, 36-token text prompt (median of 63 steps) | 24.0 -> 24.2 ms (+0.9%) |
| Prefill, 1119-token VQA-RAD prompt with its image (N=5) | 2342.1 -> 2710.1 ms (+15.7%) |

Sources: [`accurate-fix-2026-12-18/old/decode_trace.medgemma2.bfp8.text_question.json`](packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/old/decode_trace.medgemma2.bfp8.text_question.json), [`accurate-fix-2026-12-18/old/bench.accurate.image_first_token.json`](packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/old/bench.accurate.image_first_token.json), [`accurate-fix-2026-12-18/old/bench.accurate.text_long_32.json`](packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/old/bench.accurate.text_long_32.json), [`accurate-fix-2026-12-18/decode_trace.medgemma2.bfp8.text_question.json`](packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/decode_trace.medgemma2.bfp8.text_question.json), [`accurate-fix-2026-12-18/bench.accurate.image_first_token.json`](packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/bench.accurate.image_first_token.json), [`accurate-fix-2026-12-18/bench.accurate.text_long_32.json`](packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/bench.accurate.text_long_32.json). `fast` was not changed. All rows: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Limitations

- Research use only. MedGemma 2's own limitations apply: outputs need independent clinical review. Do not use the device numbers as a MedGemma 2 accuracy benchmark.
- Batch 1 on one chip, one request at a time. At most one image per request; prompt plus generated tokens at most 4096. Greedy decoding only: no sampling, streaming, thinking mode, tool calling, audio, video or volume input.
- The weights are gated: accept the Health AI Developer Foundations terms on Hugging Face before the first run.
- The `cpu_fp32` backend streams the decoder layers from disk in about 10 GB of RAM and takes minutes per answer.
- The first start of each profile converts the weights into the tt weight cache before it serves; later starts read it. The container keeps that cache on the host, in `~/.cache/tt-model/medgemma-2-p150/tensors` (checked by the v0.2.1 served smoke on 2026-12-23: on the test PC's p150a, with the weights already downloaded and the device kernel cache already partly built by earlier runs (792 MB before the `fast` start, 1117 MB before the `accurate` start), the first start took 85 s for `fast` and 93 s for `accurate` until the server was ready, a second start 16 s and 25 s; the second start rewrote no cache file; on a new machine the first start also compiles the device kernels and can take longer). The package pins `TT_DISPATCH_CORE_TYPE=worker`.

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
