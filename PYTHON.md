# Python API: MedGemma 2 (Gemma-4 26B-A4B architecture) on Blackhole

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


Use this API from Python code (a pipeline, a notebook, an evaluation script). You do not need the HTTP server: the
server calls this API, so `POST /predict` returns exactly what `model(...).to_dict()` returns, plus the server's own
timings.

The default checkpoint is the gated `google/medgemma-2-26B-A4B-it` at commit `7b3cfd24a9016d61812993108993b225c840f38e`.
Accept its Health AI Developer Foundations terms on its model page and log in to Hugging Face before the first call.
`MEDGEMMA2_SOURCE=gemma4` selects the public `google/gemma-4-26B-A4B-it`, the same architecture and parameter count,
which the port was developed on.

Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.

## Install

Install the package on top of an environment that already has `ttnn` (a tt-metal `python_env` at
`18b718f8cc9c9f15ecec754e28489d1dc915dd81`, v0.81.0-rc1, or the tt-model container). From the root of the model
repository (the directory that holds `pyproject.toml` and `code/`):

```bash
pip install -e .                        # the Python API
pip install -e ".[server,test]"         # + the HTTP server and the tests
```

The pip project is the repository's top-level `pyproject.toml`; it installs the package from `code/tt_medgemma2`.
The Gemma-4 image processor imports `torchvision`; install the build that matches your `torch`.

| You want to run | Extras |
|---|---|
| the Python API | none |
| the HTTP server (`tt_medgemma2.server.app`, see `SERVING.md`) | `server` |
| host tests (no device): `PYTHONPATH=code python -m pytest -q code/tt_medgemma2/tests -m "not device"` | `server,test` |
| device tests: `PYTHONPATH=code python -m pytest -q code/tt_medgemma2/tests -m device` | `server,test` |

The `cpu_fp32` backend (the fp32 CPU reference) needs no `ttnn`. It runs the official transformers Gemma-4 modules in
float32 and streams the decoder layers from the safetensors shards, so it needs about 10 GB of RAM instead of the
103 GB the full fp32 model would take, and it takes minutes per answer.

## Quickstart

```python
from tt_medgemma2 import MedGemma2

with MedGemma2.from_pretrained(device_id=0) as model:    # weights -> HF cache, device open, warm-up
    out = model("is there evidence of an aortic aneurysm?\nAnswer with a single word or short phrase.",
                image="code/tt_medgemma2/samples/vqa_rad_test_0000.png",   # VQA-RAD test row 0, CC0-1.0
                system="You are an expert radiologist.", max_new_tokens=16)
print(out.to_dict())
```

`examples/quickstart.py` runs this snippet on a shipped sample and writes `examples/output/quickstart.json`;
`--backend cpu_fp32` runs it on the fp32 CPU reference instead of the device.

## `MedGemma2.from_pretrained(...)`

```python
MedGemma2.from_pretrained(
    model_id=None,      # HF repo of the weights; default: the MEDGEMMA2_SOURCE checkpoint ($HF_MODEL in the server)
    *,
    revision=None,      # default: the pinned commit of that checkpoint (medgemma2: 7b3cfd24a9016d61812993108993b225c840f38e)
    profile=None,       # "fast" | "accurate"; default $MEDGEMMA2_PROFILE, then "accurate"
    backend=None,       # "tt" | "cpu_fp32"; default $MEDGEMMA2_BACKEND, then "tt"
    device_id=None,     # default $TT_DEVICE_ID, then 0; one chip per process (pick it with TT_METAL_VISIBLE_DEVICES)
    weights_dir=None,   # a local snapshot; default $MEDGEMMA2_WEIGHTS_DIR, then the HF snapshot
    warmup=None,        # default: one short text prompt for two tokens ($MEDGEMMA2_WARMUP=none skips it)
) -> MedGemma2
```

What it does, in order: resolves the weights (`weights_dir`, then `$MEDGEMMA2_WEIGHTS_DIR`, then
`huggingface_hub.snapshot_download` of the pinned revision, restricted to the weights, config, tokenizer, processor
and chat-template files; with `HF_HUB_OFFLINE=1` only the local cache is read), loads the processor of that
snapshot, then builds the backend.

- `tt`: opens the chip (mesh 1x1, worker dispatch by default; `TT_DISPATCH_CORE_TYPE=eth` selects Ethernet
  dispatch), builds tt-metal's Gemma-4 text model (`models/demos/gemma4`) with the profile's precision and this
  package's vision tower. Each request captures its own decode trace and releases it when it ends. Converted device
  weights are cached under
  `$MEDGEMMA2_CACHE/<revision>/<precision>` (default `~/.cache/tt_medgemma2/tt_cache`); the first start on new
  weights converts every layer, later starts read the cache. If any step after the device opens fails, the device is
  closed before the error is raised; there is no CPU fallback.
- `cpu_fp32`: the streaming fp32 CPU reference described under Install.

The serving profiles map to device precisions (`tt_medgemma2.api.PROFILES`, rows in `tt_medgemma2/tt/model.py`):

| profile | device precision |
|---|---|
| `accurate` (default) | every matmul weight in bfloat8_b; router, LM head and embedding in bf16 |
| `fast` | the 128 experts per layer in bfloat4_b, the other weights as `accurate` |

The table gives the weight formats. `accurate` also runs several ops at higher math precision than `fast`
([docs/PERFORMANCE.md](https://github.com/1c99/medgemma-2-p150/blob/main/docs/PERFORMANCE.md#precision-profiles)).

`MedGemma2.MODEL_NAME`, `ENV_PREFIX`, `DEFAULT_PROFILE`, `DEFAULT_SOURCE`, `MAX_NEW_TOKENS` and `MAX_IMAGE_PIXELS`
hold the defaults; `tt_medgemma2.SOURCES` maps each source name to its repo and revision.

## Warm-up

With the default warm-up, `from_pretrained` runs one short text prompt for two tokens before it returns, so the
first call does not pay for the kernel compile of the text path. An image prompt also runs the vision tower; its
kernels compile on the first image call.

## Call: `model(prompt, image=None, *, system=None, messages=None, max_new_tokens=None)`

- `prompt`: the user's text. `image`: a path, bytes, a PIL image or an HxWx3 uint8 array; PNG or JPEG, 8 bits per
  channel, at most `MEDGEMMA2_MAX_IMAGE_PIXELS` pixels (default 40000000); at most one per call. The snapshot's processor maps
  it to at most 1120 image tokens for MedGemma 2 (280 for Gemma-4). `system`: an optional system prompt.
- `messages`: instead of `prompt`/`image`/`system`, a chat in the processor's format: an optional system message
  first, then user and assistant turns alternating from user and ending with user; content a string or a list of
  `{"type": "text", "text": ...}` and `{"type": "image", "image": ...}` parts.
- `max_new_tokens`: 1 to 1024 (default 64); prompt plus generated tokens at most 4096 on `tt`.

Decoding is greedy and stops at an end-of-sequence id of the snapshot's `generation_config.json`. Bad inputs raise
`tt_medgemma2.api.InputError` (a `ValueError`; the server answers 400). NaN or inf in the logits raises
`tt_medgemma2.api.NonFiniteOutput`, which names the output (the server answers 500).

## Output

`MedGemma2Output`: `text` (decoded, special tokens removed), `token_ids` (generated ids, the stop token included),
`finish_reason` (`stop` or `length`), `prompt_tokens`, `backend`, `profile`, `weights` (`repo@revision`) and
`timing_ms` (`preprocess`, the engine's own stages, `generate`, `postprocess`, `model_total`, milliseconds).
`to_dict()` is the `/predict` body:

```json
{"model": "medgemma-2-p150", "weights": "google/medgemma-2-26B-A4B-it@7b3cfd24a9016d61812993108993b225c840f38e",
 "backend": "tt", "profile": "accurate", "text": "...", "token_ids": ["..."], "finish_reason": "stop",
 "usage": {"prompt_tokens": "...", "completion_tokens": "...", "total_tokens": "..."},
 "timing_ms": {"preprocess": "...", "generate": "...", "postprocess": "...", "model_total": "..."}}
```

## Lifetime and information

- `model.close()` closes the chip (releases the decode trace first); idempotent. `with` calls it for you.
- `model.info`: backend, profile, the precision row of the profile, weights (repo, revision), warm-up time, limits
  and the stop token ids. `model.device_info`: backend, arch, mesh shape, the dispatch mode and compute grid the chip
  opened with, whether decode is traced, and the host CPU kernels (`host_kernels`).
- On x86, importing `tt_medgemma2` selects the package's canonical CPU kernels (ATen AVX2, MKL's AVX2 branch in strict
  mode) and `from_pretrained` sets 8 torch intra-op threads, so the host math (the fp32 reference, preprocessing) gives
  the same bits on every x86 host. Import the package before torch runs any CPU op: a process whose torch already
  chose other kernels is refused.
- One model per process per chip. Calls are not thread-safe; the server serializes them with a lock. A process keeps
  the chip held until it exits, so do not start a server from a process that has opened the device.

## Tests

From the repository root, with `code/` on `PYTHONPATH` (or the package installed):

- Host, no device and no real weights: `python -m pytest -q code/tt_medgemma2/tests -m "not device"`. The API tests
  run the `cpu_fp32` backend on a tiny random Gemma-4 checkpoint built by `conftest.py`; the server tests run the app
  with a stub model; the session tests run the device lifecycle against a fake `ttnn`.
- Device (one p150): `python -m pytest -q code/tt_medgemma2/tests -m device`, under the card lock on a shared host.
- The v1 frozen gates are not part of the public release; accuracy check v2 results are in `docs/ACCURACY.md`.

## Limits

- Batch 1, one chip, one image per call, 4096 tokens of prompt plus output, greedy decoding only.
- Device outputs differ from the fp32 CPU reference: an answer whose two most likely tokens are close can change.
- MedGemma 2 and Gemma-4 have separate gates, each frozen on its own weights.
- Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.
