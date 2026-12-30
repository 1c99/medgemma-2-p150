# Serving MedGemma 2 (Gemma-4 26B-A4B architecture) on Blackhole with tt-model-manager

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


This repo is the source of the tt-model container package `1c99/medgemma-2-p150` (`kind: tt-dit-server`, schema
5.1): `tt-model.yaml` is the manifest, `code/` the port, and `code/tt_medgemma2/server/app.py` the ASGI app uvicorn
runs. The weights are a pinned pointer to the gated `google/medgemma-2-26B-A4B-it`; they are never baked into the image,
and serving needs a Hugging Face login that has accepted their terms. `MEDGEMMA2_SOURCE=gemma4` serves the public
`google/gemma-4-26B-A4B-it` instead, the same architecture, which the port was developed on.

Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.

| item | value |
|---|---|
| tt-metal | `https://github.com/tenstorrent/tt-metal.git` @ `18b718f8cc9c9f15ecec754e28489d1dc915dd81` (v0.81.0-rc1), unpatched; the `models/demos/gemma4` files are not modified, and the `tt` backend replaces some of their functions and methods in-process when it builds the model (`tt_medgemma2/tt/model.py` `build`; `patches/README.md`) |
| weights | `google/medgemma-2-26B-A4B-it` @ `7b3cfd24a9016d61812993108993b225c840f38e`, Health AI Developer Foundations terms, gated; weights, config, tokenizer, processor and chat-template files |
| app | `tt_medgemma2.server.app:app` (uvicorn; the lifespan does weights, then device, then warm-up) |
| device recipe | `ttnn.open_mesh_device(mesh_shape=MeshShape(1, 1), trace_region_size=200000000)` with worker dispatch; `TT_DISPATCH_CORE_TYPE=eth` adds `dispatch_core_config=DispatchCoreConfig(ETH)` (`code/tt_medgemma2/tt/session.py`) |
| hardware | one Blackhole p150 (`hardware: p150`, `mesh_device: P150`, `TT_MESH_SHAPE=1x1`) |

## 1. Run on the host

### p150, `tt` backend

On a host with tt-metal built at `18b718f8` and its `python_env` active (port 20000 is the package default; on a
shared host pick a free one):

```bash
export PYTHONPATH=$PWD/code:$TT_METAL_HOME
MEDGEMMA2_BACKEND=tt MEDGEMMA2_PROFILE=accurate TT_DISPATCH_CORE_TYPE=worker \
  python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_medgemma2.server.app:app > server.log 2>&1 &
S=$!; python code/tt_medgemma2/server/smoke_test.py --url http://127.0.0.1:20000 --wait 3600 \
  --expect-backend tt --profile accurate --sample text --out smoke.json; R=$?; kill -TERM $S; wait $S; echo exit=$R
```

On a shared card, start the server under the card lock (`flock ~/.p150.lock python -m uvicorn ...`). A process holds
the chip until it exits, so never start the server from a process that has already opened the device.

Boot: weights (snapshot download at the pinned commit, or `MEDGEMMA2_WEIGHTS_DIR`), then the device open, the weight
conversion into the tt weight cache (`$MEDGEMMA2_CACHE/<revision>/<precision>`, default
`~/.cache/tt_medgemma2/tt_cache`; the first start converts all 30 layers, later starts read the cache), the vision
tower and the warm-up prompt (each request captures its own decode trace and releases it when it ends). uvicorn logs
`Application startup complete` after that. A
startup failure closes the device, raises, and uvicorn exits non-zero; there is no CPU fallback. SIGTERM closes the
chip under the model lock.

### Any machine, `cpu_fp32` backend (no device)

The fp32 CPU reference of the same weights behind the same app: the decoder layers are streamed from the shards
(about 10 GB of RAM, minutes per answer, about 52 GB of weights on disk). The smoke test compares against the
`<sample>.<source>.reference.json`, which is not in this release, so it ends with `FAIL` on that check
(`no fp32 CPU reference`); the server still answers and the other checks still run.

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[server,test]'
MEDGEMMA2_BACKEND=cpu_fp32 MEDGEMMA2_PROFILE=accurate PYTHONPATH=code \
  .venv/bin/python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_medgemma2.server.app:app &
S=$!; .venv/bin/python code/tt_medgemma2/server/smoke_test.py --url http://127.0.0.1:20000 --wait 1800 \
  --expect-backend cpu_fp32 --profile accurate --sample text --out smoke.json; R=$?; kill -TERM $S; wait $S; echo exit=$R
```

## 2. Package, serve, push

Run every `tt-model` command from this directory (`source.tt_metal` and `extra_code[].root: code` resolve against
the working directory) and point `--out` outside it.

```bash
# offline validation (no Docker, no device): must print VALID
python -c "from tt_kernel.container_manifest import load_container_manifest as L; m=L('tt-model.yaml', check_sources=True); p=m.resolve_profile(); print('VALID', m.name, m.kind, p.hardware, p.mesh_device)"

# build the image: requires amd64 + Docker
tt-model package --container tt-model.yaml --out <build dir>

# serve + smoke + stop, once per serve profile: requires amd64 + Docker + p150
HF_TOKEN=<token of an account that accepted the terms> \
  bash code/scripts/container_smoke.sh <build dir>/medgemma-2-p150 20000 --profile accurate
HF_TOKEN=... bash code/scripts/container_smoke.sh <build dir>/medgemma-2-p150 20000 --profile fast

# publish: copy the overlay files onto the staged dir, then push: requires the owner
rsync -a PYTHON.md SERVING.md tt-model.yaml pyproject.toml build_info.json examples media patches <build dir>/medgemma-2-p150/
HF_TOKEN=... tt-model push <build dir>/medgemma-2-p150 --publish
```

`tt-model package` and `container_smoke.sh` need amd64 and Docker (the smoke also a p150). Before publishing, the owner records the image in `build_info.json` (the copy in the Hugging Face
package records it). The
published README.md is generated from the `card:` block of `tt-model.yaml`.

## 3. Request and response contract

### 3.1 `POST /predict` (`application/json`; unknown fields are a 422)

| field | meaning |
|---|---|
| `prompt` | the user's text (required) |
| `image` | optional `{"data": "<base64 PNG or JPEG>", "format": "auto"}`; at most one, 8 bits per channel (16-bit and float images are a 400: window them first), at most `MEDGEMMA2_MAX_IMAGE_PIXELS` pixels (default 40000000); the processor maps it to at most 1120 image tokens (280 with the Gemma-4 weights) |
| `system` | optional system prompt |
| `max_new_tokens` | optional, 1 to 1024, default 64; prompt plus generated tokens at most 4096 |

### 3.2 `POST /v1/chat/completions` (non-streaming subset)

Accepted fields: `model` (ignored), `messages`, `max_tokens`, `temperature` (0 only). Roles `system`, `user`,
`assistant`: an optional system message first, then user and assistant alternating from user and ending with user.
Content is a string or a list of `{"type": "text"}` and `{"type": "image_url", "image_url": {"url":
"data:image/...;base64,..."}}` parts; at most one image per request. Anything else (`stream`, `n`, `tools`, sampling
parameters, remote image URLs, another turn order) is a 400, decided before the request waits for the chip. The
response is an OpenAI `chat.completion` with `usage` and `timing_ms`.

### 3.3 Response (200)

`/predict` returns `model`, `weights` (`repo@revision`), `backend`, `profile`, `text`, `token_ids` (the stop token
included), `finish_reason` (`stop` or `length`), `usage` and `timing_ms` (`preprocess`, the engine's stages,
`generate`, `postprocess`, `model_total` from the model; `decode`, `lock_wait` (time queued behind other requests for
the chip), `model_call`, `total` from the server; milliseconds). `GET /health`, `/v1/health`, `/info`, `/` and
`/v1/models` run on the event loop, not the worker threads that queue for the chip, so they answer while generations
wait. `GET /health` and `/v1/health` always answer 200 with `status` (`ok`, `starting`, `error`), `backend`,
`profile`, `device` and `error`. `GET /info` adds the precision row of the profile, the weights, the device (dispatch
type and compute grid as opened), the limits and the boot and warm-up times. `GET /v1/models` lists the weights repo.

### 3.4 Errors

400 for bad input (an image that is not an 8-bit PNG or JPEG, is truncated, or is over the pixel cap, more than one
image, an empty prompt, too many tokens, a chat field outside the subset, chat turns out of order), 413 for a body
over `MEDGEMMA2_MAX_BODY_MB` (counted as it arrives, so a chunked upload is cut off too), 422 for a `/predict` schema
error, 503 while the model starts or after a failed start, 500 for an inference failure (with its detail) or
non-finite logits (naming them).

### 3.5 Environment the app reads (lifespan only, never at import)

| variable | meaning |
|---|---|
| `HF_MODEL` | weights repo id (set by tt-model; default: the `MEDGEMMA2_SOURCE` checkpoint) |
| `MEDGEMMA2_SOURCE` | `medgemma2` (default: the gated `google/medgemma-2-26B-A4B-it`; needs an account with access) or `gemma4` (the public `google/gemma-4-26B-A4B-it`) |
| `TT_MODEL_WEIGHTS_REVISION`, then `TT_WEIGHTS_REVISION` | weights commit (default: the pinned one) |
| `MEDGEMMA2_WEIGHTS_DIR` | a local snapshot instead of the Hub |
| `MEDGEMMA2_BACKEND` | `tt` (the image pins it) or `cpu_fp32` |
| `MEDGEMMA2_PROFILE` | `accurate` (default) or `fast`; each serve profile pins it |
| `MEDGEMMA2_WARMUP` | `text` (default) or `none` |
| `MEDGEMMA2_MAX_BODY_MB` | request body limit, default 32 |
| `MEDGEMMA2_MAX_IMAGE_PIXELS` | decoded image size limit (width x height), default 40000000; read once at startup (`/info` reports it) |
| `MEDGEMMA2_CACHE` | tt weight cache root, default `~/.cache/tt_medgemma2/tt_cache` |
| `TT_MESH_SHAPE` | must be `1x1` |
| `TT_DEVICE_ID` | must be 0; choose the chip with `TT_METAL_VISIBLE_DEVICES` |
| `TT_DISPATCH_CORE_TYPE` | `worker` (default: stock Tensix dispatch, an 11 x 10 grid on a p150) or `eth`. The stock tree at `18b718f8` does not open a p150 with Ethernet dispatch, so `worker` is the default and the first fallback. Any other value is refused before the device opens. `/info` `device.dispatch` and `device.grid` report what opened |

## 4. Caveats

- MedGemma 2 and Gemma-4 each have their own device gates, frozen on their own weights. The MedGemma 2 weights and
  anything derived from them (tensor caches, goldens) must not be redistributed.
- `/predict` has no admission bound: requests queue on the device lock in the worker thread pool, one generation at
  a time. Health and info probes still answer while they queue.
- The container package sets `MEDGEMMA2_CACHE=/tensor-cache`, the host folder tt-model mounts there
  (`~/.cache/tt-model/medgemma-2-p150/tensors`), so the tt weight cache survives `tt-model stop`: the first start of
  each profile converts every layer into it, later starts read it (checked by the v0.2.1 served smoke on 2026-12-23: on the test PC's p150a, with the weights already downloaded and the device kernel cache already partly built by earlier runs (792 MB before the `fast` start, 1117 MB before the `accurate` start), the first start took 85 s for `fast` and 93 s for `accurate` until the server was ready, a second start 16 s and 25 s; the second start rewrote no cache file; on a new machine the first start also compiles the device kernels and can take longer; record, in the GitHub repository: `packaging/evidence/p150/wavefive-r7-9700x/serve/cache-smoke-2026-12-23/`). Outside
  the container the default is `~/.cache/tt_medgemma2/tt_cache`.
- vLLM serving (`kind: vllm-plugin`) is not built: it would need a registered model class that applies this
  package's precision profiles and vision tower, and an image-block prefill mask in the paged attention path.
