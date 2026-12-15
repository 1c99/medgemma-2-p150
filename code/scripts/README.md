# code/scripts

Device scripts run on the p150 host under the card lock (`flock ~/.p150.lock ...`). Every script runs the
`MEDGEMMA2_SOURCE` checkpoint (`medgemma2`, the gated MedGemma 2, by default; `gemma4`, the public Gemma-4 26B-A4B with
the same architecture).

| script | purpose | device |
|---|---|---|
| `bench.py` | stage breakdown of warm API calls (preprocess, generate and its engine sub-timings, postprocess, end to end; p50 / p99 / min / max); `--host-only` times the processor and detokenize without building a model | yes (`--host-only`: no) |
| `profile_summary.py` | device kernel time per op code from a tt-metal profiler ops CSV; with `--between start stop --json`, one decode step split by op category with weight GB/s and the DRAM roofline | no |
| `decode_profile.py` | one traced decode step: host phases, back-to-back device step time and readback (no profiler), or one replay between profiler signposts (`--device-ops`, under `python -m tracy`) | yes |
| `sparse_matmul_grid.py` | decode-shape expert sparse_matmul time, bit equality and fp32 error under the upstream and wider or deeper-K program configs, with a chosen compute kernel config (`--compute`) | yes |
| `dense_gemv_grid.py` | decode-shape dense matmuls (o_proj, shared MLP): time, bit equality and fp32 error under the default, 1D multicast (grid, K block, 16-bit or fp32 accumulation) and DRAM-sharded configs | yes |
| `make_demo.py` | renders `media/` from the shipped VQA-RAD sample through the API and records it in `media/ATTRIBUTION.md` | `tt` only |
| `container_smoke.sh` | serves one serve profile of the built package, runs `server/smoke_test.py` against it, keeps the evidence, always stops it | yes |
| `fetch_samples.sh` | downloads the upstream sources of the shipped samples (VQA-RAD test split, the Wikimedia Commons chest X-ray), sha256-checked | no |
| `check_access.sh` | HTTP status of the gated MedGemma 2 config for the local HF token (200 access, 403 not yet) | no |
| `fetch_weights.sh`, `fetch_parallel.py` | download a pinned snapshot with sha256 checks and write its tensor list | no |
| `verify_snapshot.py` | config and tensor-list differences of a snapshot from the expected files in `tt_medgemma2/configs`, and byte-identical tensors against another snapshot | no |
| `eval.py` | VQA-RAD and MedQA on the frozen splits (`eval/splits.json`), `tt` or `cpu_fp32`, resumable JSONL per backend, task and split; `compare` gives device-vs-fp32 answer agreement | `tt` only |
| `make_sample_references.py` | writes `samples/<sample>.<source>.reference.json` from the fp32 goldens of a source | no |
| `card_numbers.py` | prints the card's numbers from the committed evidence of a source | no |
| `snapshot_tensor_shapes.py` | tensor names, shapes and dtypes from the safetensors headers of a snapshot | no |
| `make_goldens.py`, `run_goldens.sh` | layer-streamed fp32 CPU goldens: per-stage prefill tensors, greedy step logits, teacher-forced logits | no |
| `build_cache.py` | converts the weights into the tt weight cache of a profile | yes |
| `run_text_stages.py`, `run_vision_stages.py` | per-stage PCC of the device text decoder and vision tower against the fp32 goldens | yes |
| `run_decode_trace.py` | traced decode against eager decode on the same tokens | yes |
| `gates.py` | freezes or checks the stage gates from run reports | no |
| `dram_probe.py` | allocatable DRAM on the card | yes |
| `p150_run.sh` | runs one device command under the card lock, with one reset and retry if the card hangs | yes |

Everything here ships in `code/` on the Hub and inside the image (`source.extra_code` lists `scripts`).
