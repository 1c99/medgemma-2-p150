# Changelog

All notable changes to medgemma-2-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.3] - 2026-12-31

### Added

- Evidence that published numbers already rest on: the `fast` VQA-RAD decode trace of the 2026-12-12 run (the
  1119-token prefill row of `docs/PERFORMANCE.md`) and the record of the v0.2.1 served smoke of 2026-12-23 (first and
  second start times and tt weight cache sizes), under `packaging/evidence/p150/wavefive-r7-9700x/`.

### Fixed

- `docs/ACCURACY.md` said the fp32 reference defect did not enter the bf16 envelope (`e_ref`). It did: `e_ref` is
  measured from the fp32 reference and changes on 34 of 64 rows in the re-score. No result or verdict changes.
- The `accurate` precision change was described as shipped in "the release before this one"; it first shipped in v0.1.3.
- README and model card said that on every other row the re-scored verdict is the same. That holds for the other samples
  only: in the post-fix re-score the valid `accurate` `first_pcc` row of the PARTIAL sample changes PASS -> FAIL.
- `patches/README.md`, `SERVING.md` and `NOTICE` said two attributes of the tt-metal gemma4 modules are replaced at run
  time; there are more. `SERVING.md` and `PYTHON.md` said the decode trace is captured at start; each request captures
  it. `PYTHON.md` says the two profiles also differ in math precision.
- `docs/PERFORMANCE.md` no longer says it is a copy of the model card; `SERVING.md` says the smoke test's reference
  files are not shipped and drops stale "not run" notes; `NOTICE` and a `tt-model.yaml` comment no longer name files
  that are not in this repository.

### Changed

- `__version__` is 0.2.3, equal to the release tag. Two files under `code/` changed: `tt_medgemma2/__init__.py` (the
  version) and `PYTHON.md`. The container image is still the one built for 0.2.2, whose `__version__` and /info report
  0.2.1; the model card says so.

## [0.2.2] - 2026-12-27

### Changed

- The container package ships only the tt-metal files it uses; same outputs bit for bit (both profiles); older
  revisions still hold the removed files.
- Port code unchanged from 0.2.1, so `__version__` and /info report 0.2.1.
- docs: NOTICE now carries tt-metal's NOTICE lines and the adapted files' copyright lines (Apache-2.0 section 4(d)).
- Docs wording only: the machine the numbers were measured on is now called "the test PC". No code, number or link changed.

### Fixed

- Model card `related`: it also links `cosmos3-edge-policy-p150`, which went on the Hugging Face Hub after 0.2.1 was
  released.

## [0.2.1] - 2026-12-23

### Added

- The corrected-reference re-score of both runs, scored 2026-12-23, a separate result that does not replace the
  recorded one: `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/corrected-reference-2026-12-23/` (First
  complete run (the recorded result), re-scored: FAIL, 28 of 64 rows pass (PARTIAL); Post-fix measurement, re-scored:
  FAIL, 36 of 64 rows pass (PARTIAL); `docs/ACCURACY.md`, section "Reference defect found after the release").
- `docs/V2_REFERENCE_FIX_PREREG.md`: the procedure for re-scoring the accuracy check v2 runs against corrected fp32
  references, written down before any re-score, and its script `code/scripts/cleanroom_v2_reffix.py`. The README's
  Accuracy section, `docs/ACCURACY.md` and the model card say what the defect was and that the recorded results stay.

### Fixed

- Container package: the tt weight cache now goes to the host folder that tt-model mounts at `/tensor-cache`
  (`MEDGEMMA2_CACHE=/tensor-cache` in the serve environment of both profiles). In 0.2.0 it went to the container's
  writable layer, so every start converted the weights again and `tt-model stop` deleted the cache. The model card's
  disk note and first-start line and `SERVING.md` now describe what the container does. The start times they give were
  measured with the weights already downloaded and the device kernel cache already partly built by earlier runs; on a
  new machine the first start also compiles the device kernels and can take longer.
- The fp32 CPU reference builder (`code/tt_medgemma2/reference/streaming.py`) built the streamed model from the
  checkpoint's configuration, which says bfloat16, so `embed_scale`, a value that is not stored in the checkpoint,
  stayed in bfloat16 in the fp32 reference. It now builds the model in the requested dtype, as
  `from_pretrained(dtype=...)` does; bfloat16 builds are unchanged. Host tests:
  `code/tt_medgemma2/tests/test_streaming_reference.py`. The device code is unchanged.
- Model card `related`: it also links `fast-foundationstereo-p150`, which went on the Hugging Face Hub after 0.2.0 was
  released.

## [0.2.0] - 2026-12-18

### Added

- Accuracy check v2 results from the test PC's p150a: every row with its numbers in
  [docs/ACCURACY.md](docs/ACCURACY.md), the evidence in `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/` and
  the reference manifest `eval/v2/reference_manifest.v2.json`.
- The post-fix measurement of the changed `accurate` profile, a separate run of the same check that does not replace
  the verdict: `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.2026-12-18-fix.json`
  (`cleanroom-v2/NOTE.md`).
- The root-cause record of the `accurate` profile's drift from fp32, with its per-layer and per-op records:
  `packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/rootcause/`.

### Changed

- The README's Validation section is now an Accuracy section, and `docs/VALIDATION.md` points to `docs/ACCURACY.md`.
- The README speed table, the model card and `docs/PERFORMANCE.md` give `accurate` as measured on 2026-12-18 with the
  0.1.3 `accurate` change (`packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/`): traced decode 24.2
  ms per token (41.3 tok/s), time to first token on the VQA-RAD image prompt 4015 ms. `fast` still reads the earlier
  run. The time-to-first-token row of the before/after table in `docs/PERFORMANCE.md` now reads the same field as the
  README row (`stages_ms.model_total`: 3640 and 4015 ms; it read `stages_ms.e2e`: 3646 and 4022 ms).

## [0.1.3] - 2026-12-18

### Added

- Development tooling, not used by the package at run time: `code/scripts/rootcause_cpu.py`, `rootcause_device.py` and
  `rootcause_table.py`, the per-layer and per-op comparison with fp32 and bf16 CPU that located the `accurate` change
  below, and its host tests (`code/tt_medgemma2/tests/test_accurate_host.py`).
- The speed records `docs/PERFORMANCE.md` cites for the cost of that change, in
  `packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/` (the earlier settings under `old/`).

### Changed

- `accurate` profile: higher-precision math where it lost precision against fp32. The MoE prefill matmuls now
  accumulate in fp32 (they ran HiFi4 already); the dense QKV, output-projection and shared-MLP matmuls, the one-token
  RMSNorms (the seven of each decoder layer, the router norm, the final norm), the LM head and decode attention run at
  HiFi4 with fp32 accumulation (`code/tt_medgemma2/tt/accurate.py`, installed by `tt/model.py` `build`, so the Python
  API, the server and every script use it). The decode per-head norms stay as upstream has them. `fast` is unchanged.
  `MEDGEMMA2_ACCURATE_OFF` turns single settings off, for device diagnostics.
- Speed cost of that change on the test PC's p150a, measured against the earlier settings in the same session
  (`docs/PERFORMANCE.md`): traced decode about 0.2 ms more per token (24.0 to 24.2 ms), the prefill of the 1119-token
  VQA-RAD image prompt 2342 to 2710 ms (+16%). The speed tables of the README and the model card are those of the
  earlier settings.
- Container package: torch is pinned to 2.11.0 (CPU wheel), the version tt-metal 18b718f8 pins, and the image verify
  step checks it.
- Accuracy validation is still in progress; this release has no accuracy results.

### Fixed

- Model card `related`: it links every other 1c99 package published on the Hugging Face Hub on 2026-12-18
  (`gr00t-h-p150`, `cosmos-h-dreams-p150`, `nnunet-resenc-p150`, `rad-dino-p150`, `midnight-p150` and
  `totalsegmentator-p150`) and no unpublished one (the earlier list had 404 links).

## [0.1.2] - 2026-12-17

### Removed

- Not listed in the 0.1.1 entry: 0.1.1 stopped shipping the development evidence of 0.1.0 under `packaging/evidence/`
  (device test logs, per-stage and end-to-end PCC records, gate checks, served smoke tests, earlier runs). The release
  ships the speed files its docs read.

### Fixed

- `docs/PERFORMANCE.md` cited `perf/decode_profile_round3_2026-12-12.md`, which is not in this release; it now cites
  the shipped `perf/decode_device_ops.bfp4-experts.round3.json`, the record of the 4.3 and 22.2 ms it quotes.
- NOTICE names the vendored tt-med-common (`code/tt_medgemma2/_vendor/tt_med_common`).
- README and model card: they said `docs/PERFORMANCE.md` gives every speed row with its N, p90 and evidence file,
  which not every page does; they now say it gives every speed row and how it was measured.

## [0.1.1] - 2026-12-17

### Added

- `packaging/ci/suite.yaml`: the device suite, the device-test failures the card lists, and the card speed rows, for
  `tt-med ci-device` and `tt-med bench`. `packaging/ci/bench_baseline.json`: those speed rows from the test PC
  evidence, the baseline for the 15% regression check.

### Changed

- Development tooling, not used by the package at run time: the accuracy check v2 reference and gate runner
  (`code/scripts/cleanroom_v2.py`), with tt-med-common 0.2.0 vendored. Its results are not in this release.

### Fixed

- The host test of the CPU-kernel pin refusal skips on CPUs whose default kernels are already AVX2.
- The Hugging Face package ships `tt_py_test_utils_common`, which the `models/common` shims import.

## [0.1.0] - 2026-12-15

### Added

- First public release of MedGemma 2 on Tenstorrent p150a.
- TTNN port of `google/medgemma-2-26B-A4B-it` for one Tenstorrent p150a, pinned to tt-metal v0.81.0-rc1 (`18b718f8`), with the `tt` and `cpu_fp32` backends and the `fast` and `accurate` profiles.
- The public Gemma-4 26B-A4B weights through `MEDGEMMA2_SOURCE=gemma4`.
- Python API (`tt_medgemma2.MedGemma2`) and a FastAPI server with `POST /predict` and a non-streaming `POST /v1/chat/completions` subset.
- Device speed evidence from one p150a in the test PC, measured on 2026-12-11, in `packaging/evidence/p150/wavefive-r7-9700x/`.
- README in the public layout, `docs/VALIDATION.md` (accuracy validation in progress; results in v0.2), `docs/PERFORMANCE.md`, `LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `SECURITY.md` and a CI workflow for ruff and the host tests.
