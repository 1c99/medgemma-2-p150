# Changelog

All notable changes to medgemma-2-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
  `tt-med ci-device` and `tt-med bench`. `packaging/ci/bench_baseline.json`: those speed rows from the WAVEFIVE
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
- Device speed evidence from one p150a in the WAVEFIVE test PC, measured on 2026-12-11, in `packaging/evidence/p150/wavefive-r7-9700x/`.
- README in the public layout, `docs/VALIDATION.md` (accuracy validation in progress; results in v0.2), `docs/PERFORMANCE.md`, `LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `SECURITY.md` and a CI workflow for ruff and the host tests.
