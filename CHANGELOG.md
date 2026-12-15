# Changelog

All notable changes to medgemma-2-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-15

### Added

- First public release of MedGemma 2 on Tenstorrent p150a.
- TTNN port of `google/medgemma-2-26B-A4B-it` for one Tenstorrent p150a, pinned to tt-metal v0.81.0-rc1 (`18b718f8`), with the `tt` and `cpu_fp32` backends and the `fast` and `accurate` profiles.
- The public Gemma-4 26B-A4B weights through `MEDGEMMA2_SOURCE=gemma4`.
- Python API (`tt_medgemma2.MedGemma2`) and a FastAPI server with `POST /predict` and a non-streaming `POST /v1/chat/completions` subset.
- Device speed evidence from one p150a in the WAVEFIVE test PC, measured on 2026-12-11, in `packaging/evidence/p150/wavefive-r7-9700x/`.
- README in the public layout, `docs/VALIDATION.md` (accuracy validation in progress; results in v0.2), `docs/PERFORMANCE.md`, `LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `SECURITY.md` and a CI workflow for ruff and the host tests.
