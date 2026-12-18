# Clean-room v2: the first result and a later post-fix measurement

- **`results.json` is this port's v2 result: FAIL, 29 of 64 rows pass** (2026-12-17, port commit `11f49be`,
  first complete run, prereg sha256 `0c31c027...`). `accurate` 17 of 32, `fast` 12 of 32. It stays on record
  unchanged and nothing re-scores it.
- **`results.2026-12-18-fix.json` is a post-fix measurement of changed code, not a rerun.** Port commit `c6bccda`
  (branch `precision-fix`): the `accurate` compute row changed (`code/tt_medgemma2/tt/accurate.py`; the MoE
  prefill with fp32 accumulation, the dense matmuls at HiFi4 + fp32, the one-token norms, the LM head and decode
  SDPA at HiFi4 + fp32). Same manifest (`eval/v2/reference_manifest.v2.json`, sha256 unchanged), references, K = 1.5,
  floors and splits; only the device outputs and this results file were redirected
  (`../accurate-fix-2026-12-18/cr_device.py`; it wrote the results file to a scratch folder, copied here), so `results.json` and the device outputs it hashes are untouched.
- **Result: still FAIL, 39 of 64 rows pass** (`accurate` 27 of 32, `fast` 12 of 32). Per split, `accurate`:
  `gate` 4 -> 6 of 8, `heldout` 5 -> 7 of 8, `gate-gemma4` 4 -> 7 of 8, `heldout-gemma4` 4 -> 7 of 8.
- **`accurate` rows that still fail (d_device against the bound):** `gate.text_question_step_pcc` (0.00039 >
  0.00030), `gate.vqa_rad_test_0000_first_pcc` (0.00144 > 0.00122), `heldout.text_long_first_pcc` (0.00023 >
  0.00015), `gate-gemma4.text_question_step_pcc` (0.00704 > 0.00098), `heldout-gemma4.text_long_first_pcc`
  (0.00067 > 0.00047). Every agreement row (near_tie, prefix) passes.
- **Run:** 2026-12-18 15:18-15:22 KST under the card lock. The card did not answer at the first attempt;
  `p150_run.sh` reset it once (`../accurate-fix-2026-12-18/logs/cleanroom_v2_device.log.reset`) and the whole device
  step ran again. `device.2026-12-18-fix.log` is the log of that run.
- **`fast` is unchanged by design:** its four device output files hash the same as in `results.json`.
- **Diagnosis samples disclosed.** The change was chosen on three held-out samples that are scored here:
  `heldout` text_long and cxr_describe and `heldout-gemma4` text_long (`../accurate-fix-2026-12-18/rootcause/`).
  Those rows are therefore not an independent check of it. The `gate` and `gate-gemma4` splits were not used to
  choose anything; on them `accurate` passes 13 of 16 rows (8 of 16 in the first run).
- **Any tool that globs `results*.json` must take `results.json` as the v2 result.**
