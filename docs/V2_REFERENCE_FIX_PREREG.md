# v2 reference fix: pre-registration (2026-12-23)

Written and committed on branch `refs-fix` before any re-score. Nothing here changes the device code, the v2 gate
code (`_vendor/tt_med_common/gates_v2.py`), K, the floors, the samples or the splits.

## 1. The defect
`code/tt_medgemma2/reference/streaming.py` `build()` made `Gemma4ForConditionalGeneration` from the snapshot config
as shipped. That config says `dtype: bfloat16`, and transformers 5.12.1 builds a model in `config.dtype`, so every
buffer made at build time without an explicit dtype is bfloat16. The non-persistent buffer
`model.language_model.embed_tokens.embed_scale` is not in the checkpoint, so `load_state_dict(assign=True)` never
replaces it. The streamed `ref_fp32` therefore scaled the token embedding by bf16(sqrt(2816)) = **53.0**, not
sqrt(2816) = **53.066** (-0.124 %), while `from_pretrained(dtype=float32)` and the device
(`tt/engine.py` `host_embeds`) use 53.066.

Buffer audit (transformers 5.12.1, both 26B-A4B snapshots, meta parameters; tiny model with hidden 72 against
`from_pretrained(dtype=float32)`, layer buffers captured while each layer is loaded):

| Buffer | Persistent | Built from the shipped config | fp32 build | Effect on ref_fp32 |
|---|---|---|---|---|
| `language_model.embed_tokens.embed_scale` | no | bf16 53.0 | fp32 53.066 | **wrong (-0.124 %)** |
| `rotary_emb.{sliding,full}_attention_inv_freq` and `_original_inv_freq` (proportional rope included) | no | fp32 | fp32, equal | none |
| `vision_tower.encoder.rotary_emb.inv_freq`, `original_inv_freq` | no | fp32 | fp32, equal | none |
| `layers.N.layer_scalar` (30) | yes | bf16 placeholder | fp32 | none: each layer's checkpoint value is loaded at its forward (strict) |
| `vision_tower.std_bias`, `std_scale` | yes | bf16 placeholder | fp32 | none: loaded from the checkpoint (a missing key raises) |
| Per-layer-input embedding scale, audio buffers | n/a | not in 26B-A4B (`hidden_size_per_layer_input` 0, no audio tower) | | none for 26B; present in E4B |

Python-float constants (`scalar_root_size`, softcap 30.0, vision `sqrt(hidden)` pooling scale) do not depend on the
build dtype. Tiny model before the fix: max |stream - official fp32| logits 0.0216; after: 0.0 (bit for bit).

`ref_bf16` is `model.to(torch.bfloat16)` (GATES_V2_PREREG section 1), so its embed_scale is bf16 53.0 by definition, as
is official bf16 (`from_pretrained(dtype=bfloat16)`). `.to(bfloat16)` also casts the rotary inv_freq buffers to bf16,
which official bf16 keeps in fp32; that follows the pre-registered definition and is not changed here.

## 2. The fix
`build()` sets `config.dtype` (and the sub-configs') to the requested dtype before it builds the model, as
`from_pretrained(dtype=...)` does. For `dtype=torch.bfloat16` this is the shipped config unchanged, so `ref_bf16` is
the same computation as before.

Host tests (`code/tt_medgemma2/tests/test_streaming_reference.py`), with a text hidden size of 72 (sqrt not a bf16 value):
- `test_fp32_build_keeps_non_persistent_buffers_in_fp32`: every non-layer buffer equals official fp32 in dtype and
  value, embed_scale is fp32 sqrt(72), and the logits equal official fp32 bit for bit. **Fails before the fix**
  (bf16 8.5 against fp32 8.4853), passes after.
- `test_bf16_build_unchanged_by_the_fp32_fix`: `build(path, bfloat16)` still has the bf16 embed_scale 8.5.
The existing tests used hidden 64 (sqrt 8, exact in bf16), which is why they passed bit for bit.

## 3. Re-score procedure (fixed now, before any result)
Script: `code/scripts/cleanroom_v2_reffix.py` (calls `cleanroom_v2.py` `refs` and `score` unchanged, paths
redirected). Run on the WAVEFIVE PC in the worktree of this branch, at this branch's commit.

0. **Self-check** (no new numbers): `score` with `REFFIX_CACHE`/`REFFIX_MANIFEST` pointing at the original references
   and manifest must reproduce the original results row for row (29 of 64 for 2026-12-17, 39 of 64 for 2026-12-18).
   If it does not, stop and report; no re-score is made.
1. **References** `cleanroom_v2_reffix.py refs`: canonical CPU environment (`refmanifest.CANONICAL_ENV`, the check in
   `refs` exits otherwise), `--jobs 1`, under `flock ~/.ram.lock` and `systemd-run MemoryMax`, the same four splits
   and samples (`gate`, `heldout`, `gate-gemma4`, `heldout-gemma4`; inputs must equal the original manifest's
   `inputs`, else stop). ref_fp32 then ref_bf16 (teacher-forced on the new ref_fp32 answer, as before), into
   `eval/cache/v2-reffix/` (git-ignored); manifest into
   `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/corrected-reference-2026-12-23/reference_manifest.v2.json`.
   The original `eval/cache/v2/` files and `eval/v2/reference_manifest.v2.json` are not written.
2. **Checks recorded** in `summary.json`: the original reference files still match their manifest; ref_bf16
   `tensor_sha256` old against new (expected: the same; any difference is reported as is); for every sample whether
   the new ref_fp32 greedy answer equals the original one, and the max |logit change| of ref_fp32.
3. **Device outputs**: the saved ones only, no device run. Each set is checked against the sha256 its original
   results file records, else that set is not scored:
   - `2026-12-17-first`: the first result, `results.json` (port commit `11f49be`), files in
     `~/ports/medgemma-2-p150/eval/cache/v2/`.
   - `2026-12-18-fix`: `results.2026-12-18-fix.json` (port commit `c6bccda`), files in the `precision-fix` worktree's
     `eval/cache/v2/fix-precision/`. The 2026-12-19 roofline L1+L3 device outputs (main) hash the same as these
     (`perf/roofline-2026-12-18/L1+L3/cleanroom-v2/results.json`), so this re-score covers them too.
4. **Score** `cleanroom_v2_reffix.py score`: the unchanged `cleanroom_v2.score` (same metrics, K = 1.5, floors,
   overrides) per set, written to `corrected-reference-2026-12-23/rescore.<set>.json` and `summary.json`, every file
   labelled `corrected-reference re-score` with the device outputs' original commit and date.
5. **A changed answer**: the saved device step logits and ref_bf16 were teacher-forced on the original ref_fp32
   answer. If a sample's new ref_fp32 answer differs from the original, its rows are marked `rescorable: false`, the set
   is `PARTIAL`, and the counts are given over the rescorable rows as well as over all rows. Those rows need device
   runs teacher-forced on the new answer; that is a separate, later step, not part of this re-score.
6. **Scored once.** Whatever it shows is reported as is. It is not re-run for a better number.

## 4. What stays as it was
- The first result **FAIL 29 of 64** (`results.json`, 2026-12-17, code `11f49be`) stays this port's v2 record as
  measured. The 2026-12-18 post-fix measurement (FAIL 39 of 64) stays as measured. The re-score is a separate, dated
  result beside them.
- No device change is chosen from the re-score. The `precision-v2b` device candidate was motivated by distances to
  the old reference; choosing it still needs a fresh, pre-registered held-out sample (GATES_V2_PREREG).
- Whether and how a re-score appears on a README or card is the owner's decision
  (`ports/V2_REFERENCE_BUFFER_AUDIT_2026-12-23.md`).
