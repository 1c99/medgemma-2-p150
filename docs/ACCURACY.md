# MedGemma 2 on Tenstorrent p150a: accuracy

Port verdict: **FAIL**. `accurate`: 17 PASS, 15 FAIL; `fast`: 12 PASS, 20 FAIL. This is the first complete run of the check, of the code before the change described below, and it stays the verdict. Accuracy check v2 measures agreement with the same model in fp32 on a CPU, not clinical accuracy. This release ships the changed code; its separate measurement is in the post-fix section below.

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`). Scored 2026-12-17, port code at `11f49be`.

## How the check works

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

Every reference was recomputed from scratch on the test PC, which is why the evidence folder is named `cleanroom-v2`. No earlier reference, gate or result is used.

- `device vs fp32`: the metric of the p150a output against the fp32 output (for a similarity or an agreement, 1 is identical; for an error, 0 is identical).
- `d_device`: that value as a distance from a perfect match. `e_ref`: the same distance for the bf16 CPU output.
- `bound`: 1.5 x `e_ref` plus the floor of the metric's type (similarity 1e-05, agreement 0.001, relative_error 0.002, abs_unitless 0.002, abs_mm 0.1, abs_deg 0.1, psnr_db 1e-05).
- `verdict`: PASS when `d_device` is at most the bound. NO-DATA, NOT-GATED and INCONCLUSIVE rows keep their reason (notes below).
- **PASS** / **FAIL**: inside or outside the bound. A FAIL stays a FAIL.
- **NO-DATA**: the bf16 CPU reference cannot be computed, so there is no envelope. The p150a output is still compared with fp32, and that value is shown.
- **NOT-GATED**: the metric does not compare with fp32 (for example a batch run against a single run). It is reported, not judged.
- **INCONCLUSIVE**: a reference is missing or does not match its manifest.
- The port verdict is FAIL if any row fails, else INCONCLUSIVE if any row is inconclusive, else PASS if any row passes, else NO-DATA.
- Splits: `sample` is the input that ships with the port. `gate` and `heldout` are two fixed sets of cases chosen before the run. The names come from the earlier v1 check, where `gate` cases set the thresholds and `heldout` cases tested them; here both are judged by the same rule. `heldout` means kept out of that choice, not necessarily out of the model's training data. `gate-gemma4` and `heldout-gemma4` run the same prompts with the public Gemma-4 26B-A4B weights (`google/gemma-4-26B-A4B-it`), the same architecture as MedGemma 2; `gate` and `heldout` run the MedGemma 2 weights.
- Metrics by type: similarity: `text_question_first_pcc`, `text_question_step_pcc`, `vqa_rad_test_0000_first_pcc`, `vqa_rad_test_0000_step_pcc`, `text_long_first_pcc`, `text_long_step_pcc`, `cxr_describe_first_pcc`, `cxr_describe_step_pcc`; agreement: `text_question_near_tie`, `text_question_prefix`, `vqa_rad_test_0000_near_tie`, `vqa_rad_test_0000_prefix`, `text_long_near_tie`, `text_long_prefix`, `cxr_describe_near_tie`, `cxr_describe_prefix`. Each name says what is compared with fp32 (`cosine`, `pcc`: similarity, 1 is identical; `dice`, `agreement`: overlap, 1 is identical; `err`, `delta`, `nrmse`, `mm`, `deg`: an error, 0 is identical).
- Commit hashes on this page (for example `11f49be`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

`fast` uses bfloat4_b (bfp4) expert weights and bfloat8_b (bfp8) weights for the other matmuls, which are less precise than bf16 by design. A `fast` row outside the bf16 envelope keeps its FAIL; the note says whether `accurate` passes the same row.

`accurate` also misses rows. It is not a bf16 profile: to fit the 26B-parameter model on one card, both profiles store every expert, attention and MLP weight in bfloat8_b (an 8-bit block format) or smaller. After this run a layer-by-layer comparison found where most of the extra difference from fp32 came from: math settings of the `accurate` profile, mainly matrix multiplies that added up their products in 16-bit instead of 32-bit precision. Release v0.1.3 changed them (sections below).

## `accurate` profile

17 PASS, 15 FAIL.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gate | text_question_first_pcc | 0.99878 | 0.00122 | 0.0001848 | 0.0002872 | FAIL | outside the bf16 envelope |
| gate | text_question_step_pcc | 0.99878 | 0.00122 | 0.0001948 | 0.0003022 | FAIL | outside the bf16 envelope |
| gate | text_question_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| gate | text_question_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| gate | vqa_rad_test_0000_first_pcc | 0.997076 | 0.002924 | 0.0008094 | 0.001224 | FAIL | outside the bf16 envelope |
| gate | vqa_rad_test_0000_step_pcc | 0.997076 | 0.002924 | 0.0009931 | 0.0015 | FAIL | outside the bf16 envelope |
| gate | vqa_rad_test_0000_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| gate | vqa_rad_test_0000_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout | text_long_first_pcc | 0.998775 | 0.001225 | 9.355e-05 | 0.0001503 | FAIL | outside the bf16 envelope |
| heldout | text_long_step_pcc | 0.989643 | 0.01036 | 0.008329 | 0.0125 | PASS |  |
| heldout | text_long_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout | text_long_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout | cxr_describe_first_pcc | 0.998114 | 0.001886 | 0.001111 | 0.001676 | FAIL | outside the bf16 envelope |
| heldout | cxr_describe_step_pcc | 0.995114 | 0.004886 | 0.00183 | 0.002756 | FAIL | outside the bf16 envelope |
| heldout | cxr_describe_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout | cxr_describe_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| gate-gemma4 | text_question_first_pcc | 0.998276 | 0.001724 | 0.0006487 | 0.0009831 | FAIL | outside the bf16 envelope |
| gate-gemma4 | text_question_step_pcc | 0.991508 | 0.008492 | 0.0006487 | 0.0009831 | FAIL | outside the bf16 envelope |
| gate-gemma4 | text_question_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| gate-gemma4 | text_question_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| gate-gemma4 | vqa_rad_test_0000_first_pcc | 0.995165 | 0.004835 | 0.001487 | 0.002241 | FAIL | outside the bf16 envelope |
| gate-gemma4 | vqa_rad_test_0000_step_pcc | 0.995165 | 0.004835 | 0.001976 | 0.002973 | FAIL | outside the bf16 envelope |
| gate-gemma4 | vqa_rad_test_0000_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| gate-gemma4 | vqa_rad_test_0000_prefix | 0 | 1 | 1 | 1.501 | PASS |  |
| heldout-gemma4 | text_long_first_pcc | 0.996743 | 0.003257 | 0.0003072 | 0.0004708 | FAIL | outside the bf16 envelope |
| heldout-gemma4 | text_long_step_pcc | 0.990096 | 0.009904 | 0.005049 | 0.007584 | FAIL | outside the bf16 envelope |
| heldout-gemma4 | text_long_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout-gemma4 | text_long_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout-gemma4 | cxr_describe_first_pcc | 0.997262 | 0.002738 | 0.001035 | 0.001563 | FAIL | outside the bf16 envelope |
| heldout-gemma4 | cxr_describe_step_pcc | 0.99278 | 0.00722 | 0.003009 | 0.004524 | FAIL | outside the bf16 envelope |
| heldout-gemma4 | cxr_describe_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout-gemma4 | cxr_describe_prefix | 0.28125 | 0.7188 | 0.7188 | 1.079 | PASS |  |

## `fast` profile

12 PASS, 20 FAIL.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gate | text_question_first_pcc | 0.996001 | 0.003999 | 0.0001848 | 0.0002872 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| gate | text_question_step_pcc | 0.990822 | 0.009178 | 0.0001948 | 0.0003022 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| gate | text_question_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| gate | text_question_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| gate | vqa_rad_test_0000_first_pcc | 0.992518 | 0.007482 | 0.0008094 | 0.001224 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| gate | vqa_rad_test_0000_step_pcc | 0.989522 | 0.01048 | 0.0009931 | 0.0015 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| gate | vqa_rad_test_0000_near_tie | 0.666667 | 0.3333 | 0 | 0.001 | FAIL | outside the bf16 envelope (by design: bfloat4_b (bfp4) expert weights and bfloat8_b (bfp8) weights for the other matmuls); `accurate` passes this row |
| gate | vqa_rad_test_0000_prefix | 0.333333 | 0.6667 | 0 | 0.001 | FAIL | outside the bf16 envelope (by design: bfloat4_b (bfp4) expert weights and bfloat8_b (bfp8) weights for the other matmuls); `accurate` passes this row |
| heldout | text_long_first_pcc | 0.991236 | 0.008764 | 9.355e-05 | 0.0001503 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| heldout | text_long_step_pcc | 0.978686 | 0.02131 | 0.008329 | 0.0125 | FAIL | outside the bf16 envelope (by design: bfloat4_b (bfp4) expert weights and bfloat8_b (bfp8) weights for the other matmuls); `accurate` passes this row |
| heldout | text_long_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout | text_long_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout | cxr_describe_first_pcc | 0.986301 | 0.0137 | 0.001111 | 0.001676 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| heldout | cxr_describe_step_pcc | 0.977812 | 0.02219 | 0.00183 | 0.002756 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| heldout | cxr_describe_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout | cxr_describe_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| gate-gemma4 | text_question_first_pcc | 0.994788 | 0.005212 | 0.0006487 | 0.0009831 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| gate-gemma4 | text_question_step_pcc | 0.977378 | 0.02262 | 0.0006487 | 0.0009831 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| gate-gemma4 | text_question_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| gate-gemma4 | text_question_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| gate-gemma4 | vqa_rad_test_0000_first_pcc | 0.982371 | 0.01763 | 0.001487 | 0.002241 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| gate-gemma4 | vqa_rad_test_0000_step_pcc | 0.982371 | 0.01763 | 0.001976 | 0.002973 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| gate-gemma4 | vqa_rad_test_0000_near_tie | 0.75 | 0.25 | 0 | 0.001 | FAIL | outside the bf16 envelope (by design: bfloat4_b (bfp4) expert weights and bfloat8_b (bfp8) weights for the other matmuls); `accurate` passes this row |
| gate-gemma4 | vqa_rad_test_0000_prefix | 0 | 1 | 1 | 1.501 | PASS |  |
| heldout-gemma4 | text_long_first_pcc | 0.986431 | 0.01357 | 0.0003072 | 0.0004708 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| heldout-gemma4 | text_long_step_pcc | 0.953612 | 0.04639 | 0.005049 | 0.007584 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| heldout-gemma4 | text_long_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout-gemma4 | text_long_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout-gemma4 | cxr_describe_first_pcc | 0.986229 | 0.01377 | 0.001035 | 0.001563 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| heldout-gemma4 | cxr_describe_step_pcc | 0.943236 | 0.05676 | 0.003009 | 0.004524 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| heldout-gemma4 | cxr_describe_near_tie | 0.9375 | 0.0625 | 0 | 0.001 | FAIL | outside the bf16 envelope (by design: bfloat4_b (bfp4) expert weights and bfloat8_b (bfp8) weights for the other matmuls); `accurate` passes this row |
| heldout-gemma4 | cxr_describe_prefix | 0.34375 | 0.6562 | 0.7188 | 1.079 | PASS |  |

## What caused the misses, and the fix

After the run above, the p150a was compared with the CPU on the same prompts, layer by layer and operation by operation, with each layer fed the exact fp32 output of the layer before. Three groups of math settings in the `accurate` profile made its answers drift further from fp32 than the bf16 CPU reference does:

1. The mixture-of-experts layers, while reading the prompt, added up their matrix products in 16-bit precision (the tt-metal model this port builds on turns 32-bit accumulation off there). This was the main source: on its own, every layer's expert output differed from fp32 five to ten times as much as the bf16 CPU reference's.
2. The attention and shared-MLP matrix multiplies ran at the library's default math fidelity (HiFi2), and while reading the prompt also added up in 16-bit precision.
3. The normalisation layers of each generated token, the LM head (which turns the last hidden state into a score for every word) and the attention of each generated token ran at the lower defaults too.

The change, first shipped in v0.1.3, runs these at the highest math fidelity (HiFi4) with 32-bit (fp32) accumulation in `accurate`; `fast` is unchanged. It applies to the whole package (Python API, server and scripts). One setting was tried and left off because it made the generated tokens worse: fp32 accumulation in the per-head norms of each generated token. On the three samples studied, the first generated token's scores now differ from fp32 a little more than the bf16 CPU reference's do; before, it was about four times as much. What is left is thought to come from the bfloat8_b weights that both profiles use; that was not changed or measured. Evidence: [`accurate-fix-2026-12-18/rootcause/README.md`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/rootcause/README.md).

## Post-fix measurement (separate, not the verdict)

After the run above, the cause of the misses was found and fixed (see [What caused the misses, and the fix](#what-caused-the-misses-and-the-fix)). The fixed code then went through the same check once more: the same steps, reference manifest, fp32 and bf16 references, factor and floors, scored 2026-12-18 with the code at `c6bccda` ([`cleanroom-v2/results.2026-12-18-fix.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.2026-12-18-fix.json)). It is a second, separate measurement, so it does not replace the verdict above. Its own result: **FAIL**.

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

### `accurate` profile, post-fix

27 PASS, 5 FAIL.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gate | text_question_first_pcc | 0.999729 | 0.0002708 | 0.0001848 | 0.0002872 | PASS |  |
| gate | text_question_step_pcc | 0.999614 | 0.000386 | 0.0001948 | 0.0003022 | FAIL | outside the bf16 envelope |
| gate | text_question_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| gate | text_question_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| gate | vqa_rad_test_0000_first_pcc | 0.998559 | 0.001441 | 0.0008094 | 0.001224 | FAIL | outside the bf16 envelope |
| gate | vqa_rad_test_0000_step_pcc | 0.998559 | 0.001441 | 0.0009931 | 0.0015 | PASS |  |
| gate | vqa_rad_test_0000_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| gate | vqa_rad_test_0000_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout | text_long_first_pcc | 0.999767 | 0.0002326 | 9.355e-05 | 0.0001503 | FAIL | outside the bf16 envelope |
| heldout | text_long_step_pcc | 0.991175 | 0.008825 | 0.008329 | 0.0125 | PASS |  |
| heldout | text_long_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout | text_long_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout | cxr_describe_first_pcc | 0.998934 | 0.001066 | 0.001111 | 0.001676 | PASS |  |
| heldout | cxr_describe_step_pcc | 0.997327 | 0.002673 | 0.00183 | 0.002756 | PASS |  |
| heldout | cxr_describe_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout | cxr_describe_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| gate-gemma4 | text_question_first_pcc | 0.999337 | 0.0006629 | 0.0006487 | 0.0009831 | PASS |  |
| gate-gemma4 | text_question_step_pcc | 0.992959 | 0.007041 | 0.0006487 | 0.0009831 | FAIL | outside the bf16 envelope |
| gate-gemma4 | text_question_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| gate-gemma4 | text_question_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| gate-gemma4 | vqa_rad_test_0000_first_pcc | 0.997984 | 0.002016 | 0.001487 | 0.002241 | PASS |  |
| gate-gemma4 | vqa_rad_test_0000_step_pcc | 0.997984 | 0.002016 | 0.001976 | 0.002973 | PASS |  |
| gate-gemma4 | vqa_rad_test_0000_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| gate-gemma4 | vqa_rad_test_0000_prefix | 0 | 1 | 1 | 1.501 | PASS |  |
| heldout-gemma4 | text_long_first_pcc | 0.999335 | 0.000665 | 0.0003072 | 0.0004708 | FAIL | outside the bf16 envelope |
| heldout-gemma4 | text_long_step_pcc | 0.994107 | 0.005893 | 0.005049 | 0.007584 | PASS |  |
| heldout-gemma4 | text_long_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout-gemma4 | text_long_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout-gemma4 | cxr_describe_first_pcc | 0.99858 | 0.00142 | 0.001035 | 0.001563 | PASS |  |
| heldout-gemma4 | cxr_describe_step_pcc | 0.997317 | 0.002683 | 0.003009 | 0.004524 | PASS |  |
| heldout-gemma4 | cxr_describe_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout-gemma4 | cxr_describe_prefix | 0.34375 | 0.6562 | 0.7188 | 1.079 | PASS |  |

### `fast` profile, post-fix

12 PASS, 20 FAIL.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gate | text_question_first_pcc | 0.996001 | 0.003999 | 0.0001848 | 0.0002872 | FAIL | outside the bf16 envelope |
| gate | text_question_step_pcc | 0.990822 | 0.009178 | 0.0001948 | 0.0003022 | FAIL | outside the bf16 envelope |
| gate | text_question_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| gate | text_question_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| gate | vqa_rad_test_0000_first_pcc | 0.992518 | 0.007482 | 0.0008094 | 0.001224 | FAIL | outside the bf16 envelope |
| gate | vqa_rad_test_0000_step_pcc | 0.989522 | 0.01048 | 0.0009931 | 0.0015 | FAIL | outside the bf16 envelope |
| gate | vqa_rad_test_0000_near_tie | 0.666667 | 0.3333 | 0 | 0.001 | FAIL | outside the bf16 envelope |
| gate | vqa_rad_test_0000_prefix | 0.333333 | 0.6667 | 0 | 0.001 | FAIL | outside the bf16 envelope |
| heldout | text_long_first_pcc | 0.991236 | 0.008764 | 9.355e-05 | 0.0001503 | FAIL | outside the bf16 envelope |
| heldout | text_long_step_pcc | 0.978686 | 0.02131 | 0.008329 | 0.0125 | FAIL | outside the bf16 envelope |
| heldout | text_long_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout | text_long_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout | cxr_describe_first_pcc | 0.986301 | 0.0137 | 0.001111 | 0.001676 | FAIL | outside the bf16 envelope |
| heldout | cxr_describe_step_pcc | 0.977812 | 0.02219 | 0.00183 | 0.002756 | FAIL | outside the bf16 envelope |
| heldout | cxr_describe_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout | cxr_describe_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| gate-gemma4 | text_question_first_pcc | 0.994788 | 0.005212 | 0.0006487 | 0.0009831 | FAIL | outside the bf16 envelope |
| gate-gemma4 | text_question_step_pcc | 0.977378 | 0.02262 | 0.0006487 | 0.0009831 | FAIL | outside the bf16 envelope |
| gate-gemma4 | text_question_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| gate-gemma4 | text_question_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| gate-gemma4 | vqa_rad_test_0000_first_pcc | 0.982371 | 0.01763 | 0.001487 | 0.002241 | FAIL | outside the bf16 envelope |
| gate-gemma4 | vqa_rad_test_0000_step_pcc | 0.982371 | 0.01763 | 0.001976 | 0.002973 | FAIL | outside the bf16 envelope |
| gate-gemma4 | vqa_rad_test_0000_near_tie | 0.75 | 0.25 | 0 | 0.001 | FAIL | outside the bf16 envelope |
| gate-gemma4 | vqa_rad_test_0000_prefix | 0 | 1 | 1 | 1.501 | PASS |  |
| heldout-gemma4 | text_long_first_pcc | 0.986431 | 0.01357 | 0.0003072 | 0.0004708 | FAIL | outside the bf16 envelope |
| heldout-gemma4 | text_long_step_pcc | 0.953612 | 0.04639 | 0.005049 | 0.007584 | FAIL | outside the bf16 envelope |
| heldout-gemma4 | text_long_near_tie | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout-gemma4 | text_long_prefix | 1 | 0 | 0 | 0.001 | PASS |  |
| heldout-gemma4 | cxr_describe_first_pcc | 0.986229 | 0.01377 | 0.001035 | 0.001563 | FAIL | outside the bf16 envelope |
| heldout-gemma4 | cxr_describe_step_pcc | 0.943236 | 0.05676 | 0.003009 | 0.004524 | FAIL | outside the bf16 envelope |
| heldout-gemma4 | cxr_describe_near_tie | 0.9375 | 0.0625 | 0 | 0.001 | FAIL | outside the bf16 envelope |
| heldout-gemma4 | cxr_describe_prefix | 0.34375 | 0.6562 | 0.7188 | 1.079 | PASS |  |

## Reference defect found after the release

After the previous release, a defect was found in the fp32 CPU reference that this check compares with. The reference builder made the fp32 model from the checkpoint's configuration, which says bfloat16, and then loaded the stored weights in fp32. One value is not stored in the checkpoint: the scale applied to the token embedding (`embed_scale`). It therefore stayed a bfloat16 number, slightly smaller than the exact value that the p150a and an ordinary fp32 load use. An audit of every such value found no other one affected. The bf16 CPU reference uses the bfloat16 value by definition, so it is built as before. But the p150a's distance (`d_device`) and the bf16 envelope (`e_ref`) are both measured from the fp32 reference, so the defect entered both: in the re-score `e_ref` changes on 34 of the 64 rows (for example `heldout` `cxr_describe_step_pcc`, where the tables below show the old value, 0.00183, and the re-score files hold the new one). Found on 2026-12-23. This release ships the fixed builder (`code/tt_medgemma2/reference/streaming.py`) and its host tests (`code/tt_medgemma2/tests/test_streaming_reference.py`). How the references are rebuilt and the saved device outputs re-scored was written down and committed before any re-score ran: [`docs/V2_REFERENCE_FIX_PREREG.md`](../docs/V2_REFERENCE_FIX_PREREG.md).

The recorded result does not change: the run above (scored 2026-12-17, **FAIL**, 29 of 64 rows pass) stays this release's accuracy result, and the post-fix measurement stays as measured. A re-score with corrected references is a separate result with its own date.

- Corrected-reference re-score, scored 2026-12-23: the fp32 and bf16 CPU references rebuilt with the fixed builder, the saved device outputs of each run scored again with the same rule, factor and floors; no device run. Evidence: [`cleanroom-v2/corrected-reference-2026-12-23/`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/corrected-reference-2026-12-23/).
- Why PARTIAL (`gate-gemma4.vqa_rad_test_0000`): with the corrected reference, this sample's fp32 answer differs from the old reference's answer (the `embed_scale` error had flipped a near tie at the first step; the corrected fp32 answer is the same as the bf16 CPU answer and the p150a answer of both runs). Its saved p150a step logits were teacher-forced on the old answer, so its `step_pcc` and `near_tie` rows now compare the p150a and fp32 on different text: those verdicts are artefacts and do not measure the p150a. Its `first_pcc` and `prefix` rows need no teacher forcing and are valid.
- First complete run (the recorded result): its saved device outputs (2026-12-17, code at `11f49be`; on record **FAIL**, 29 of 64 rows pass), re-scored: **FAIL**, 28 of 64 rows pass; `accurate` 16 PASS, 16 FAIL; `fast` 12 PASS, 20 FAIL. PARTIAL: 56 of 64 rows could be re-scored. The other 8 are the rows of `gate-gemma4.vqa_rad_test_0000`; they are counted in the totals above, as pre-registered. Over the 56 rescorable rows: `accurate` 15 PASS, 13 FAIL; `fast` 11 PASS, 17 FAIL; every verdict is the same as in the original run. Verdicts that changed: `accurate:gate-gemma4.vqa_rad_test_0000_near_tie` PASS -> FAIL. File: [`cleanroom-v2/corrected-reference-2026-12-23/rescore.2026-12-17-first.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/corrected-reference-2026-12-23/rescore.2026-12-17-first.json).
- Post-fix measurement: its saved device outputs (2026-12-18, code at `c6bccda`; on record **FAIL**, 39 of 64 rows pass), re-scored: **FAIL**, 36 of 64 rows pass; `accurate` 24 PASS, 8 FAIL; `fast` 12 PASS, 20 FAIL. PARTIAL: 56 of 64 rows could be re-scored. The other 8 are the rows of `gate-gemma4.vqa_rad_test_0000`; they are counted in the totals above, as pre-registered. Over the 56 rescorable rows: `accurate` 23 PASS, 5 FAIL; `fast` 11 PASS, 17 FAIL; every verdict is the same as in the original run. Verdicts that changed: `accurate:gate-gemma4.vqa_rad_test_0000_first_pcc` PASS -> FAIL; `accurate:gate-gemma4.vqa_rad_test_0000_step_pcc` PASS -> FAIL; `accurate:gate-gemma4.vqa_rad_test_0000_near_tie` PASS -> FAIL. File: [`cleanroom-v2/corrected-reference-2026-12-23/rescore.2026-12-18-fix.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/corrected-reference-2026-12-23/rescore.2026-12-18-fix.json).

## Speed cost of the fix

The fix makes `accurate` slower. p50 on the p150a, before (the earlier `accurate` settings, measured 2026-12-18) -> after (the fixed code, measured 2026-12-18); the speed table at the top of the README shows the fixed code:

| `accurate`, p50 | MedGemma 2 |
| --- | --- |
| Decode, one token, traced, 36-token text prompt (median of 63 steps) | 24.0 -> 24.2 ms (+0.9%) |
| Vision tower and its host inputs, one image, Python API stage (N=5) | 1266.6 -> 1274.0 ms (+0.6%) |
| Prefill, 1119-token VQA-RAD prompt with its image (N=5) | 2342.1 -> 2710.1 ms (+15.7%) |
| Time to first token, Python `model(...)`, VQA-RAD sample (N=5) | 3640.2 -> 4014.9 ms (+10.3%) |
| Decode per token, 32-token answer to the text_long prompt (N=5) | 28.1 -> 28.2 ms (+0.4%) |

Sources: [`accurate-fix-2026-12-18/old/decode_trace.medgemma2.bfp8.text_question.json`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/old/decode_trace.medgemma2.bfp8.text_question.json), [`accurate-fix-2026-12-18/old/bench.accurate.image_first_token.json`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/old/bench.accurate.image_first_token.json), [`accurate-fix-2026-12-18/old/bench.accurate.text_long_32.json`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/old/bench.accurate.text_long_32.json), [`accurate-fix-2026-12-18/decode_trace.medgemma2.bfp8.text_question.json`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/decode_trace.medgemma2.bfp8.text_question.json), [`accurate-fix-2026-12-18/bench.accurate.image_first_token.json`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/bench.accurate.image_first_token.json), [`accurate-fix-2026-12-18/bench.accurate.text_long_32.json`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/bench.accurate.text_long_32.json). `fast` was not changed.

## Disclosures

- The post-fix device step ran twice: the card did not answer at the first attempt, was reset once, and the whole device step ran again (`cleanroom-v2/NOTE.md`).

## Evidence

- [`cleanroom-v2/results.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json)
- [`eval/v2/reference_manifest.v2.json`](../eval/v2/reference_manifest.v2.json) (reference manifest)
- [`cleanroom-v2/NOTE.md`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/NOTE.md)
- [`cleanroom-v2/device.2026-12-18-fix.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/device.2026-12-18-fix.log)
- [`cleanroom-v2/device.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/device.log)
- [`cleanroom-v2/refs.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/refs.log)
- [`cleanroom-v2/results.2026-12-18-fix.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.2026-12-18-fix.json)
- [`accurate-fix-2026-12-18/rootcause/README.md`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/rootcause/README.md)
- [`accurate-fix-2026-12-18/old/decode_trace.medgemma2.bfp8.text_question.json`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/old/decode_trace.medgemma2.bfp8.text_question.json)
- [`accurate-fix-2026-12-18/old/bench.accurate.image_first_token.json`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/old/bench.accurate.image_first_token.json)
- [`accurate-fix-2026-12-18/old/bench.accurate.text_long_32.json`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/old/bench.accurate.text_long_32.json)
- [`accurate-fix-2026-12-18/decode_trace.medgemma2.bfp8.text_question.json`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/decode_trace.medgemma2.bfp8.text_question.json)
- [`accurate-fix-2026-12-18/bench.accurate.image_first_token.json`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/bench.accurate.image_first_token.json)
- [`accurate-fix-2026-12-18/bench.accurate.text_long_32.json`](../packaging/evidence/p150/wavefive-r7-9700x/accurate-fix-2026-12-18/bench.accurate.text_long_32.json)

The reference tensors themselves are not shipped; the manifest records the sha256 of each one.

## Reproduce

The run needs this port installed in the tt-metal Python environment and a p150a. The CPU settings below are the pre-registered ones; `results.json` records them under `host.env`. The references ran with torch `2.11.0+cpu`.

```bash
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python code/scripts/cleanroom_v2.py refs     # fp32 and bf16 CPU references and their manifest
python code/scripts/cleanroom_v2.py device   # every profile on the p150a, then the scores
python code/scripts/cleanroom_v2.py score    # the verdicts again, from the saved outputs
```

The inputs of each split are listed, with their sha256, under `inputs` in the reference manifest. The reference tensors are not shipped: compare the ones you recompute with the sha256 values in the manifest.
