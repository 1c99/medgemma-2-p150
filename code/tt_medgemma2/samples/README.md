# Samples

| file | source | licence | sha256 |
|---|---|---|---|
| `vqa_rad_test_0000.png` | VQA-RAD test row 0, `flaviagiammarino/vqa-rad@bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9` (Lau et al., 2018); question "is there evidence of an aortic aneurysm?", answer "yes" | CC0-1.0 (dataset card) | `d56f4ac9dc43ed55d308a8fcff3a45513900e0f7648bbc86a7ff4d1270f9705f` |
| `vqa_rad_test_0000.request.json` | the VQA-RAD question with a system prompt and an instruction suffix | question CC0-1.0; other fields Apache-2.0 | |
| `text_question.request.json` | a text-only question written for this package | Apache-2.0 | |
| `chest_xray_pa_3-8-2010.png` | [Wikimedia Commons, Chest_Xray_PA_3-8-2010.png](https://commons.wikimedia.org/wiki/File:Chest_Xray_PA_3-8-2010.png), by Stillwaterising | CC0 (Commons API `extmetadata.LicenseShortName`) | `a43431b089a6dfab031c10eceef6c821e4f326913bf9015f73f4a1f0446d2be1` |
| `cxr_describe.request.json` | "Describe this X-ray" on the chest X-ray, 32 new tokens; held-out sample | Apache-2.0 | |
| `text_long.request.json` | "List the four chambers of the human heart.", 32 new tokens, written for this package; held-out sample | Apache-2.0 | |

Gate split: `text_question`, `vqa_rad_test_0000`. Held-out split: `text_long`, `cxr_describe`; never used to choose
the device precision.

Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.
