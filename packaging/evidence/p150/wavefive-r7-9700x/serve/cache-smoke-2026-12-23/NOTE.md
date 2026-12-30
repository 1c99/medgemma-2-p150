# v0.2.1 served smoke (2026-12-23): start times and tt weight cache

- On the test PC's p150a, a first and a second start of each profile.
- `cache_facts.json` is a byte-for-byte copy of the smoke job's file (sha256
  `aa2a94b62afa87b56ffac231f6908317c409b4754a6432c818e11a0bc207eb48`, compared with the original on the test PC).
- `smoke_job.excerpt.log` is an edited excerpt, not the whole logs. Lines 1-6 are lines 2, 3, 4, 8, 9 and 10 of the
  smoke job's `smoke_job.log` (sha256 `9a7711bec8d9545f19f55071c944ba7c92ac5bcd4378b02b4733e7d43959dd27`; they include the device kernel cache size
  before each first start). Line 7 is line 5 of the release check's log `integrate.20261223T235614.log` (sha256
  `336d514a4d4c8fa7557d67053fd1d54fcaa72769fc1c4f06845299b3d75aac31`). One edit: a field about a private job (`..._left=0MB`) is removed from lines 1
  and 4. Neither original log is in this repository.
- The smoke ran image `tt-model/medgemma-2-p150:51d78ec3e6ae`. The published 0.2.1 image,
  `tt-model/medgemma-2-p150:ba59c8c718d0`, is a later build: the Hugging Face package records it in
  [`build_info.json` at revision `d14c522f`](https://huggingface.co/1c99/medgemma-2-p150/blob/d14c522f3f1e4dc899ef72fa65158400b3a2b0d8/build_info.json)
  (the `build_info.json` of this repository records `image: null`). The release check recorded the same config and
  layers for both images (line 7 of the excerpt).
- The smoke compared the first generated token with stored fp32 CPU sample references of the development tree.
  Those references are not in this release, so `smoke_test.py` run from this repository ends with `FAIL` on that
  check.
