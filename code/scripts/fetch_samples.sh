#!/usr/bin/env bash
# Download the upstream sources of the shipped samples, sha256-checked, into
# ${MEDGEMMA2_SAMPLES:-$HOME/.cache/tt_medgemma2/samples}:
#   vqa-rad/test-00000-of-00001-e5bc3d208bb4deeb.parquet   VQA-RAD test split, flaviagiammarino/vqa-rad@bcf91e76
#                                                           (CC0-1.0); row 0 is samples/vqa_rad_test_0000.png
#   commons/Chest_Xray_PA_3-8-2010.png                      Wikimedia Commons original (CC0), byte-identical to
#                                                           samples/chest_xray_pa_3-8-2010.png
# Nothing downloaded here is executed or redistributed.
set -euo pipefail
DEST="${MEDGEMMA2_SAMPLES:-$HOME/.cache/tt_medgemma2/samples}"
UA="medgemma-2-p150-fetch_samples/0.1"

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

fetch() {  # fetch <url> <sha256> <path under DEST>
  local url="$1" sum="$2" rel="$3"
  mkdir -p "$(dirname "$DEST/$rel")"
  if [ -f "$DEST/$rel" ] && [ "$(sha256 "$DEST/$rel")" = "$sum" ]; then
    echo "ok      $rel"; return
  fi
  curl -fsSL --retry 3 -A "$UA" -o "$DEST/$rel.part" "$url"
  [ "$(sha256 "$DEST/$rel.part")" = "$sum" ] || { echo "sha256 mismatch: $rel" >&2; exit 1; }
  mv "$DEST/$rel.part" "$DEST/$rel"; echo "fetched $rel"
}

fetch "https://huggingface.co/datasets/flaviagiammarino/vqa-rad/resolve/bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9/data/test-00000-of-00001-e5bc3d208bb4deeb.parquet" \
  eb520bdab1116dd4f420120da19049d2315389fa126d031f65ec42e153264ea7 vqa-rad/test-00000-of-00001-e5bc3d208bb4deeb.parquet
fetch "https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png" \
  a43431b089a6dfab031c10eceef6c821e4f326913bf9015f73f4a1f0446d2be1 commons/Chest_Xray_PA_3-8-2010.png
echo "samples in $DEST"
