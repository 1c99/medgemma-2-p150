#!/usr/bin/env bash
# Phase 1 step 1, on the PC: download a pinned snapshot to $DATA/hf/<source>, record its revision, and write its
# tensor list for the memory plan.
#   fetch_weights.sh gemma4      public google/gemma-4-26B-A4B-it at the pinned revision (Apache-2.0, not gated)
#   fetch_weights.sh medgemma2   gated google/medgemma-2-26B-A4B-it; refuses to start unless the gate returns 200
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
DATA="${DATA:-$HOME/data/medgemma-2-p150}"
source="${1:?usage: fetch_weights.sh gemma4|medgemma2}"
read -r repo rev < <(PYTHONPATH="$here/.." python -c "from tt_medgemma2 import SOURCES; s=SOURCES['$source']; print(s.repo, s.revision)")
if [ "$source" = medgemma2 ]; then "$here/check_access.sh" "$repo"; fi
mkdir -p "$DATA/hf/$source"
nice -n 10 ionice -c3 python - "$repo" "$rev" "$DATA/hf/$source" <<'PY'
import json, sys
from huggingface_hub import snapshot_download
repo, rev, local = sys.argv[1], sys.argv[2], sys.argv[3]
path = snapshot_download(repo, revision=rev, local_dir=f"{local}/{rev}", max_workers=4)
json.dump({"repo": repo, "revision": rev, "path": path}, open(f"{local}/snapshot.json", "w"), indent=1)
print(rev, path)
PY
sync
rev=$(python -c "import json;print(json.load(open('$DATA/hf/$source/snapshot.json'))['revision'])")
python "$here/snapshot_tensor_shapes.py" --local "$DATA/hf/$source/$rev" --out "$DATA/hf/$source/$rev.tensors.json"
