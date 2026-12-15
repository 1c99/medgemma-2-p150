#!/usr/bin/env bash
# On the PC: fp32 layer-streamed goldens for both samples, one at a time, under the shared host-RAM lock.
#   run_goldens.sh gemma4|medgemma2 [sample ...]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
DATA="${DATA:-$HOME/data/medgemma-2-p150}"
source="${1:?usage: run_goldens.sh gemma4|medgemma2 [sample ...]}"; shift
samples=("${@:-text_question vqa_rad_test_0000}")
rev=$(python -c "import json;print(json.load(open('$DATA/hf/$source/snapshot.json'))['revision'])")
for s in ${samples[@]}; do
  flock "$HOME/.ram.lock" nice -n 5 python "$here/make_goldens.py" --model-dir "$DATA/hf/$source/$rev" \
    --sample "$s" --out "$DATA/goldens/$source"
  sync
done
