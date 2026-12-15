#!/usr/bin/env bash
# Prints the HTTP status of the gated MedGemma 2 config.json for the local HF token: 200 = access, 403 = terms not
# accepted. Exit code 0 only on 200.
set -euo pipefail
repo="${1:-google/medgemma-2-26B-A4B-it}"
token_file="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
code=$(curl -s -o /dev/null -w "%{http_code}" -L -H "Authorization: Bearer $(cat "$token_file")" \
  "https://huggingface.co/$repo/resolve/main/config.json")
echo "$repo $code"
[ "$code" = 200 ]
