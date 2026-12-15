#!/usr/bin/env bash
# Serve ONE serve profile of the BUILT container package, run the smoke test against it, keep the evidence, and always
# stop it. Run it once per serve profile (without --profile the package's default profile is served):
#
#   HF_TOKEN=<token of an account that accepted the google/medgemma-2-26B-A4B-it terms> \
#     bash code/scripts/container_smoke.sh <build dir>/medgemma-2-p150 [port] [--profile NAME] [--log-dir DIR]
#
# The smoke test FAILS unless /info reports the tt backend and the served profile and the sample's first generated
# token equals the stored fp32 CPU reference (code/tt_medgemma2/server/smoke_test.py). Exit code: the smoke test's
# (0 = PASS); 1 when serve fails, 2 on a usage error.
#
# Evidence, kept whatever the outcome (--log-dir, default: smoke/ next to code/), named <name>[-<profile>]-<UTC time>.*:
#   .container.log  the container's whole log (boot, requests, shutdown)
#   .info.json      GET /info as soon as the server is ready
#   .smoke.json     the smoke test's evidence (/info, the /predict and /v1/chat/completions responses, metrics)
#   .result.json    profile, port, exit code, start and end times
#
# `tt-model serve` returns once the server is ready and leaves the container running, so the EXIT trap saves the log
# and stops the container with `tt-model stop` (SIGTERM, 120 s grace), never `docker kill`, which would leave the chip
# dirty. Needs docker access, tt-model and python3.
set -u
usage() { echo "usage: container_smoke.sh <staged package dir> [port] [--profile NAME] [--log-dir DIR]" >&2; }
PROFILE=""
LOG_DIR=""
POSITIONAL=()
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) [ $# -ge 2 ] || { usage; exit 2; }; PROFILE="$2"; shift 2 ;;
    --profile=*) PROFILE="${1#--profile=}"; shift ;;
    --log-dir) [ $# -ge 2 ] || { usage; exit 2; }; LOG_DIR="$2"; shift 2 ;;
    --log-dir=*) LOG_DIR="${1#--log-dir=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "container_smoke.sh: unknown option $1" >&2; usage; exit 2 ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done
[ ${#POSITIONAL[@]} -ge 1 ] && [ ${#POSITIONAL[@]} -le 2 ] || { usage; exit 2; }
STAGED="${POSITIONAL[0]}"
PORT="${POSITIONAL[1]:-20000}"
MANIFEST="$STAGED/tt_kernel_manifest.json"
[ -f "$MANIFEST" ] || { echo "container_smoke.sh: $MANIFEST not found (run tt-model package first)" >&2; exit 2; }
HERE="$(cd "$(dirname "$0")" && pwd)"
PROFILE_ARGS=()
[ -n "$PROFILE" ] && PROFILE_ARGS=(--profile "$PROFILE")

# The package name and the served profile (--profile, else default_profile, else the first serve profile), hence the
# container name tt-model gives it: tt-model-<name>-<profile>.
read -r NAME PROFILE_NAME < <(python3 - "$MANIFEST" "$PROFILE" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
c = m.get("container") or {}
profiles = c.get("serve_profiles") or [{}]
print(m.get("name") or "model", sys.argv[2] or c.get("default_profile") or profiles[0].get("name") or "default")
PY
)
[ -n "${NAME:-}" ] || { echo "container_smoke.sh: cannot read the package name from $MANIFEST" >&2; exit 2; }
CONTAINER="tt-model-$NAME-$PROFILE_NAME"

[ -n "$LOG_DIR" ] || LOG_DIR="$(cd "$HERE/../.." && pwd)/smoke"
if ! mkdir -p "$LOG_DIR" 2>/dev/null || [ ! -w "$LOG_DIR" ]; then
  echo "container_smoke.sh: cannot write $LOG_DIR; keeping the evidence in ${TMPDIR:-/tmp}" >&2
  LOG_DIR="${TMPDIR:-/tmp}"
fi
LOG_DIR="$(cd "$LOG_DIR" && pwd)"
STARTED="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
STEM="$LOG_DIR/$NAME-$PROFILE_NAME-$(date -u +%Y%m%dT%H%M%SZ)"

fetch() {  # fetch URL FILE: one GET with a 30 s timeout; the body goes to FILE
  python3 - "$1" "$2" <<'PY'
import sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=30) as r:
        body = r.read()
except Exception as e:  # noqa: BLE001 -- best effort: the smoke test reports the server's state
    sys.exit(f"container_smoke.sh: GET {sys.argv[1]} failed: {e}")
open(sys.argv[2], "wb").write(body)
PY
}

CHILD=""
STOPPED=0
cleanup() {
  local rc=$?
  [ "$STOPPED" = 1 ] && return
  STOPPED=1
  if [ -n "$CHILD" ]; then kill -TERM "$CHILD" 2>/dev/null; wait "$CHILD" 2>/dev/null; fi
  local logger=""
  if docker inspect "$CONTAINER" >/dev/null 2>&1; then
    docker logs --follow "$CONTAINER" > "$STEM.container.log" 2>&1 &
    logger=$!
  else
    tt-model logs "${PROFILE_ARGS[@]}" "$MANIFEST" > "$STEM.container.log" 2>&1 || true
  fi
  tt-model stop "${PROFILE_ARGS[@]}" "$MANIFEST" || true
  if [ -n "$logger" ]; then
    for _ in $(seq 1 30); do kill -0 "$logger" 2>/dev/null || break; sleep 1; done
    kill "$logger" 2>/dev/null
    wait "$logger" 2>/dev/null
  fi
  python3 - "$STEM.result.json" "$NAME" "$PROFILE_NAME" "$PORT" "$rc" "$STARTED" "$CONTAINER" "$MANIFEST" <<'PY'
import datetime, json, sys
out, name, profile, port, rc, started, container, manifest = sys.argv[1:]
ended = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
json.dump({"bundle": name, "profile": profile, "port": int(port) if port.isdigit() else port, "rc": int(rc),
           "result": "PASS" if rc == "0" else "FAIL", "started": started, "ended": ended, "container": container,
           "manifest": manifest}, open(out, "w"), indent=1)
PY
  echo "container_smoke.sh: rc=$rc; evidence in $STEM.*"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

step() {  # run in the background and wait, so a TERM to this script is handled while a step runs
  "$@" &
  CHILD=$!
  wait "$CHILD"
  local rc=$?
  CHILD=""
  return "$rc"
}

# --port and --profile before the target: options after it are passed through to the container
step tt-model serve --port "$PORT" "${PROFILE_ARGS[@]}" "$MANIFEST" || exit 1
step fetch "http://127.0.0.1:$PORT/info" "$STEM.info.json"
step python3 "$HERE/../tt_medgemma2/server/smoke_test.py" --url "http://127.0.0.1:$PORT" --wait 1800 \
    --manifest "$MANIFEST" "${PROFILE_ARGS[@]}" --expect-backend tt --out "$STEM.smoke.json"
