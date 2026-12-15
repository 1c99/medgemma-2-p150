#!/usr/bin/env bash
# Run one device command under the shared card lock. If the card does not answer (MMIO timeout or NOC hang, seen
# after back-to-back jobs of other lanes), reset it once under the same lock and retry once.
#   p150_run.sh <log> <command ...>
set -uo pipefail
log="$1"; shift
flock "$HOME/.p150.lock" "$@" > "$log" 2>&1
rc=$?
if [ $rc -ne 0 ] && grep -qE "MMIO per-op timeout|NOC0 is hung|Failed to set initial power state" "$log"; then
  echo "card did not answer; tt-smi -r 0 and one retry" >> "$log.reset"
  flock "$HOME/.p150.lock" tt-smi -r 0 >> "$log.reset" 2>&1
  sleep 5
  flock "$HOME/.p150.lock" "$@" > "$log" 2>&1
  rc=$?
fi
exit $rc
