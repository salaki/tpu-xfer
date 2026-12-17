#!/usr/bin/env bash
# Syncs .venv as CI does, building the tpu_xfer extension into it. uv prints a failed build's
# own output indented under its one `error: Failed to build` line, where a log scan for errors at
# the start of a line does not see it: on a failure, the build's error lines and their locations
# are printed again, each at the start of a line after `error: `.
set -euo pipefail
cd "$(dirname "$0")/.."
log=$(mktemp)
trap 'rm -f "$log"' EXIT
if uv sync --locked --group dev 2>&1 | tee "$log"; then
  exit 0
fi
grep -iE '\berror\b|caused by|^[[:space:]]*--> ' "$log" | grep -v '^error: Failed to build' \
  | sed -E 's/^[[:space:]]+//; s/^error: //; s/^/error: /' | head -n 30
exit 1
