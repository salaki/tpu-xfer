#!/usr/bin/env bash
# Runs the ';'-separated commands of TPU_XFER_CI_ONLY in ci.sh's environment (.venv synced as ci.sh
# syncs it, PYO3_PYTHON set), in order, and stops at the first that fails. Usage:
# TPU_XFER_CI_ONLY="cargo test pool;uv run pytest -q python/tests/test_x.py" scripts/ci_only.sh
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/sync.sh
export PYO3_PYTHON="$PWD/.venv/bin/python"
IFS=';' read -ra cmds <<< "$TPU_XFER_CI_ONLY"
for c in "${cmds[@]}"; do
  bash -c "set -euo pipefail; $c"
done
