#!/usr/bin/env bash
# Writes THIRD_PARTY_LICENSES, the licenses of the crates the wheel's extension links (the python
# feature's dependencies, as Cargo.lock resolves them), with cargo-about (about.toml, about.hbs),
# installed at VERSION under target/tools. With --check, writes nothing and fails if the file is
# not what it would write.
# Usage: scripts/third_party_licenses.sh [--check]
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION=0.9.3
TOOLS=$PWD/target/tools
if ! "$TOOLS/bin/cargo-about" --version 2>/dev/null | grep -qx "cargo-about $VERSION"; then
  cargo install -q --locked --root "$TOOLS" cargo-about --version "$VERSION" --features cli
fi
out=$(mktemp)
trap 'rm -f "$out"' EXIT
"$TOOLS/bin/cargo-about" generate --locked --features python -o "$out" about.hbs
if [ "${1:-}" = --check ]; then
  diff -u THIRD_PARTY_LICENSES "$out" > /dev/null || {
    echo "THIRD_PARTY_LICENSES is not what Cargo.lock gives: run scripts/third_party_licenses.sh" >&2
    exit 1
  }
else
  cp "$out" THIRD_PARTY_LICENSES
fi
