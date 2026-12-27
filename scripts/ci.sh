#!/usr/bin/env bash
# Runs everything a commit must pass. Usage: scripts/ci.sh [PYTEST_ARG ...]
# PYTEST_ARGs go to pytest, e.g. `-n 32` (pytest-xdist) on a machine with the CPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
# Builds the tpu_xfer extension into .venv (rebuilt when its Rust sources change).
scripts/sync.sh
export PYO3_PYTHON="$PWD/.venv/bin/python"
# The checks that failed, each by its command. Every check runs whatever failed before it, so that
# one failure hides none of the others; the script then exits 1.
failed=()
check() {
  "$@" || failed+=("$*")
}
# Cargo.lock is what cargo resolves: cargo metadata rewrites it otherwise, and the diff shows how.
check bash -c 'cargo metadata --format-version 1 > /dev/null && git diff --exit-code -- Cargo.lock'
# THIRD_PARTY_LICENSES is what cargo-about gives for Cargo.lock.
check scripts/third_party_licenses.sh --check
check cargo fmt --all -- --check
check cargo clippy --all-targets -- -D warnings
check cargo clippy --all-targets --features fake-gcs -- -D warnings
check cargo clippy --all-targets --features fake-gcs,fake-grpc -- -D warnings
check cargo clippy --all-targets --features python -- -D warnings
# The object backend's tests run against the fake GCS and the fake gRPC server.
check cargo test --no-fail-fast --features fake-gcs,fake-grpc
check uv run --group dev ruff check .
check uv run --group dev ruff format --check .
check uv run --group dev pytest -q -rf "$@"
# The device checksum's programs and the copy out of a device as libtpu compiles them for v5p:
# libtpu is added for these tests. The gRPC job of the pod gates compresses with python-zstandard,
# added for its test. The tests are in internal/, which the public tree does not have.
if [ -d internal ]; then
  check uv run --group dev --with libtpu==0.0.53.1 pytest -q -rf internal/tests/test_checksum_llo.py \
    internal/tests/test_slot_alias_aot.py
  check uv run --group dev --with zstandard pytest -q -rf internal/tests/test_xfer_gates_jobs.py -k grpc
fi
# The wheels as they ship, tpu_xfer linked against glibc 2.28 (a newer symbol fails its link) and
# tpu_xfer_jax pure Python, then checked in fresh venvs of each Python they are for. Last: the
# build sets the pyprojects' versions for its length, which would rebuild .venv's extension under
# a `uv run` meanwhile.
wheels=$(mktemp -d)
check scripts/build_xfer_wheel.sh "$(git rev-parse HEAD)" "$wheels"
rm -rf "$wheels"
[ "${#failed[@]}" = 0 ] && exit 0
printf 'CI check failed: %s\n' "${failed[@]}"
exit 1
