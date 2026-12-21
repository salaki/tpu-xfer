#!/usr/bin/env bash
# Builds tpu-xfer's two wheels into OUT, each versioned <its pyproject's version>+g<SHA>: the
# data-movement library's Python package tpu_xfer, cp312-abi3 (CPython 3.12 and 3.13) for
# manylinux_2_28 x86_64, and its HBM client tpu_xfer_jax, py3-none-any. SHA is the commit the
# tree is, at least 8 hex digits. Then checks the wheels in a fresh venv of each Python they are
# for: tpu_xfer alone, its version, that it brings no jax, and a read of one of its agents' grants
# into another's pinned pool; then tpu_xfer_jax beside it, its version, the jax and jaxlib it
# brings, and a device checksum. With --release in place of SHA, the wheels keep the pyprojects'
# own versions, as a release uploads them: PyPI refuses a local version such as +g<SHA>.
# Usage: scripts/build_xfer_wheel.sh SHA|--release [OUT]
set -euo pipefail
cd "$(dirname "$0")/.."
SHA=${1:?usage: scripts/build_xfer_wheel.sh SHA|--release [OUT]}
OUT=${2:-dist}
LOCAL=""
if [ "$SHA" != --release ]; then
  [[ $SHA =~ ^[0-9a-f]{8,40}$ ]] || { echo "not a commit sha: $SHA" >&2; exit 2; }
  LOCAL="+g${SHA:0:8}"
fi
PYPROJECTS=(pyproject.toml packages/tpu-xfer-jax/pyproject.toml)
# The versions are set for the build alone: the tree keeps the packages' own.
restore() {
  for f in "${PYPROJECTS[@]}"; do
    if [ -f "$f.orig" ]; then mv "$f.orig" "$f"; fi
  done
}
trap restore EXIT
VERSIONS=()
for f in "${PYPROJECTS[@]}"; do
  base=$(sed -n 's/^version = "\([0-9.]*\)"$/\1/p' "$f")
  [ -n "$base" ] || { echo "no version in $f" >&2; exit 1; }
  if [ -n "$LOCAL" ]; then
    cp "$f" "$f.orig"
    sed -i "s/^version = \"$base\"$/version = \"$base$LOCAL\"/" "$f"
  fi
  VERSIONS+=("$base$LOCAL")
done
VERSION=${VERSIONS[0]}
JAX_VERSION=${VERSIONS[1]}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
# zig links against glibc 2.28's symbols, whatever glibc the build host has. The remaps keep the
# build host's paths out of the extension's panic locations.
CARGO_HOME=${CARGO_HOME:-$HOME/.cargo}
RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$CARGO_HOME=/cargo --remap-path-prefix=$PWD=/tpu-xfer" \
  uvx --with ziglang --from 'maturin>=1.15,<2' maturin build --release \
  --compatibility manylinux_2_28 --zig -i "$(uv python find 3.12)" -o "$OUT"
uv build -q --wheel --package tpu-xfer-jax -o "$OUT"
WHEEL="$OUT/tpu_xfer-$VERSION-cp312-abi3-manylinux_2_28_x86_64.whl"
JAX_WHEEL="$OUT/tpu_xfer_jax-$JAX_VERSION-py3-none-any.whl"
for w in "$WHEEL" "$JAX_WHEEL"; do
  [ -f "$w" ] || { ls "$OUT" >&2; echo "no $w" >&2; exit 1; }
done
# Each wheel carries the license, the notice and the citation as the tree has them, tpu_xfer's also
# the licenses of the crates its extension links, and nothing of internal/; and the extension names
# no home directory of the build host's.
"$(uv python find 3.12)" -I - "$WHEEL" "$JAX_WHEEL" <<'PY'
import re
import sys
import zipfile
from pathlib import Path

for wheel in sys.argv[1:]:
    with zipfile.ZipFile(wheel) as w:
        libs = [n for n in w.namelist() if n.endswith(".so")]
        for name in ("LICENSE", "NOTICE", "CITATION.cff", *(["THIRD_PARTY_LICENSES"] if libs else [])):
            (path,) = [n for n in w.namelist() if n.endswith(f".dist-info/licenses/{name}")]
            assert w.read(path) == Path(name).read_bytes(), (wheel, path)
        internal = [n for n in w.namelist() if n.startswith("internal/") or "/internal/" in n]
        assert not internal, (wheel, internal)
        found = {
            m.decode()
            for n in libs
            for m in re.findall(rb"/(?:home|root|Users)/[\x21-\x7e]{0,60}", w.read(n))
        }
    assert not found, (wheel, libs, sorted(found)[:20])
    print(f"WHEEL_FILES_OK {Path(wheel).name} {' '.join(libs)}", flush=True)
PY
for py in 3.12 3.13; do
  venv=$(mktemp -d)
  uv venv -q -p "$py" "$venv"
  uv pip install -q -p "$venv/bin/python" "$WHEEL"
  "$venv/bin/python" -I - "$VERSION" <<'PY'
import importlib.util
import sys
from importlib.metadata import version

import numpy as np
import tpu_xfer as xfer

want = sys.argv[1]
assert version("tpu-xfer") == want, (version("tpu-xfer"), want)
assert importlib.util.find_spec("jax") is None, "the tpu_xfer wheel brings jax"
src, dst = xfer.Agent("src", listen="127.0.0.1:0"), xfer.Agent("dst", listen="127.0.0.1:0")
data = np.random.default_rng(0).integers(0, 256, 64 << 20, dtype=np.uint8)
region = src.register_host(data.copy())
grant = src.expose(region.descs(chunk_bytes=8 << 20))
peer = dst.load_remote(src.local_meta())
got = dst.alloc_pinned(64 << 20, piece_bytes=8 << 20)
dst.request(xfer.Remote(peer, grant), got.descs(chunk_bytes=8 << 20)).post().wait(timeout_s=60)
assert np.array_equal(xfer.host_array(got), data)
print(f"WHEEL_OK python {sys.version.split()[0]} tpu-xfer {want}", flush=True)
PY
  uv pip install -q -p "$venv/bin/python" "$JAX_WHEEL"
  "$venv/bin/python" -I - "$JAX_VERSION" <<'PY'
import sys
from importlib.metadata import version

import jax.numpy as jnp
import numpy as np
import tpu_xfer_jax as xjax

want = sys.argv[1]
assert version("tpu-xfer-jax") == want, (version("tpu-xfer-jax"), want)
got = {name: version(name) for name in ("jax", "jaxlib")}
assert got == {name: xjax.PINS[name] for name in got}, got
x = np.random.default_rng(0).integers(0, 2**32, 4096, dtype=np.uint32)
assert np.array_equal(np.asarray(xjax.checksum(jnp.asarray(x))), xjax.checksum_host(x))
print(f"WHEEL_OK python {sys.version.split()[0]} tpu-xfer-jax {want}", flush=True)
PY
  rm -rf "$venv"
done
sha256sum "$WHEEL" "$JAX_WHEEL"
