# AGENTS.md

For coding agents that change this repository. [`CONTRIBUTING.md`](CONTRIBUTING.md) is the full
guide, with what a pull request needs and how it merges; this file is the short form. To use the
library rather than change it, read [`README.md`](README.md), starting at "Usage in brief"
([`llms.txt`](llms.txt) indexes its sections).

## Layout

| Path | What |
|---|---|
| `src/` | the Rust crate `tpu-xfer`: the agent and request engine (`agent.rs`), the backends, and the PyO3 bindings (`python.rs`, feature `python`) |
| `python/tpu_xfer/` | the Python package `tpu_xfer`, over the bindings; `_native.pyi` holds the extension's type stubs |
| `packages/tpu-xfer-jax/` | the Python package `tpu_xfer_jax`: the HBM backend and the device checksum, pure Python over JAX |
| `tests/`, `examples/` | the crate's integration tests and examples |
| `python/tests/` | the Python tests, on CPU jax with 8 CPU devices (the root `conftest.py`) |
| `scripts/` | `ci.sh` and the build scripts it runs |

## Build and test

`rust-toolchain.toml` pins Rust and `uv.lock` pins the Python packages. Everything runs on a CPU
host.

```sh
uv sync --group dev                    # .venv, with the tpu_xfer extension built into it
scripts/ci.sh                          # every check CI runs; takes pytest's arguments (-n 8)
cargo test --features fake-gcs,fake-grpc NAME    # the Rust tests whose names contain NAME
uv run --group dev pytest python/tests/test_tpu_xfer.py -k NAME
TPU_XFER_CI_ONLY="cmd1;cmd2" scripts/ci_only.sh   # commands in ci.sh's environment, in order
```

`scripts/ci.sh` is what a change must pass. It checks that `Cargo.lock` is what cargo resolves
and `THIRD_PARTY_LICENSES` what `Cargo.lock` gives, then runs `cargo fmt --check`,
`cargo clippy --all-targets -D warnings` with no features, with `fake-gcs`, with `fake-gcs,fake-grpc` and with `python`,
`cargo test --features fake-gcs,fake-grpc`, `ruff check`, `ruff format --check`, pytest, and both wheels'
build and checks. `.github/workflows/ci.yml` runs the same checks in three jobs; a change to the
checks of one needs the same change in the other.

## Conventions

- **Tests for changed behaviour,** on CPU. A fix comes with a test that fails before it.
- **README code runs.** `python/tests/test_readme.py` runs or checks every code block of
  `README.md` and fails on a block it does not know; its docstring says which blocks run. The
  Rust quick start is `examples/quick_start.rs`, which `tests/readme_quick_start.rs` compares
  with the README and runs: change the two together.
- **The stubs follow the bindings.** `python/tpu_xfer/_native.pyi` lists what `src/python.rs` exposes;
  `python/tests/test_stubs.py` fails on a name or member that one has and the other lacks. Change the
  stubs with the bindings, and give each class a docstring.
- **Style:** rustfmt, clippy with `-D warnings`, and ruff with a line length of 100.
- **Public APIs only.** `python/tests/test_public_api.py` refuses private jax and jaxlib names,
  imports of packages that are not locked from PyPI, reads of the environment in the libraries,
  and locks that resolve from anywhere but PyPI and crates.io. The experimental backend's module
  is the one exception, for `jax.experimental.transfer`.
- **`WIRE_VERSION`** (`src/lib.rs`) is bumped for any change to what agents send each other.
- **Locks and generated files** are committed with the change that moves them: `Cargo.lock`,
  `uv.lock`, and `THIRD_PARTY_LICENSES` (`scripts/third_party_licenses.sh`).
- **The README describes what the code does now,** and every claim in it is one the code bears
  out. The API tables, "Usage rules", "Supported pairs" and "Known limits" change with the code
  they describe.
- **Nothing private:** no secrets, private hosts, buckets, projects, package indexes or paths on
  a machine of your own. Examples use `gs://bucket/...`.
