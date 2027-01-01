# Contributing to tpu-xfer

Contributions are welcome: bug reports, fixes, tests, documentation and new backends. This file
says how to build and test the code, what a pull request needs, and how pull requests merge.

## How changes reach `main`

Contributions come from forks:

1. Fork `salaki/tpu-xfer`.
2. Create a topic branch in your fork.
3. Open a pull request from your fork's branch against `main`.
4. Keep the branch up to date by merging or rebasing upstream `main` into it in your fork.

Only the maintainer can create, push or delete branches in `salaki/tpu-xfer` itself, so every
other pull request comes from a fork.

- Every change to `main` lands through a pull request. Nobody pushes to `main` directly,
  force-pushes it or deletes it.
- CI (`.github/workflows/ci.yml`) must pass on the pull request, and the branch must be up to date
  with `main` before it merges. If `main` has moved on, use **Update branch** on the pull request,
  or merge or rebase upstream `main` into your fork's branch yourself, and CI runs again.
- A pull request from anyone but the maintainer, @salaki, needs the maintainer's approval.
  `.github/CODEOWNERS` makes the maintainer the code owner of every path. An approval is dismissed
  when new commits are pushed, and every review conversation must be resolved before the merge.
  The maintainer's own pull requests need passing CI only.
- Pull requests merge by squash: each one becomes a single commit on `main`, titled by the pull
  request's title, with the messages of its commits as the body. `main` has a linear history.
- CI does not run on a pull request from a contributor outside the repository until the maintainer
  approves the run. This keeps unreviewed code from running on the repository's runners.

## Building and testing

You need `uv` and `rustup`. `rust-toolchain.toml` pins the Rust toolchain, and `uv.lock` pins the
Python packages, all from PyPI.

```sh
uv sync --group dev   # the dev environment, with the extension built into .venv
scripts/ci.sh         # Cargo.lock, the third-party licenses, rustfmt, clippy, the Rust tests,
                      # ruff, pytest, and both wheels
```

`scripts/ci.sh` takes pytest's arguments, for example `scripts/ci.sh -n 8` to run the Python tests
on 8 processes. CI runs the same checks in three jobs:

| Job | Checks |
|---|---|
| `rust` | `Cargo.lock` is what cargo resolves; `THIRD_PARTY_LICENSES` is what `Cargo.lock` gives; `cargo fmt --check`; `cargo clippy --all-targets -D warnings` with no features, with `fake-gcs`, with `fake-gcs,fake-grpc` and with `python`; `cargo test --features fake-gcs,fake-grpc` |
| `python` | `ruff check` and `ruff format --check`; pytest of `python/tests` |
| `wheels` | both wheels, built and checked in fresh venvs of Python 3.12 and 3.13; the sdist |

Every test runs on CPU: the crate's unit and integration tests, and the Python tests on CPU jax.
CI's runners skip two tests by their own conditions: the test of the device copy compiled for a
v5p chip, which needs `libtpu` installed, and the test of the runtime's workers on 8 CPUs, which
needs 8 CPUs to pin to. Run them where they can run if your change touches what they test. A
change to an HBM path should also be checked on a TPU host; say which in the pull request.

## What a pull request needs

- **A test for changed behaviour.** A fix comes with a test that fails before it and passes after
  it. Skip the test only when it could assert nothing that the compiler, clippy or ruff do not
  already check, and say so in the pull request.
- **The style CI checks.** `cargo fmt`, `cargo clippy` with `-D warnings` for each of the feature
  sets above, and `ruff check` and `ruff format` with a line length of 100.
- **`WIRE_VERSION` bumped** for any change to what is sent between agents.
- **Locks and generated files kept current.** Commit `Cargo.lock` and `uv.lock` with the change
  that moves them, and run `scripts/third_party_licenses.sh` when `Cargo.lock` changes.
- **Additions over changes.** The API may change in a minor version before 1.0, but additions are
  preferred to changes of what exists.
- **Nothing private.** No secrets, tokens or credentials; no private hostnames, buckets, projects
  or package indexes; no paths on your own machine. Examples use `gs://bucket/...`. If you commit a
  secret by mistake, revoke it first: deleting it from the branch does not remove it from history.
- **A clear description.** Say what problem the change solves before how it solves it. Keep one
  topic for each pull request.

## Releasing

The maintainer cuts releases. A release bumps the version in `Cargo.toml`, both `pyproject.toml`
files (with `tpu-xfer-jax`'s pin of `tpu-xfer`), both `CITATION.cff` files, `Cargo.lock` and
`uv.lock`, and that change lands on `main` like any other. Then the maintainer tags the commit on
`main` as `vX.Y.Z` and pushes the tag; only the maintainer can push a `v*` tag.
`.github/workflows/release.yml` checks that the tag is the version in the manifests, runs CI's
checks, builds and checks both packages' wheels and sdists, and publishes them to PyPI by trusted
publishing, `tpu-xfer` before `tpu-xfer-jax`. Where the repository variable
`CRATES_IO_TRUSTED_PUBLISHING` is `true`, it also publishes the crate to crates.io by trusted
publishing. No publishing token is stored in the repository.

## License

A contribution is licensed under the Apache License, Version 2.0, as section 5 of `LICENSE` says.

## Security issues

Do not report a vulnerability in a public issue or pull request. Report it privately, as
`SECURITY.md` describes.
