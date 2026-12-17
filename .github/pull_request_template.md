## What this changes and why

<!-- The problem first: what breaks, what is slow or what is missing, and for whom. Then the change. -->

## How it was tested

<!-- The tests added or changed. For a change to an HBM path, the TPU host it was checked on. -->

## Checklist

- [ ] This pull request is from a branch of my fork of `salaki/tpu-xfer`.
- [ ] Changed behaviour comes with a test, or this description says why none is needed.
- [ ] `scripts/ci.sh` passes locally, or at least `cargo fmt`, `cargo clippy -D warnings` and
      `ruff` are clean (CI runs them all).
- [ ] `WIRE_VERSION` is bumped if anything sent between agents changed.
- [ ] `THIRD_PARTY_LICENSES` is regenerated (`scripts/third_party_licenses.sh`) if `Cargo.lock`
      changed.
- [ ] Nothing in the diff is a secret, a credential, a private hostname, bucket or project, or a
      path on your machine.
