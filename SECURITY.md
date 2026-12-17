# Security policy

## Reporting a vulnerability

Report a vulnerability privately, through GitHub's private vulnerability reporting: open
<https://github.com/salaki/tpu-xfer/security/advisories/new>, or click **Report a vulnerability**
on the repository's **Security** tab. Only the repository's admins see the report. Do not open a
public issue or pull request for it, and do not post it anywhere else before a fix is released.

Please include:

- the version or commit of tpu-xfer, and of tpu-xfer-jax if it is involved;
- what an attacker can do, and what they need first (a peer connection, a grant, local access);
- the steps or code to reproduce it.

The maintainer will acknowledge the report, work out a fix with you in the private advisory, and
credit you when the advisory is published, unless you ask not to be named.

## What counts

tpu-xfer moves bytes between registered memory, files and objects, and serves reads and writes to
peers over TCP. Reports in scope include a peer reading or writing memory outside what it was
granted, a crash or memory corruption that a peer's messages cause, and a leak of data or
credentials through the library. A bug that needs the caller's own process to misbehave, or that
only slows a transfer down, is better reported as an ordinary issue.

## Supported versions

tpu-xfer is before 0.1. Fixes go to `main` and to the next release; older versions get no fixes.
