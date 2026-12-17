import os

# Eight CPU devices stand in for a TPU host's chips. Set before any test module imports jax, and
# inherited by the processes the tests start.
os.environ["XLA_FLAGS"] = " ".join(
    filter(None, [os.environ.get("XLA_FLAGS"), "--xla_force_host_platform_device_count=8"])
)


def pytest_runtest_logreport(report):
    """Prints a failed test's traceback and captured output as soon as its report arrives (with
    xdist, in the controller), not only in the summary at the end. A run stopped early, as one killed
    at its first failure, then still shows why the test failed."""
    if not report.failed:
        return
    import sys

    sections = "".join(f"\n--- {name} ---\n{text}" for name, text in report.sections)
    sys.stderr.write(
        f"\nTEST_FAILURE {report.nodeid} ({report.when})\n{report.longreprtext}"
        f"{sections}\nTEST_FAILURE_END {report.nodeid}\n"
    )
    sys.stderr.flush()
