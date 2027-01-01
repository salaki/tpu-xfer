"""The gates of a change that are counts, never rates, so that a loaded runner cannot make them
flaky: the threads and the memory an agent and a relay leave behind once dropped, what a request
costs in threads and descriptors, and the length of the example that stands for "a few dozen
lines". Each measurement runs in a process of its own, which prints its numbers as
`GATE_MEASURE {...}` (visible under `pytest -s`) for the budgets below to be set from."""

import ast
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples"

_PROBES = '''
import gc, json, os, sys, time
import numpy as np
import tpu_xfer as xfer


def threads():
    return len(os.listdir("/proc/self/task"))


def fds():
    return len(os.listdir("/proc/self/fd"))


def rss_kib():
    with open("/proc/self/status") as f:
        return int(next(l for l in f if l.startswith("VmRSS:")).split()[1])


def stable(measure, seconds=30.0):
    """`measure()` once three readings a quarter second apart agree: threads that were asked to
    exit are gone by then."""
    end, last, same = time.monotonic() + seconds, None, 0
    while same < 3 and time.monotonic() < end:
        gc.collect()
        got = measure()
        same = same + 1 if got == last else 0
        last = got
        time.sleep(0.25)
    return last


def agent():
    return xfer.Agent("a", listen="127.0.0.1:0", threads_per_node=2, runtime_workers=2)


def report(**values):
    print("GATE_MEASURE " + json.dumps(values), flush=True)
'''

_AGENT_THREADS = (
    _PROBES
    + """
def busy_agent():
    a = agent()
    src = a.register_host(np.zeros(1 << 20, np.uint8))
    dst = a.register_host(np.zeros(1 << 20, np.uint8))
    a.request(src.descs(), dst.descs(), verify="none").post().wait()
    return a


base = threads()
a = agent()
with_agent = threads() - base
a = busy_agent()
busy = stable(threads) - base
del a
# The first agent starts the process's runtime, which is never shut down: what remains after one
# agent is dropped is that runtime, and a later agent adds threads only while it lives.
floor = stable(threads) - base
for _ in range(20):
    a = busy_agent()
    del a
after = stable(threads) - base
report(with_agent=with_agent, busy=busy, after_first_close=floor, after_20_cycles=after)
"""
)

_AGENT_MEMORY = (
    _PROBES
    + """
gc.collect()
start = rss_kib()
a = agent()
time.sleep(1.0)
idle = rss_kib() - start
del a
gc.collect()
for _ in range(30):
    a = agent()
    del a
    gc.collect()
stable(threads)
report(idle_agent_kib=idle, growth_30_cycles_kib=rss_kib() - start)
"""
)

_REQUEST_COST = (
    _PROBES
    + """
a = agent()
src = a.register_host(np.random.default_rng(0).integers(0, 256, 1 << 20, dtype=np.uint8))
got = np.zeros(1 << 20, np.uint8)
dst = a.register_host(got)
req = a.request(src.descs(), dst.descs(), verify="none")
for _ in range(5):
    req.post().wait()
before = (threads(), fds(), rss_kib())
for _ in range(500):
    req.post().wait()
after = (threads(), fds(), rss_kib())
assert np.array_equal(got, xfer.host_array(src))
report(threads_per_request=(after[0] - before[0]) / 500, fds_per_request=(after[1] - before[1]) / 500,
       rss_growth_kib=after[2] - before[2])
"""
)

_RELAY_THREADS = (
    _PROBES
    + """
from tpu_xfer import dist

a = agent()
buf = np.zeros(4096, np.uint8)
region = a.register_host(buf)
chunks = dist.Chunks.even(4096, 1024, "gate")
dest = region.descs(chunk_bytes=1024)


def cycle(i):
    params = dist.RelayParams(f"gate-{i}", "p", {"kind": "root", "root": "held"}, chunks)
    relay = dist.relay(a, params, dest)
    relay.close()


cycle(0)
floor = stable(threads)
for i in range(1, 21):
    cycle(i)
after = stable(threads)
report(after_first_cycle=floor, after_20_cycles=after)
"""
)

_RELAY_MEMORY = (
    _PROBES
    + """
from tpu_xfer import dist

a = agent()
buf = np.zeros(1 << 20, np.uint8)
region = a.register_host(buf)
chunks = dist.Chunks.even(1 << 20, 1 << 18, "gate")
dest = region.descs(chunk_bytes=1 << 18)


def cycle(i):
    params = dist.RelayParams(f"gate-{i}", "p", {"kind": "root", "root": "held"}, chunks)
    relay = dist.relay(a, params, dest)
    relay.close()


for i in range(10):
    cycle(i)
gc.collect()
start = rss_kib()
for i in range(10, 110):
    cycle(i)
gc.collect()
report(growth_100_relays_kib=rss_kib() - start)
"""
)


def measure(probe: str) -> dict:
    """Runs `probe` in a Python process of its own and returns the numbers it reports."""
    run = subprocess.run(
        [sys.executable, "-c", probe], check=False, capture_output=True, text=True, timeout=300
    )
    assert run.returncode == 0, run.stdout + run.stderr
    line = next(x for x in run.stdout.splitlines() if x.startswith("GATE_MEASURE "))
    print(line)
    return json.loads(line.removeprefix("GATE_MEASURE "))


def test_the_thread_gate_sees_a_thread_that_outlives_its_owner():
    got = measure(
        _PROBES
        + textwrap.dedent(
            """
            import threading
            base = threads()
            stop = threading.Event()
            leak = threading.Thread(target=stop.wait)
            leak.start()
            report(extra=threads() - base)
            stop.set()
            """
        )
    )
    assert got == {"extra": 1}


def test_an_agent_dropped_leaves_no_thread_behind_however_many_are_made():
    got = measure(_AGENT_THREADS)
    assert got["after_20_cycles"] <= got["after_first_close"], got
    # The runtime's two workers, of an agent that has run no request yet.
    assert got["with_agent"] <= 4, got
    # A request between its own regions starts none.
    assert got["busy"] <= 4, got


def test_an_agent_idle_holds_little_memory_and_dropped_agents_leave_none_behind():
    got = measure(_AGENT_MEMORY)
    assert got["idle_agent_kib"] <= 8 << 10, got
    assert got["growth_30_cycles_kib"] <= 8 << 10, got


def test_a_request_posted_again_costs_no_thread_and_no_descriptor():
    got = measure(_REQUEST_COST)
    assert got["threads_per_request"] == 0 and got["fds_per_request"] == 0, got
    assert got["rss_growth_kib"] <= 1 << 10, got


def test_a_relay_closed_leaves_no_thread_and_no_relay_behind_however_many_are_made():
    got = measure(_RELAY_THREADS)
    assert got["after_20_cycles"] <= got["after_first_cycle"], got


def test_a_relay_closed_leaves_no_memory_behind():
    got = measure(_RELAY_MEMORY)
    assert got["growth_100_relays_kib"] <= 4 << 10, got


# The sides of each example, by the functions that make them: "a few dozen lines" per side.
EXAMPLE_SIDES = {"broadcast_tree.py": {"node": ["say", "node"], "coordinator": ["coordinator"]}}
SIDE_LINES = 40


def _lines(path: Path, functions: list[str]) -> int:
    """The lines of the functions that hold code: not blank, not a comment."""
    src = path.read_text().splitlines()
    tree = ast.parse(path.read_text())
    total = 0
    for f in tree.body:
        if isinstance(f, ast.FunctionDef) and f.name in functions:
            body = src[f.lineno - 1 : f.end_lineno]
            total += sum(1 for line in body if line.strip() and not line.strip().startswith("#"))
    return total


@pytest.mark.parametrize("name", sorted(EXAMPLE_SIDES))
def test_each_side_of_an_example_is_a_few_dozen_lines(name):
    for side, functions in EXAMPLE_SIDES[name].items():
        got = _lines(EXAMPLES / name, functions)
        assert 0 < got <= SIDE_LINES, f"{name}: the {side} side is {got} lines, over {SIDE_LINES}"


def test_every_python_example_has_its_sides_counted():
    assert {p.name for p in EXAMPLES.glob("*.py")} == set(EXAMPLE_SIDES)


def test_the_broadcast_example_runs_with_four_processes_on_cpu():
    run = subprocess.run(
        [sys.executable, str(EXAMPLES / "broadcast_tree.py"), "4"],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "broadcast ok: 4 nodes hold the payload" in run.stdout, run.stdout
