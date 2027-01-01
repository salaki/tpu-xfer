"""`tpu_xfer.dist.Relay` from Python: bytes down a chain of agents of one process, a pending root's
last chunk held back until commit, the events a watch gives, and a close that is idempotent. The
Rust tests (`src/agent/relay_tests.rs`) cover the read, the repair and the tcp path."""

import logging

import numpy as np
import pytest
import tpu_xfer as xfer
from tpu_xfer import dist

CHUNK = 1 << 16
TOTAL = 4 * CHUNK + 5
HELD = {"kind": "root", "root": "held"}
PENDING = {"kind": "root", "root": "pending"}
NODE = {"kind": "node"}


def agent(name):
    return xfer.Agent(name, listen="127.0.0.1:0", threads_per_node=2)


def node(a, id, role, data=None):
    """A relay of broadcast `id` on agent `a`, into a buffer holding `data` or zeros."""
    buf = np.zeros(TOTAL, np.uint8) if data is None else data.copy()
    region = a.register_host(buf)
    chunks = dist.Chunks.even(TOTAL, CHUNK, "v1")
    params = dist.RelayParams(id, id, role, chunks, [], 30.0)
    return buf, dist.relay(a, params, region.descs(chunk_bytes=CHUNK))


def link(holder, child, holder_agent, child_agent, name):
    grant = holder.open_edge(name)
    child.add_source("up", child_agent.load_remote(holder_agent.local_meta()), grant)


def data():
    return np.random.default_rng(3).integers(0, 256, TOTAL, dtype=np.uint8)


def test_bytes_arrive_intact_down_a_chain_of_three():
    want = data()
    ra, a, b = agent("ra"), agent("a"), agent("b")
    _, root = node(ra, "chain", HELD, want)
    buf_a, mid = node(a, "chain", NODE)
    buf_b, leaf = node(b, "chain", NODE)
    link(root, mid, ra, a, "a")
    link(mid, leaf, a, b, "b")
    report = leaf.wait(30)
    mid.wait(30)
    assert (buf_a == want).all() and (buf_b == want).all()
    assert report["bytes"] == TOTAL and len(report["chunk_crcs"]) == 5
    states = {i.peer: i.state for i in dist.relays(b, "chain")}
    assert list(states.values()) == ["complete"]
    for r in (leaf, mid, root):
        r.close()
    assert dist.relays(b, "") == [] and dist.relays(ra, "") == []


def run_chain(name):
    """A chain of three relays, each waited on, and the reports of root, middle and leaf."""
    ra, a, b = agent(f"{name}-r"), agent(f"{name}-a"), agent(f"{name}-b")
    _, root = node(ra, name, HELD, data())
    _, mid = node(a, name, NODE)
    _, leaf = node(b, name, NODE)
    link(root, mid, ra, a, "a")
    link(mid, leaf, a, b, "b")
    reports = [r.wait(30) for r in (root, mid, leaf)]
    return (root, mid, leaf), reports


def test_a_relay_logs_one_line_of_its_phases_at_debug_and_nothing_at_the_default_level(caplog):
    with caplog.at_level(logging.WARNING, logger="tpu_xfer.dist"):
        run_chain("quiet")
    assert caplog.records == []
    with caplog.at_level(logging.DEBUG, logger="tpu_xfer.dist"):
        (root, mid, leaf), (rr, rm, rl) = run_chain("loud")
        # Reading the report again, or the complete event of a watch, adds no line.
        mid.wait(30)
        watch = leaf.watch()
        while not any(e["kind"] == "complete" for e in watch.events()):
            assert watch.changed(30)
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 3 and {r.levelno for r in caplog.records} == {logging.DEBUG}
    assert all(f"bytes {b}" in line for b, line in zip((0, TOTAL, TOTAL), lines, strict=True))
    root_line, mid_line, leaf_line = lines
    assert "recv -" in root_line and "sum -" not in root_line and "gate sum" in root_line
    assert "recv -" not in mid_line and "arm -" not in mid_line and "gate land" in mid_line
    assert "arm -" in leaf_line and "crc " in leaf_line
    assert rr["phases"]["sum"] and rr["phases"]["arm"] and rr["phases"]["recv"] is None
    assert rm["phases"]["recv"] and rm["phases"]["arm"] and rl["phases"]["arm"] is None
    for r in (root, mid, leaf):
        r.close()


def test_a_pending_roots_last_chunk_waits_for_commit_which_refuses_while_a_chunk_is_missing():
    want = data()
    a, b = agent("pa"), agent("pb")
    buf, root = node(a, "stage", PENDING)
    _, child = node(b, "stage", NODE)
    link(root, child, a, b, "child")

    def land(i):
        lo = i * CHUNK
        buf[lo : lo + CHUNK] = want[lo : lo + CHUNK]
        root.land(i)

    for i in (0, 2, 4):
        land(i)
    with pytest.raises(xfer.Invalid, match="chunk 1"):
        root.commit()
    land(1)
    land(3)
    assert [i.state for i in dist.relays(a, "stage")] == ["staging"]
    with pytest.raises(TimeoutError):
        child.wait(0.5)
    root.commit()
    assert child.wait(30)["bytes"] == TOTAL
    assert [i.state for i in dist.relays(a, "stage")] == ["complete"]
    with pytest.raises(xfer.Invalid):
        root.commit()
    child.close()
    root.close()


def test_a_watch_blocks_for_events_and_ends_once_the_relay_is_closed_and_drained():
    want = data()
    a, b = agent("wa"), agent("wb")
    _, root = node(a, "watch", HELD, want)
    _, child = node(b, "watch", NODE)
    watch = child.watch()
    assert watch.changed(0.05) is False
    link(root, child, a, b, "child")
    seen = []
    while not any(e["kind"] == "complete" for e in seen):
        assert watch.changed()
        seen += watch.events()
    kinds = [e["kind"] for e in seen]
    assert set(kinds) == {"landed", "complete"} and kinds[-1] == "complete"
    assert sum(e["chunks"] for e in seen if e["kind"] == "landed") == 5
    child.close()
    child.close()
    assert watch.changed()
    assert [e["kind"] for e in watch.events()] == ["closed"]
    assert watch.changed() is False
    root.close()
    root.close()


def test_relay_values_round_trip_and_a_duplicate_id_is_refused():
    chunks = dist.Chunks.even(TOTAL, CHUNK, "v1")
    params = dist.RelayParams("x", "p", PENDING, chunks, [1], 12.5, 3.0)
    assert dist.RelayParams.from_bytes(params.to_bytes()) == params
    info = dist.RelayInfo("x", "p", "idle", [0], ["a"], ["b"])
    assert dist.RelayInfo.from_bytes(info.to_bytes()) == info
    with pytest.raises(xfer.Invalid):
        dist.RelayParams.from_dict({**params.to_dict(), "have": [3, 1]})
    a = agent("dup")
    _, r = node(a, "same", NODE)
    with pytest.raises(xfer.Invalid):
        node(a, "same", NODE)
    r.close()
    node(a, "same", NODE)[1].close()
