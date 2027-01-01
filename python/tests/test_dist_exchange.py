"""Scatter and many-to-many exchange from Python: the schedule, real bytes between agents of one
process and of several, a grant revoked while its pull waits, a node that has died, and the
threads a run leaves behind."""

import gc
import os
import subprocess
import sys
import threading
import time

import google_crc32c
import numpy as np
import pytest
import tpu_xfer as xfer
from tpu_xfer import dist

PART = (1 << 20) + 4093
SIZES = [1, 2, 3, 8, 16]


def _pattern(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8)


def _expected(src: int, dst: int) -> np.ndarray:
    return _pattern(PART, 1 + src * 64 + dst)


def _threads() -> int:
    return len(os.listdir("/proc/self/task"))


@pytest.mark.parametrize("n", SIZES)
def test_a_node_pulls_from_each_other_node_once_and_every_pair_is_pulled_once(n):
    pairs = set()
    for me in range(n):
        order = dist.Exchange.schedule(n, me)
        assert sorted(order) == [k for k in range(n) if k != me]
        assert order == dist.Exchange.schedule(n, me)
        pairs |= {(me, source) for source in order}
    assert len(pairs) == n * (n - 1)


@pytest.mark.parametrize("n", SIZES)
def test_in_each_round_every_node_serves_one_part_and_a_bound_of_c_serves_c_readers(n):
    schedules = [dist.Exchange.schedule(n, me) for me in range(n)]
    for round_ in range(n - 1):
        assert len({s[round_] for s in schedules}) == n, (n, round_)
    for c in range(1, max(n, 2)):
        for start in range(0, n - 1, c):
            rounds = range(start, min(start + c, n - 1))
            readers = [0] * n
            for s in schedules:
                for r in rounds:
                    readers[s[r]] += 1
            assert readers == [len(rounds)] * n, (n, c, rounds)


class _Node:
    def __init__(self, me: int, n: int, name: str | None = None):
        self.me, self.n = me, n
        self.agent = xfer.Agent(name or f"node{me}", listen="127.0.0.1:0", threads_per_node=2)
        self.out = np.zeros(n * PART, np.uint8)
        for to in range(n):
            if to != me:
                self.out[to * PART : (to + 1) * PART] = _expected(me, to)
        self.inb = np.zeros(n * PART, np.uint8)
        self.out_region = self.agent.register_host(self.out)
        self.in_region = self.agent.register_host(self.inb)

    def part(self, to: int) -> xfer.DescList:
        return self.out_region.descs(to * PART, PART)

    def slot(self, src: int) -> xfer.DescList:
        return self.in_region.descs(src * PART, PART)

    def received(self, src: int) -> np.ndarray:
        return self.inb[src * PART : (src + 1) * PART]


def _group(n: int, concurrency: int) -> tuple[list[_Node], list[dist.Exchange], list[list]]:
    nodes = [_Node(me, n) for me in range(n)]
    exchanges = [dist.exchange(nodes[me].agent, "x", me, n, concurrency) for me in range(n)]
    grants = [
        [exchanges[src].offer(to, nodes[src].part(to)) if to != src else None for to in range(n)]
        for src in range(n)
    ]
    return nodes, exchanges, grants


def _pull(nodes, exchanges, grants, dst: int, src: int, grant=None) -> None:
    peer = nodes[dst].agent.load_remote(nodes[src].agent.local_meta())
    exchanges[dst].pull(src, peer, grant or grants[src][dst], nodes[dst].slot(src))


def _run_all(exchanges) -> list[dict]:
    reports: list = [None] * len(exchanges)

    def run(i):
        reports[i] = exchanges[i].run()

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(exchanges))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return reports


@pytest.mark.parametrize(("n", "concurrency"), [(2, 1), (3, 2), (5, 2), (8, 3)])
def test_every_node_gets_the_part_meant_for_it_from_every_other_node_byte_for_byte(n, concurrency):
    nodes, exchanges, grants = _group(n, concurrency)
    for dst in range(n):
        for src in range(n):
            if src != dst:
                _pull(nodes, exchanges, grants, dst, src)
    for dst, report in enumerate(_run_all(exchanges)):
        assert sorted(p["peer"] for p in report["pairs"]) == [k for k in range(n) if k != dst]
        for pair in report["pairs"]:
            assert pair["error"] is None and pair["bytes"] == PART and pair["seconds"] >= 0
            assert np.array_equal(nodes[dst].received(pair["peer"]), _expected(pair["peer"], dst))


def test_a_report_lists_the_pulls_in_the_order_they_were_registered():
    nodes, exchanges, grants = _group(4, 2)
    for src in (3, 1, 2):
        _pull(nodes, exchanges, grants, 0, src)
    assert [p["peer"] for p in exchanges[0].run()["pairs"]] == [3, 1, 2]


def test_each_pull_logs_where_it_begins_and_how_it_ends(caplog):
    nodes, exchanges, grants = _group(3, 2)
    bad = nodes[1].part(0)[0].with_sum(crc32c=12345)
    wrong = exchanges[1].offer(0, xfer.DescList([bad]))
    _pull(nodes, exchanges, grants, 0, 1, wrong)
    _pull(nodes, exchanges, grants, 0, 2)
    with caplog.at_level("DEBUG", logger="tpu_xfer.dist"):
        exchanges[0].run()
    lines = [r.getMessage() for r in caplog.records if r.name == "tpu_xfer.dist"]
    for source in (1, 2):
        assert f"exchange x node 0: pull from node {source} begins" in lines
    (ended_ok,) = [ln for ln in lines if "from node 2 ends" in ln]
    assert f"with {PART} bytes, error None" in ended_ok
    (ended_bad,) = [ln for ln in lines if "from node 1 ends" in ln]
    assert "with 0 bytes, error " in ended_bad and not ended_bad.endswith("error None")


def test_a_part_whose_sum_is_wrong_fails_its_own_pair_and_a_failed_pair_runs_again():
    nodes, exchanges, grants = _group(3, 2)
    bad = nodes[1].part(0)[0].with_sum(crc32c=12345)
    wrong = exchanges[1].offer(0, xfer.DescList([bad]))
    _pull(nodes, exchanges, grants, 0, 1, wrong)
    _pull(nodes, exchanges, grants, 0, 2)
    pairs = {p["peer"]: p for p in exchanges[0].run()["pairs"]}
    assert pairs[1]["error"] and pairs[1]["bytes"] == 0
    assert pairs[2]["error"] is None
    assert np.array_equal(nodes[0].received(2), _expected(2, 0))
    fresh = exchanges[1].offer(0, nodes[1].part(0))
    _pull(nodes, exchanges, grants, 0, 1, fresh)
    (pair,) = exchanges[0].run()["pairs"]
    assert pair["error"] is None
    assert np.array_equal(nodes[0].received(1), _expected(1, 0))


def test_an_exchange_refuses_what_is_not_a_node_or_not_a_bound():
    agent = xfer.Agent("solo", threads_per_node=2)
    for me, n, c in [(2, 2, 1), (0, 1, 1), (0, 2, 0)]:
        with pytest.raises(xfer.Invalid):
            dist.exchange(agent, "x", me, n, c)
    nodes, exchanges, grants = _group(3, 1)
    with pytest.raises(xfer.Invalid):
        exchanges[0].offer(0, nodes[0].part(1))
    with pytest.raises(xfer.Invalid):
        exchanges[0].offer(3, nodes[0].part(1))
    peer = nodes[0].agent.load_remote(nodes[1].agent.local_meta())
    for src in (0, 3):
        with pytest.raises(xfer.Invalid):
            exchanges[0].pull(src, peer, grants[1][0], nodes[0].slot(1))
    exchanges[0].pull(1, peer, grants[1][0], nodes[0].slot(1))
    with pytest.raises(xfer.Invalid):
        exchanges[0].pull(1, peer, grants[1][0], nodes[0].slot(1))


def test_a_grant_revoked_while_its_pull_waits_fails_that_pair_alone():
    nodes, exchanges, grants = _group(3, 2)
    waiting = nodes[1].agent.expose(nodes[1].part(0), deadline_s=30, pending=True)
    _pull(nodes, exchanges, grants, 0, 1, waiting)
    _pull(nodes, exchanges, grants, 0, 2)
    revoker = threading.Timer(0.3, lambda: nodes[1].agent.revoke(waiting))
    revoker.start()
    started = time.monotonic()
    pairs = {p["peer"]: p for p in exchanges[0].run()["pairs"]}
    revoker.join()
    assert time.monotonic() - started < 10
    assert "refused" in pairs[1]["error"]
    assert pairs[2]["error"] is None
    assert np.array_equal(nodes[0].received(2), _expected(2, 0))


def _parts(region: xfer.Region, data: np.ndarray):
    """One block, two blocks apart, sixty-four strided blocks, one block; the sums of the plain."""
    big = 1 << 20

    def block(at, n):
        return region.desc(at, n, crc32c=_crc(data[at : at + n]))

    return [
        ("p0", xfer.DescList([block(0, big)])),
        ("p1", xfer.DescList([block(big, big // 2), block(3 * big, big // 2)])),
        ("p2", xfer.DescList([region.desc_strided(5 * big, 1024, 4096, 64)])),
        ("p3", xfer.DescList([block(7 * big, big)])),
    ]


def _crc(data: np.ndarray) -> int:
    return google_crc32c.value(data.tobytes())


def _part_bytes(i: int, data: np.ndarray) -> np.ndarray:
    big = 1 << 20
    if i == 0:
        return data[:big]
    if i == 1:
        return np.concatenate([data[big : big + big // 2], data[3 * big : 3 * big + big // 2]])
    if i == 2:
        return np.concatenate(
            [data[5 * big + k * 4096 : 5 * big + k * 4096 + 1024] for k in range(64)]
        )
    return data[7 * big :]


def _read_part(reader, source, grant, into: xfer.Region):
    """Posts a read of `grant`, a part of `source`'s, into the start of `into`."""
    peer = reader.load_remote(source.local_meta())
    return reader.request(xfer.Remote(peer, grant), into.descs(0, grant.nbytes)).post()


def test_each_peer_pulls_its_own_part_of_one_source_byte_for_byte():
    source = xfer.Agent("source", listen="127.0.0.1:0", threads_per_node=2)
    data = _pattern(8 << 20, 77)
    region = source.register_host(data.copy())
    offer = dist.scatter(source, "s", _parts(region, data))
    assert [name for name, _ in offer.grants()] == ["p0", "p1", "p2", "p3"]
    for i, (name, grant) in enumerate(offer.grants()):
        reader = xfer.Agent(name, threads_per_node=2)
        want = _part_bytes(i, data)
        got = np.zeros(len(want), np.uint8)
        _read_part(reader, source, grant, reader.register_host(got)).wait(timeout_s=30)
        assert np.array_equal(got, want), name


def test_parts_that_share_a_byte_are_refused_and_parts_that_interleave_are_not():
    source = xfer.Agent("source", threads_per_node=2)
    region = source.register_host(np.zeros(1 << 16, np.uint8))
    strided = xfer.DescList([region.desc_strided(0, 16, 64, 4)])

    def at(offset):
        return xfer.DescList([region.desc(offset, 16)])

    dist.scatter(source, "s", [("a", strided), ("b", at(16))])
    for parts in [
        [("a", strided), ("b", at(8))],
        [("a", at(0)), ("b", at(15))],
        [("a", at(0)), ("a", at(32))],
        [],
    ]:
        with pytest.raises(xfer.Invalid):
            dist.scatter(source, "s", parts)


def test_a_revoked_offer_is_refused_to_every_peer_and_revoking_twice_is_harmless():
    source = xfer.Agent("source", threads_per_node=2)
    data = _pattern(8 << 20, 77)
    region = source.register_host(data.copy())
    offer = dist.scatter(source, "s", _parts(region, data))
    offer.revoke()
    offer.revoke()
    reader = xfer.Agent("reader", threads_per_node=2)
    into = reader.register_host(np.zeros(1 << 20, np.uint8))
    for _, grant in offer.grants():
        with pytest.raises(xfer.Revoked):
            _read_part(reader, source, grant, into).wait(timeout_s=30)


def test_a_withdrawn_pending_offer_is_not_read_until_its_parts_are_landed_again():
    source = xfer.Agent("source", threads_per_node=2)
    data = _pattern(8 << 20, 77)
    region = source.register_host(data.copy())
    offer = dist.scatter(source, "s", _parts(region, data), pending=True)
    for _, grant in offer.grants():
        source.landed(grant, [0])
    offer.withdraw()
    reader = xfer.Agent("reader", threads_per_node=2)
    got = np.zeros(1 << 20, np.uint8)
    grant = offer.grants()[0][1]
    posted = _read_part(reader, source, grant, reader.register_host(got))
    time.sleep(0.3)
    assert posted.status()["state"] == "in_progress"
    source.landed(grant, [0])
    posted.wait(timeout_s=30)
    assert np.array_equal(got, _part_bytes(0, data))
    # A revoked offer holds nothing to withdraw.
    offer.revoke()
    offer.withdraw()


def test_a_pending_exchange_offer_is_read_once_its_part_is_landed():
    nodes, exchanges, _ = _group(2, 1)
    grant = exchanges[0].offer(1, nodes[0].part(1), pending=True)
    peer = nodes[1].agent.load_remote(nodes[0].agent.local_meta())
    exchanges[1].pull(0, peer, grant, nodes[1].slot(0))
    landing = threading.Timer(0.3, lambda: nodes[0].agent.landed(grant, [0]))
    landing.start()
    (pair,) = exchanges[1].run()["pairs"]
    landing.join()
    assert pair["error"] is None
    assert np.array_equal(nodes[1].received(0), _expected(0, 1))


def test_a_run_leaves_no_thread_and_no_grant_behind_once_the_nodes_are_closed():
    def once():
        nodes, exchanges, grants = _group(3, 2)
        for dst in range(3):
            for src in range(3):
                if src != dst:
                    _pull(nodes, exchanges, grants, dst, src)
        assert all(p["error"] is None for r in _run_all(exchanges) for p in r["pairs"])
        # Every pull consumed its one use: the grants are gone from the source.
        assert not any(
            nodes[s].agent.revoke(g) for s in range(3) for g in grants[s] if g is not None
        )
        source = nodes[0].agent
        offer = dist.scatter(source, "s", [("a", nodes[0].part(1)), ("b", nodes[0].part(2))])
        offer.revoke()

    once()
    gc.collect()
    base = _threads()
    once()
    gc.collect()
    deadline = time.monotonic() + 30
    while _threads() > base and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _threads() <= base


_NODE = r"""
import os, sys
import numpy as np
import tpu_xfer as xfer
from tpu_xfer import dist

out, part = sys.argv[1], int(sys.argv[2])
agent = xfer.Agent("node2", listen="127.0.0.1:0", threads_per_node=2)
data = np.random.default_rng(5).integers(0, 256, 2 * part, dtype=np.uint8)
region = agent.register_host(data)
ex = dist.exchange(agent, "x", 2, 3, 1)
grants = [ex.offer(to, region.descs(to * part, part)) for to in (0, 1)]


def put(name, b):
    with open(out + name + ".tmp", "wb") as f:
        f.write(b)
    os.rename(out + name + ".tmp", out + name)


put(".meta", agent.local_meta())
put(".g0", grants[0].to_bytes())
put(".g1", grants[1].to_bytes())
# Gone, with its grants out and no one served.
os._exit(0)
"""


def test_a_node_that_died_after_offering_is_a_failed_pair_and_the_others_finish(tmp_path):
    out = str(tmp_path / "node2")
    child = subprocess.Popen([sys.executable, "-c", _NODE, out, str(PART)], env=os.environ.copy())
    # Nodes 0 and 1 of an exchange of three, the third being the child.
    nodes = [_Node(me, 3) for me in range(2)]
    exchanges = [dist.exchange(nodes[me].agent, "y", me, 3, 2) for me in range(2)]
    grants = [
        [None, exchanges[0].offer(1, nodes[0].part(1)), None],
        [exchanges[1].offer(0, nodes[1].part(0)), None, None],
    ]
    deadline = time.monotonic() + 60
    while not os.path.exists(out + ".g1"):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert child.wait(timeout=60) == 0
    with open(out + ".meta", "rb") as f:
        meta = f.read()
    for me in range(2):
        with open(f"{out}.g{me}", "rb") as f:
            grant = xfer.Grant.from_bytes(f.read())
        peer = nodes[me].agent.load_remote(meta)
        exchanges[me].pull(2, peer, grant, nodes[me].in_region.descs(2 * PART, PART))
    _pull(nodes, exchanges, grants, 0, 1)
    _pull(nodes, exchanges, grants, 1, 0)
    started = time.monotonic()
    reports = _run_all(exchanges)
    assert time.monotonic() - started < 30
    for me, report in enumerate(reports):
        pairs = {p["peer"]: p for p in report["pairs"]}
        assert pairs[2]["error"] and pairs[2]["bytes"] == 0
        assert pairs[1 - me]["error"] is None
        assert np.array_equal(nodes[me].received(1 - me), _expected(1 - me, me))
