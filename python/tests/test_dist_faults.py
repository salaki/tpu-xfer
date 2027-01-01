"""Broadcast across real processes under faults: random trees with a random SIGKILL, a chunk
flipped in a holder's memory, and a source that stops sending mid-read.

Every test ends by comparing each surviving node's memory with the payload, chunk by chunk. The
random test runs 200 seeds, split over eight tests so that pytest-xdist runs them side by side."""

import json
import queue
import random
import socket
import threading
import time

import pytest
from dist_harness import Cluster, Coordinator
from tpu_xfer import Error, dist

SEEDS = 200
SHARDS = 8
TOTAL, CHUNK = 1_000_003, 1 << 16  # 16 chunks, the last one short


def spec(cluster, name, have=()):
    return dist.PeerSpec(name, cluster.nodes[name].meta, have=list(have))


def start(cluster, tree, root, fan_out):
    """A coordinator over the cluster's nodes in `tree`, its plan started."""
    peers = [spec(cluster, n) for n in cluster.nodes]
    opts = dist.BroadcastOpts(fan_out=fan_out, deadline=300.0)
    plan = dist.Broadcast("bc", dist.Chunks(**cluster.chunks), peers, tree, root, opts)
    coord = Coordinator(cluster, plan, "bc")
    coord.start()
    return coord


def land(coord, chunks):
    for chunk in chunks:
        coord.land("n0", chunk)


def shape_of(rng):
    """A random tree: its parents, the edge slots each peer needs, and its name."""
    shape = rng.choice(["chain", "star", "fan-out 2", "fan-out 3"])
    if shape == "chain":
        n = rng.randint(3, 6)
        return dist.Tree.chain(n), 1, shape
    if shape == "star":
        n = rng.randint(3, 6)
        return dist.Tree.star(n), n - 1, shape
    k = int(shape[-1])
    return dist.Tree.fan_out(rng.randint(4, 9), k), k, shape


def run_seed(seed, tmp_path):
    """One broadcast of a random tree from a pending root, with the SIGKILL of a middle node, a
    leaf or the root at a random point before the commit, and, of a node that is not the root, a
    replacement that joins at random."""
    rng = random.Random(seed)
    tree, fan_out, shape = shape_of(rng)
    n = len(tree.parent)
    parents = {p for p in tree.parent if p is not None}
    kinds = {
        "root": [0],
        "middle": [i for i in range(1, n) if i in parents],
        "leaf": [i for i in range(1, n) if i not in parents],
    }
    kind = rng.choice([k for k, nodes in kinds.items() if nodes])
    victim = f"n{rng.choice(kinds[kind])}"
    log_dir = tmp_path / f"seed{seed}"
    log_dir.mkdir()
    cluster = Cluster(log_dir, TOTAL, CHUNK, seed=seed)
    try:
        cluster.start(*[f"n{i}" for i in range(n)])
        count = len(cluster.chunks["lens"])
        coord = start(cluster, tree, "pending", fan_out)
        first = rng.randint(1, count - 1)
        land(coord, range(first))
        if kind == "root":
            children = [f"n{i}" for i in range(n) if tree.parent[i] == 0]
            coord.run_until(lambda: any(coord.landed(c) > 0 for c in children))
        else:
            coord.run_until(lambda: coord.landed(victim) > 0)
        coord.pump(rng.uniform(0.0, 0.2))
        coord.kill(victim)
        if kind == "root":
            coord.run_until(lambda: coord.plan.report()["status"].get("failure") == "root_failed")
            cluster.start("spare")
            coord.apply(coord.plan.add_peer(spec(cluster, "spare", have=range(count))))
        else:
            land(coord, range(first, count))
            if rng.random() < 0.5:
                have = sorted(rng.sample(range(count), rng.randint(0, count)))
                cluster.start("spare")
                coord.apply(coord.plan.add_peer(spec(cluster, "spare", have=have)))
            coord.commit("n0")
        coord.run_until(coord.complete())
        cluster.assert_exact(cluster.live())
        assert victim not in cluster.live()
    except BaseException as e:
        e.add_note(f"seed {seed}: {shape} of {n}, {kind} {victim} killed")
        raise
    finally:
        cluster.close()


@pytest.mark.parametrize("shard", range(SHARDS))
def test_random_trees_with_a_random_kill_end_exact_at_every_survivor(tmp_path, shard):
    failed = {}
    for seed in range(shard, SEEDS, SHARDS):
        try:
            run_seed(seed, tmp_path)
        except (AssertionError, TimeoutError, queue.Empty, Error) as e:
            failed[seed] = f"{e!r} {getattr(e, '__notes__', [])}"
    assert not failed, failed


@pytest.fixture
def make(tmp_path):
    """`make(n, total=..., chunk=...)` starts nodes n0..n{n-1} and returns the cluster."""
    clusters = []

    def make(n, total=TOTAL, chunk=CHUNK):
        cluster = Cluster(tmp_path, total, chunk)
        cluster.start(*[f"n{i}" for i in range(n)])
        clusters.append(cluster)
        return cluster

    yield make
    for cluster in clusters:
        cluster.close()


@pytest.mark.parametrize(("n", "k"), [(3, 1), (5, 2), (8, 3)])
def test_a_chunk_flipped_in_a_holder_is_caught_by_the_reader_and_repaired_from_another_holder(
    make, n, k
):
    cluster = make(n)
    count = len(cluster.chunks["lens"])
    coord = start(cluster, dist.Tree.fan_out(n, k), "held", k)
    coord.run_until(coord.complete())
    cluster.start("late")
    orders = coord.plan.add_peer(spec(cluster, "late"))
    (holder,) = [o["holder"] for o in orders if o["kind"] == "open_edge"]
    flipped = random.Random(n).randrange(count)
    cluster.nodes[holder].call("flip", chunk=flipped)
    coord.apply(orders)
    coord.run_until(coord.complete())
    cluster.assert_exact([name for name in cluster.live() if name != holder])
    (failed,) = [e for e in coord.events["late"] if e["kind"] == "source_failed"]
    assert (failed["from"], failed["fail"], failed["chunk"]) == (holder, "corrupt", flipped)
    # The flipped holder was not repaired: its own bytes are what the reader refused.
    assert cluster.digests(holder) != cluster.expected()


class StallProxy:
    """A forwarder to `target` that, once `limit` bytes have gone from the server to its clients,
    forwards nothing more and keeps every connection open: a source that stops sending mid-read."""

    def __init__(self, target, limit):
        self.target, self.limit, self.sent = target, limit, 0
        self.stalled = threading.Event()
        self._lock = threading.Lock()
        self._socks = []
        self._server = socket.create_server(("127.0.0.1", 0))
        self.address = "{}:{}".format(*self._server.getsockname())
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                down, _ = self._server.accept()
                up = socket.create_connection(self.target)
            except OSError:
                return
            self._socks += [down, up]
            threading.Thread(target=self._pipe, args=(down, up, False), daemon=True).start()
            threading.Thread(target=self._pipe, args=(up, down, True), daemon=True).start()

    def _pipe(self, src, dst, from_server):
        try:
            while data := src.recv(1 << 16):
                if from_server:
                    with self._lock:
                        data = data[: max(0, self.limit - self.sent)]
                        self.sent += len(data)
                        if self.sent >= self.limit:
                            self.stalled.set()
                    if not data:
                        continue
                dst.sendall(data)
        except OSError:
            pass

    def close(self):
        self._server.close()
        for sock in self._socks:
            try:
                sock.close()
            except OSError:
                pass


def next_message(cluster, deadline, want):
    """The first message the nodes wrote after now for which `want(name, msg)` holds."""
    while True:
        name, msg = cluster.hub.get(timeout=max(0.0, deadline - time.monotonic()))
        if want(name, msg):
            return name, msg


def test_a_source_that_stops_sending_mid_read_is_failed_for_a_stall_and_the_other_holder_serves(
    tmp_path,
):
    total, chunk, stall = 4 << 20, 1 << 18, 2.5
    cluster = Cluster(tmp_path, total, chunk)
    proxy = None
    try:
        cluster.start("a", "b", "c")
        chunks = dist.Chunks(**cluster.chunks)
        held, node = {"kind": "root", "root": "held"}, {"kind": "node"}
        for name, role in [("a", held), ("b", held), ("c", node)]:
            params = dist.RelayParams("stall", name, role, chunks, [], 120.0, stall)
            cluster.nodes[name].send(
                {"cmd": "order", "order": {"kind": "spawn", "params": params.to_dict()}}
            )
        deadline = time.monotonic() + 60
        grants = {}
        for holder in ("a", "b"):
            order = {"kind": "open_edge", "holder": holder, "child": "c"}
            cluster.nodes[holder].send({"cmd": "order", "order": order})
            _, msg = next_message(
                cluster, deadline, lambda _, m, h=holder: m["type"] == "grant" and m["holder"] == h
            )
            grants[holder] = msg["grant"]

        def add_source(holder, meta):
            order = {
                "kind": "add_source",
                "peer": "c",
                "from": holder,
                "meta": meta.hex(),
                "grant": grants[holder],
            }
            cluster.nodes["c"].send({"cmd": "order", "order": order})

        # c reads from a alone, over a link that stops after 600 KiB, so that c has reads in
        # flight that never land; a source fails for a stall only while another is live.
        proxy = StallProxy(tuple(_data_address(cluster.nodes["a"].meta)), 600 << 10)
        add_source("a", _through(cluster.nodes["a"].meta, proxy.address))
        assert proxy.stalled.wait(30)
        t0 = time.monotonic()
        add_source("b", cluster.nodes["b"].meta)
        seen = []

        def done(name, msg):
            if name == "c" and msg["type"] == "event":
                seen.append(msg["event"])
            return name == "c" and msg["type"] == "event" and msg["event"]["kind"] == "complete"

        next_message(cluster, time.monotonic() + 60, done)
        failed = [e for e in seen if e["kind"] == "source_failed"]
        assert [(e["from"], e["fail"]) for e in failed] == [("a", "stall")], seen
        assert time.monotonic() - t0 < 30
        cluster.assert_exact(["c"])
    finally:
        if proxy is not None:
            proxy.close()
        cluster.close()


def _data_address(meta):
    host, port = json.loads(meta)["data"].rsplit(":", 1)
    return host, int(port)


def _through(meta, address):
    """`meta` with its data address replaced by `address`, so that reads of the peer go there."""
    peer = json.loads(meta)
    peer["data"], peer["addrs"] = address, []
    return json.dumps(peer).encode()
