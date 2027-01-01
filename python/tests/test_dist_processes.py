"""Broadcast across real processes: each node is an OS process with an agent of its own, the plan
is `dist.Broadcast` driven by a coordinator in the test, and the relays are the library's, so the
bytes move over loopback between agents. Each test ends by comparing every surviving node's memory
with the payload chunk by chunk. Orders, events and reports are the library's JSON.

Processes are killed with SIGKILL at chosen points: a middle node, a leaf, a root before its
commit. The coordinator is restarted from the plan's snapshot with the nodes surveyed, and a
failed root is replaced by `add_peer`."""

import pytest
from dist_harness import Cluster, Coordinator
from tpu_xfer import dist

TOTAL, CHUNK = 1_000_003, 1 << 16  # 16 chunks, the last one short
CHAIN3 = [None, 0, 1]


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


def spec(cluster, name, have=()):
    return dist.PeerSpec(name, cluster.nodes[name].meta, have=list(have))


def start(cluster, tree, root="held", fan_out=2):
    """A coordinator over the cluster's nodes in `tree`, its plan started."""
    peers = [spec(cluster, n) for n in cluster.nodes]
    opts = dist.BroadcastOpts(fan_out=fan_out, deadline=300.0)
    plan = dist.Broadcast("bc", dist.Chunks(**cluster.chunks), peers, tree, root, opts)
    coord = Coordinator(cluster, plan, "bc")
    coord.start()
    return coord


def resume(snapshot, survey):
    return dist.Broadcast.resume(snapshot, [dist.RelayInfo.from_dict(i) for i in survey])


def land(coord, chunks):
    for chunk in chunks:
        coord.land("n0", chunk)


def no_child_complete(coord, children):
    return not any(e["kind"] == "complete" for c in children for e in coord.events[c])


@pytest.mark.parametrize("n", [2, 3, 5])
def test_a_chain_of_processes_ends_with_the_payloads_bytes_at_each(make, n):
    cluster = make(n)
    coord = start(cluster, dist.Tree.chain(n), fan_out=1)
    coord.run_until(coord.complete())
    cluster.assert_exact(list(cluster.nodes))


@pytest.mark.parametrize(("n", "k"), [(8, 2), (16, 3)])
def test_a_tree_of_processes_ends_with_the_payloads_bytes_at_each(make, n, k):
    cluster = make(n)
    coord = start(cluster, dist.Tree.fan_out(n, k), fan_out=k)
    coord.run_until(coord.complete())
    cluster.assert_exact(list(cluster.nodes))
    # No node served more readers than its edge slots.
    assert all(len(info["edges"]) <= k for info in cluster.survey("bc"))


@pytest.mark.parametrize(("total", "chunk"), [(1 << 20, 1 << 20), (7, 1), (100, 30)])
def test_a_payload_of_one_chunk_of_one_byte_chunks_or_a_short_last_chunk_ends_exact(
    make, total, chunk
):
    cluster = make(3, total=total, chunk=chunk)
    coord = start(cluster, dist.Tree.chain(3), fan_out=1)
    coord.run_until(coord.complete())
    cluster.assert_exact(list(cluster.nodes))


def test_a_pending_root_landing_chunks_late_and_out_of_order_completes_no_child_before_commit(
    make,
):
    cluster = make(3)
    n = len(cluster.chunks["lens"])
    coord = start(cluster, dist.Tree.chain(3), root="pending", fan_out=1)
    land(coord, reversed(range(n)))
    coord.pump(1.0)
    assert no_child_complete(coord, ["n1", "n2"])
    coord.commit("n0")
    coord.run_until(coord.complete())
    cluster.assert_exact(list(cluster.nodes))
    assert coord.trace.index(("commit", "n0")) < coord.trace.index(("event", "n1", "complete"))


def test_a_pending_root_that_fails_completes_no_child_and_the_chunks_landed_are_held(make):
    cluster = make(3)
    n = len(cluster.chunks["lens"])
    coord = start(cluster, dist.Tree.chain(3), root="pending", fan_out=1)
    land(coord, range(n // 2))
    coord.run_until(lambda: coord.landed("n1") > 0)
    coord.fail("n0")
    coord.run_until(lambda: coord.plan.report()["status"].get("failure") == "root_failed")
    assert no_child_complete(coord, ["n1", "n2"])
    held = {p["id"]: p["held"] for p in coord.plan.report()["peers"]}
    want = cluster.expected()
    for name in ("n1", "n2"):
        assert all(cluster.digests(name)[i] == want[i] for i in held[name])


@pytest.mark.parametrize(("n", "victim"), [(8, "n1"), (8, "n2"), (4, "n1")])
def test_a_middle_node_killed_mid_broadcast_leaves_its_children_complete_and_exact(make, n, victim):
    cluster = make(n)
    k = 2 if n == 8 else 1
    count = len(cluster.chunks["lens"])
    coord = start(cluster, dist.Tree.fan_out(n, k), root="pending", fan_out=k)
    land(coord, range(count // 2))
    coord.run_until(lambda: coord.landed(victim) > 0)
    coord.kill(victim)
    land(coord, range(count // 2, count))
    coord.commit("n0")
    coord.run_until(coord.complete())
    cluster.assert_exact(cluster.live())
    assert victim not in cluster.live()


def test_a_killed_leaf_leaves_the_other_nodes_complete_and_exact(make):
    cluster = make(8)
    count = len(cluster.chunks["lens"])
    coord = start(cluster, dist.Tree.fan_out(8, 2), root="pending")
    land(coord, range(count // 2))
    coord.run_until(lambda: coord.landed("n7") > 0)
    coord.kill("n7")
    land(coord, range(count // 2, count))
    coord.commit("n0")
    coord.run_until(coord.complete())
    cluster.assert_exact(cluster.live())


def test_a_root_killed_before_commit_fails_the_broadcast_and_a_replacement_root_finishes_it(make):
    cluster = make(4)
    count = len(cluster.chunks["lens"])
    coord = start(cluster, dist.Tree.fan_out(4, 2), root="pending")
    land(coord, range(count // 2))
    coord.run_until(lambda: all(coord.landed(c) > 0 for c in ("n1", "n2")))
    coord.kill("n0")
    coord.run_until(lambda: coord.plan.report()["status"].get("failure") == "root_failed")
    assert no_child_complete(coord, ["n1", "n2", "n3"])
    cluster.start("spare")
    replacement = spec(cluster, "spare", have=range(count))
    coord.apply(coord.plan.add_peer(replacement))
    coord.run_until(coord.complete())
    cluster.assert_exact(cluster.live())


@pytest.mark.parametrize("landed", ["none", "half", "all but the last", "all"])
def test_a_peer_joining_at_any_point_of_the_broadcast_ends_exact(make, landed):
    cluster = make(3)
    count = len(cluster.chunks["lens"])
    coord = start(cluster, dist.Tree.chain(3), root="pending", fan_out=1)
    upto = {"none": 0, "half": count // 2, "all but the last": count - 1, "all": count}[landed]
    land(coord, range(upto))
    if landed == "all":
        coord.commit("n0")
        coord.run_until(coord.complete())
    cluster.start("late")
    coord.apply(coord.plan.add_peer(spec(cluster, "late")))
    land(coord, range(upto, count))
    if landed != "all":
        coord.commit("n0")
    coord.run_until(coord.complete())
    cluster.assert_exact(cluster.live())


def test_a_joiner_that_holds_chunks_does_not_read_them_again(make):
    cluster = make(2)
    count = len(cluster.chunks["lens"])
    coord = start(cluster, dist.Tree.chain(2), fan_out=1)
    coord.run_until(coord.complete())
    cluster.start("late")
    have = list(range(count // 2))
    coord.apply(coord.plan.add_peer(spec(cluster, "late", have=have)))
    coord.run_until(coord.complete())
    cluster.assert_exact(cluster.live())
    (done,) = [e for e in coord.events["late"] if e["kind"] == "complete"]
    lens = cluster.chunks["lens"]
    assert done["report"]["held_at_start"] == len(have)
    assert done["report"]["bytes"] == sum(lens[count // 2 :])


def test_a_coordinator_restarted_from_a_snapshot_finishes_the_broadcast_with_its_root_kind(make):
    cluster = make(5)
    count = len(cluster.chunks["lens"])
    coord = start(cluster, dist.Tree.fan_out(5, 2), root="pending")
    land(coord, range(count // 2))
    coord.run_until(lambda: all(coord.landed(f"n{i}") > 0 for i in (1, 2)))
    again = coord.restart(resume)
    land(again, range(count // 2, count))
    again.commit("n0")
    again.run_until(again.complete())
    cluster.assert_exact(list(cluster.nodes))


def test_an_abandoned_broadcast_leaves_no_relay_open(make):
    cluster = make(4)
    coord = start(cluster, dist.Tree.fan_out(4, 2), root="pending")
    coord.pump(0.5)
    coord.apply(coord.plan.cancel())
    coord.run_until(lambda: all(i["state"] == "closed" for i in cluster.survey("bc")))
