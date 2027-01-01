"""The multi-process harness, tested against fakes: nodes are real processes with real agents that
copy real bytes over loopback, but the relay and the plan are the stand-ins of `dist_fakes.py`
(store and forward over a tree), so these tests hold the harness to what it promises before the
library's relays and plan are behind it: that it starts the processes, carries orders and events
between the plan and the nodes, kills a node, adds a peer, restarts the coordinator from a
snapshot, and compares bytes."""

import json

import pytest
from dist_fakes import FakePlan, FakeRelay
from dist_harness import Cluster, Coordinator, NodeDied, digests, even_lens, payload, windows
from tpu_xfer import dist

TOTAL, CHUNK = 1_000_003, 1 << 16  # the last of 16 chunks holds 16 963 bytes


@pytest.fixture
def make(tmp_path):
    """`make(n, **kw)` starts n fake-relay nodes n0..n{n-1} and returns the cluster."""
    clusters = []

    def make(n, read_delay=0.0, total=TOTAL):
        cluster = Cluster(tmp_path, total, CHUNK, relay="fake", read_delay=read_delay)
        cluster.start(*[f"n{i}" for i in range(n)])
        clusters.append(cluster)
        return cluster

    yield make
    for cluster in clusters:
        cluster.close()


def start(cluster, parents, root="held"):
    """A coordinator over the cluster's nodes, in the tree `parents` gives, started."""
    peers = [cluster.spec(n) for n in cluster.nodes]
    plan = FakePlan("bc", cluster.chunks, peers, parents, root)
    coord = Coordinator(cluster, plan, "bc")
    coord.start()
    return coord


CHAIN = [None, 0, 1, 2, 3]
TREE_K2 = [None, 0, 0, 1, 1, 2, 2, 3]


def test_the_chunk_grid_covers_the_payload_with_a_short_last_chunk():
    lens = even_lens(TOTAL, CHUNK)
    assert len(lens) == 16 and lens[:15] == [CHUNK] * 15 and lens[15] == 16963
    assert windows(lens)[-1] == (TOTAL - 16963, TOTAL)
    assert len(digests(payload(7, TOTAL), lens)) == 16
    assert even_lens(5, 1) == [1] * 5 and even_lens(8, 4) == [4, 4]


def test_each_node_is_a_process_with_an_agent_of_its_own(make):
    cluster = make(4)
    pids = {node.proc.pid for node in cluster.nodes.values()}
    assert len(pids) == 4
    metas = [json.loads(node.meta) for node in cluster.nodes.values()]
    # Each agent has its own process id and its own control port, so peers read each other over
    # the network, not by memcpy.
    assert len({m["process"] for m in metas}) == 4
    assert len({m["ctl"] for m in metas}) == 4 and None not in {m["ctl"] for m in metas}


def test_the_clusters_grid_and_peer_specs_are_the_librarys_encodings(make):
    cluster = make(2)
    assert cluster.chunks == dist.Chunks.even(TOTAL, CHUNK, cluster.chunks["content"]).to_dict()
    spec = cluster.spec("n1", have=[0, 3], place=["z", "h1"])
    assert dist.PeerSpec.from_dict(spec).to_dict() == spec
    plan = FakePlan(
        "bc", cluster.chunks, [cluster.spec(n) for n in cluster.nodes], [None, 0], "held"
    )
    assert dist.Chunks.from_dict(plan.start()[0]["params"]["chunks"]) == dist.Chunks.from_dict(
        cluster.chunks
    )


def test_a_chain_of_three_processes_ends_with_the_payloads_bytes_at_each(make):
    cluster = make(3)
    coord = start(cluster, [None, 0, 1])
    coord.run_until(coord.complete())
    cluster.assert_exact(["n0", "n1", "n2"])
    # Store and forward: each node completes after the one it reads from.
    done = [peer for kind, peer, what in coord.trace if what == "complete"]
    assert done == ["n0", "n1", "n2"]


def test_a_tree_of_eight_processes_ends_with_the_payloads_bytes_at_each(make):
    cluster = make(8)
    coord = start(cluster, TREE_K2)
    coord.run_until(coord.complete())
    cluster.assert_exact(list(cluster.nodes))
    # Every node but the root read from its parent in the tree.
    assert {o["peer"]: o["from"] for o in coord.orders if o["kind"] == "add_source"} == {
        f"n{i}": f"n{p}" for i, p in enumerate(TREE_K2) if p is not None
    }


def test_the_bytes_check_names_a_node_whose_bytes_differ(make):
    cluster = make(2)
    coord = start(cluster, [None, 0])
    coord.run_until(coord.complete())
    cluster.nodes["n1"].call("flip", chunk=3)
    with pytest.raises(AssertionError, match="n1 holds other bytes"):
        cluster.assert_exact(["n0", "n1"])


def test_a_middle_node_killed_while_its_child_reads_leaves_the_rest_complete_and_exact(make):
    cluster = make(4, read_delay=1.0)
    coord = start(cluster, [None, 0, 1, 2])
    coord.run_until(
        lambda: any(o["kind"] == "add_source" and o["peer"] == "n2" for o in coord.orders)
    )
    coord.kill("n1")
    coord.run_until(coord.complete())
    cluster.assert_exact(["n0", "n2", "n3"])
    assert not cluster.nodes["n1"].alive
    # n2 was told to read from n1, which failed it, and read from the root.
    assert {"source_failed"} <= {e["kind"] for e in coord.events["n2"]}
    assert cluster.survey("bc")  # the survivors answer; the killed node's relay is not in it
    assert {i["peer"] for i in cluster.survey("bc")} == {"n0", "n2", "n3"}


def test_a_killed_leaf_leaves_the_other_nodes_complete_and_exact(make):
    cluster = make(4)
    coord = start(cluster, [None, 0, 0, 1])
    coord.kill("n3")
    coord.run_until(coord.complete())
    cluster.assert_exact(["n0", "n1", "n2"])


def test_a_process_that_dies_unkilled_fails_the_run_with_its_log(make):
    cluster = make(2)
    coord = start(cluster, [None, 0])
    coord.run_until(coord.complete())
    cluster.nodes["n1"].proc.kill()
    with pytest.raises(NodeDied, match="n1"):
        coord.run_until(lambda: False, timeout=10)
    cluster.nodes["n1"].killed = True


def test_a_pending_root_that_lands_chunks_late_and_out_of_order_completes_no_child_before_commit(
    make,
):
    cluster = make(3)
    coord = start(cluster, [None, 0, 1], root="pending")
    n = len(cluster.chunks["lens"])
    for chunk in reversed(range(n)):
        coord.land("n0", chunk)
    coord.pump(1.0)
    assert not any(e["kind"] == "complete" for peer in ("n1", "n2") for e in coord.events[peer])
    coord.commit("n0")
    coord.run_until(coord.complete())
    cluster.assert_exact(["n0", "n1", "n2"])
    assert coord.trace.index(("commit", "n0")) < coord.trace.index(("event", "n1", "complete"))


def test_a_pending_root_killed_before_commit_is_replaced_by_a_peer_that_holds_every_chunk(make):
    cluster = make(3)
    coord = start(cluster, [None, 0, 1], root="pending")
    for chunk in range(len(cluster.chunks["lens"]) // 2):
        coord.land("n0", chunk)
    coord.kill("n0")
    coord.pump(0.5)
    assert not any(e["kind"] == "complete" for e in coord.events["n1"] + coord.events["n2"])
    cluster.start("spare")
    spare = cluster.spec("spare", have=range(len(cluster.chunks["lens"])))
    coord.apply(coord.plan.add_peer(spare))
    coord.run_until(coord.complete())
    cluster.assert_exact(["spare", "n1", "n2"])


@pytest.mark.parametrize("have", [[], [0, 1, 2, 3, 4, 5, 6, 7]])
def test_a_late_joiner_after_completion_ends_exact_whether_or_not_it_holds_chunks(make, have):
    cluster = make(3)
    coord = start(cluster, [None, 0, 1])
    coord.run_until(coord.complete())
    cluster.start("late")
    coord.apply(coord.plan.add_peer(cluster.spec("late", have=have)))
    coord.run_until(coord.complete())
    cluster.assert_exact(["n0", "n1", "n2", "late"])
    spawn = next(o for o in coord.orders if o["kind"] == "spawn" and o["peer"] == "late")
    assert spawn["params"]["have"] == have


def test_a_coordinator_restarted_from_a_snapshot_finishes_a_broadcast_whose_grant_it_lost(make):
    cluster = make(5, read_delay=0.5)
    coord = start(cluster, CHAIN)
    coord.run_until(lambda: any(e["kind"] == "complete" for e in coord.events["n1"]))
    # n1 has opened an edge to n2, and the grant it answered with is in a coordinator that died.
    again = coord.restart(FakePlan.resume)
    assert again is not coord
    assert {"kind": "close_edge", "holder": "n1", "child": "n2"} in again.orders
    again.run_until(again.complete())
    cluster.assert_exact(list(cluster.nodes))


def test_a_coordinator_restarted_with_a_node_gone_closes_that_node_in_the_new_plan(make):
    cluster = make(4)
    coord = start(cluster, [None, 0, 0, 1])
    coord.run_until(coord.complete(["n0"]))
    cluster.nodes["n3"].kill()
    again = coord.restart(FakePlan.resume)
    again.run_until(again.complete())
    cluster.assert_exact(["n0", "n1", "n2"])
    assert "n3" in again.plan.suspect


def test_the_fakes_have_the_methods_the_librarys_plan_and_relay_have():
    plan = {"start", "on_event", "on_grant", "add_peer", "mark_suspect", "cancel", "report"}
    relay = {
        "add_source", "drop_source", "open_edge", "close_edge", "land", "commit", "fail",
        "watch", "close",
    }  # fmt: skip
    assert plan | {"snapshot"} <= set(dir(dist.Broadcast)) & set(dir(FakePlan))
    assert relay <= set(dir(dist.Relay)) & set(dir(FakeRelay))
