"""The broadcast plan through its Python mirror: the orders it gives for the events a coordinator
feeds it, as dicts whose `kind` names the order. The plan's behaviour is tested in Rust
(`tests/dist_broadcast.rs`); these tests check the encoding and the calls."""

import pytest
from tpu_xfer import Invalid
from tpu_xfer.dist import Broadcast, BroadcastOpts, Chunks, PeerSpec, RelayInfo, Tree

CHUNKS = Chunks.even(400, 100, "v1")


def peers(n):
    return [PeerSpec(f"p{i}", meta=f"meta-p{i}".encode(), place=[f"h{i}"]) for i in range(n)]


def plan(tree, root="held", **opts):
    return Broadcast("b1", CHUNKS, peers(len(tree.parent)), tree, root, BroadcastOpts(**opts))


def opens(orders):
    return [(o["holder"], o["child"]) for o in orders if o["kind"] == "open_edge"]


def closes(orders):
    return [(o["holder"], o["child"]) for o in orders if o["kind"] == "close_edge"]


def serve(plan, orders):
    out = []
    for holder, child in opens(orders):
        out += plan.on_grant(holder, child, f"grant {holder}>{child}".encode())
    return out


def landed(chunks):
    return {"kind": "landed", "chunks": chunks, "bytes": chunks * 100}


def failed(source, fail="error"):
    return {"kind": "source_failed", "from": source, "fail": fail, "chunk": None, "why": "test"}


def test_start_spawns_every_peer_then_opens_the_tree_edges():
    orders = plan(Tree.fan_out(4, 2)).start()
    assert [o["kind"] for o in orders] == ["spawn"] * 4 + ["open_edge"] * 3
    assert opens(orders) == [("p0", "p1"), ("p0", "p2"), ("p1", "p3")]
    root = orders[0]["params"]
    assert root["role"] == {"kind": "root", "root": "held"}
    assert root["have"] == [0, 1, 2, 3]
    assert orders[1]["params"]["role"] == {"kind": "node"}


def test_a_grant_becomes_an_add_source_with_the_holders_meta():
    broadcast = plan(Tree.chain(2))
    broadcast.start()
    orders = broadcast.on_grant("p0", "p1", b"\x01\x02\x03")
    assert orders == [
        {
            "kind": "add_source",
            "peer": "p1",
            "from": "p0",
            "meta": b"meta-p0".hex(),
            "grant": "010203",
        }
    ]


def test_a_reader_whose_source_failed_is_given_the_other_holders():
    broadcast = plan(Tree([None, 0, 0, 1]))
    serve(broadcast, broadcast.start())
    broadcast.on_event("p2", landed(1))
    orders = broadcast.on_event("p3", failed("p1"))
    assert closes(orders) == [("p1", "p3")]
    assert opens(orders) == [("p0", "p3"), ("p2", "p3")]
    adds = serve(broadcast, orders)
    assert [(o["peer"], o["from"]) for o in adds] == [("p3", "p0"), ("p3", "p2")]
    report = broadcast.report()
    assert report["peers"][3]["repairs"] == 2


def test_a_replacement_root_serves_the_peer_its_predecessor_starved():
    broadcast = plan(Tree.chain(3), root="pending")
    serve(broadcast, broadcast.start())
    broadcast.on_event("p1", landed(2))
    broadcast.on_event("p0", {"kind": "closed", "why": "stage failed"})
    assert broadcast.report()["status"] == {"kind": "failed", "failure": "root_failed"}
    orders = broadcast.add_peer(PeerSpec("p3", meta=b"meta-p3", have=[0, 1, 2, 3]))
    assert orders[0]["kind"] == "spawn"
    assert orders[0]["params"]["role"] == {"kind": "root", "root": "held"}
    assert opens(orders) == [("p3", "p1")]
    assert broadcast.report()["status"] == {"kind": "running"}


def test_cancel_closes_every_peer_and_ends_the_broadcast():
    broadcast = plan(Tree.chain(2))
    broadcast.start()
    orders = broadcast.cancel()
    assert [(o["kind"], o["peer"]) for o in orders] == [("close", "p0"), ("close", "p1")]
    assert broadcast.report()["status"] == {"kind": "failed", "failure": "cancelled"}


def test_a_resumed_plan_continues_from_a_snapshot_and_a_survey():
    broadcast = plan(Tree.chain(3))
    serve(broadcast, broadcast.start())
    survey = [
        RelayInfo("b1", "p0", "complete", [0, 1, 2, 3], [], ["p1"]),
        RelayInfo("b1", "p1", "reading", [0, 1], ["p0"], []),
        RelayInfo("b1", "p2", "idle", [], [], []),
    ]
    resumed, orders = Broadcast.resume(broadcast.snapshot(), survey)
    # p2 has no source, and p1 has no edge to it: the plan asks for one.
    assert opens(orders) == [("p0", "p2"), ("p1", "p2")]
    peers_after = resumed.report()["peers"]
    assert [p["status"] for p in peers_after] == ["complete", "reading", "waiting"]
    assert peers_after[1]["held"] == [0, 1]


def test_what_the_plan_refuses_is_invalid():
    broadcast = plan(Tree.chain(2))
    broadcast.start()
    with pytest.raises(Invalid):
        broadcast.add_peer(PeerSpec("p1", meta=b"x"))
    with pytest.raises(Invalid):
        Broadcast.resume(b"not a snapshot", [])
    with pytest.raises(Invalid):
        Broadcast("b1", CHUNKS, peers(2), Tree.chain(2), "sideways")
    with pytest.raises(Invalid):
        Broadcast("b1", CHUNKS, peers(2), Tree.chain(2), "held", BroadcastOpts(max_sources=0))
