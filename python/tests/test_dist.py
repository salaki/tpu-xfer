"""The distributed primitives' pure values from Python: the chunk grid, the trees, and the layout
that places a late joiner or a replacement root, with each value's dict and bytes encodings. The
Rust tests (`tests/dist_layout.rs`) cover the placement rules; these check that Python reaches
the same plans and that the encodings read back."""

import json

import pytest
import tpu_xfer as xfer
from tpu_xfer import dist


def peer(id, place=(), **kw):
    return dist.PeerSpec(id, meta=id.encode(), place=list(place), **kw)


def peers(n):
    return [peer(f"p{i}", [f"h{i}"]) for i in range(n)]


def grid(n=4):
    return dist.Chunks.even(n * 100, 100, "v1")


def layout(n, tree, fan_out):
    return dist.Layout(grid(), peers(n), tree, fan_out)


def read(reader, source, chunks):
    return dist.Read(reader, source, chunks)


def test_an_even_grid_covers_the_payload_with_a_short_last_chunk():
    c = dist.Chunks.even(1000, 300, "v1")
    assert c.lens == [300, 300, 300, 100] and c.content == "v1"
    assert (c.count(), c.total()) == (4, 1000)
    assert [c.window(i) for i in range(4)] == [(0, 300), (300, 600), (600, 900), (900, 1000)]
    assert dist.Chunks.even(5, 128).lens == [5]
    assert dist.Chunks.even(5, 1).lens == [1] * 5
    assert dist.Chunks.even(1 << 30).count() == 8
    assert c.missing([1, 3]) == [0, 2]


def test_an_empty_payload_or_chunk_or_a_bad_have_set_is_refused():
    for total, chunk in [(0, 100), (100, 0)]:
        with pytest.raises(xfer.Invalid):
            dist.Chunks.even(total, chunk)
    with pytest.raises(xfer.Invalid):
        dist.Chunks.from_dict({"lens": [10, 0], "content": "v1"})
    with pytest.raises(xfer.Invalid):
        dist.Layout(grid(), [peer("a", have=[3, 1])], dist.Tree([None]), 2)


def test_chain_star_and_fan_out_give_each_peer_its_parent():
    assert dist.Tree.chain(4).parent == [None, 0, 1, 2]
    assert dist.Tree.star(4).parent == [None, 0, 0, 0]
    assert dist.Tree.fan_out(8, 2).parent == [None, 0, 0, 1, 1, 2, 2, 3]
    assert dist.Tree.fan_out(7, 3).parent == [None, 0, 0, 0, 1, 1, 1]
    t = dist.Tree.fan_out(7, 2)
    assert t.children(2) == [5, 6] and t.depth(6) == 2 and t.height() == 2
    with pytest.raises(xfer.Invalid):
        dist.Tree.fan_out(4, 0)


def test_host_first_keeps_an_edge_inside_the_longest_shared_place():
    p = [
        peer("p0", ["z0", "r0", "h0"]),
        peer("p1", ["z0", "r1", "h1"]),
        peer("p2", ["z0", "r0", "h2"]),
        peer("p3", ["z1", "r2", "h3"]),
        peer("p4", ["z0", "r0", "h4"]),
    ]
    assert dist.Tree.host_first(p, 2).parent == [None, 2, 0, 2, 0]
    assert dist.Tree.host_first(p, 1).parent == [None, 4, 0, 1, 2]
    assert dist.Tree.host_first(peers(10), 3) == dist.Tree.fan_out(10, 3)
    p[0] = peer("p0", leaf_only=True)
    with pytest.raises(xfer.Invalid):
        dist.Tree.host_first(p, 2)


def test_grouped_enters_each_engine_once():
    # 8 engines of 2 hosts: one edge into each engine, where host_first makes one into each host.
    p = [peer(f"p{i}", ["z0", f"e{i // 2}", f"h{i % 2}"]) for i in range(16)]

    def across(t):
        edges = [(c, q) for c, q in enumerate(t.parent) if q is not None]
        return sum(p[c].place[1] != p[q].place[1] for c, q in edges)

    assert across(dist.Tree.grouped(p, 2)) == 7
    assert across(dist.Tree.host_first(p, 2)) == 14
    assert dist.Tree.grouped(peers(10), 3) == dist.Tree.fan_out(10, 3)
    with pytest.raises(xfer.Invalid):
        dist.Tree.grouped(p, 0)


def test_each_peer_reads_from_its_parent_the_chunks_it_lacks():
    p = peers(4)
    p[1] = peer("p1", ["h1"], have=[0, 1])
    p[2] = peer("p2", ["h2"], have=[0, 1, 2, 3])
    lay = dist.Layout(grid(), p, dist.Tree.chain(4), 1)
    assert lay.reads() == [read(1, 0, [2, 3]), read(3, 2, [0, 1, 2, 3])]


def test_a_late_joiner_reads_under_a_peer_with_a_free_edge_slot():
    lay = layout(3, dist.Tree.fan_out(3, 2), 2)
    assert lay.add_peer(peer("late", ["h9"])) == [read(3, 1, [0, 1, 2, 3])]
    assert lay.add_peer(peer("later", ["h10"])) == [read(4, 2, [0, 1, 2, 3])]
    assert lay.tree.parent == [None, 0, 0, 1, 2]
    assert [p.id for p in lay.peers][-2:] == ["late", "later"]


def test_a_late_joiner_prefers_a_peer_in_its_own_place_and_reads_only_what_it_lacks():
    p = peers(3)
    p[1] = peer("p1", ["z0", "r0", "h1"])
    p[2] = peer("p2", ["z0", "r1", "h2"])
    lay = dist.Layout(grid(), p, dist.Tree.star(3), 3)
    joiner = peer("late", ["z0", "r1", "h7"], have=[0, 1])
    assert lay.add_peer(joiner) == [read(3, 2, [2, 3])]


def test_a_replacement_root_serves_the_peers_its_predecessor_starved():
    lay = layout(5, dist.Tree.fan_out(5, 2), 2)
    starved = lay.remove("p0")
    assert starved == [0, 1]
    root = peer("root2", ["h9"], have=[0, 1, 2, 3])
    added = lay.add_peer(root, starved)
    assert added == [read(0, 4, [0, 1, 2, 3]), read(1, 4, [0, 1, 2, 3])]
    assert lay.tree.parent == [4, 4, 0, 0, None]
    assert lay.tree.height() == 2


def test_a_refused_call_changes_nothing():
    lay = layout(5, dist.Tree.fan_out(5, 2), 2)
    before = lay.to_bytes()
    for bad in [peer("p2"), peer("late", have=[9])]:
        with pytest.raises(xfer.Invalid):
            lay.add_peer(bad)
    with pytest.raises(xfer.Invalid):
        lay.add_peer(peer("late"), [42])
    with pytest.raises(xfer.Invalid):
        lay.remove("nobody")
    assert lay.to_bytes() == before


def test_the_same_calls_give_the_same_bytes():
    def build():
        lay = layout(5, dist.Tree.fan_out(5, 2), 2)
        starved = lay.remove("p1")
        lay.add_peer(peer("a", ["h5"]), starved)
        lay.add_peer(peer("b", ["h6"], have=[0, 1, 2, 3]))
        return lay

    assert build().to_bytes() == build().to_bytes()
    assert build() == build()


VALUES = {
    "chunks": lambda: dist.Chunks.even(1000, 300, "v1"),
    "peer": lambda: peer("p0", ["z0", "h1"], have=[1, 2], leaf_only=True),
    "tree": lambda: dist.Tree.fan_out(6, 2),
    "read": lambda: read(1, 0, [2, 3]),
    "layout": lambda: layout(5, dist.Tree.fan_out(5, 2), 2),
}


@pytest.mark.parametrize("make", VALUES.values(), ids=VALUES.keys())
def test_a_value_reads_back_from_its_dict_and_its_bytes(make):
    value = make()
    d = value.to_dict()
    assert json.loads(json.dumps(d)) == d
    assert type(value).from_dict(d) == value
    assert type(value).from_bytes(value.to_bytes()) == value
    assert json.loads(value.to_bytes()) == d


def test_a_peer_spec_encodes_its_metadata_as_hex():
    p = dist.PeerSpec("p0", meta=bytes([0x0A, 0xFF, 0x00]), place=["z0"])
    assert p.to_dict() == {
        "id": "p0",
        "meta": "0aff00",
        "place": ["z0"],
        "have": [],
        "leaf_only": False,
    }
    sparse = dist.PeerSpec.from_dict({"id": "q", "meta": ""})
    assert sparse == dist.PeerSpec("q")
    with pytest.raises(xfer.Invalid):
        dist.PeerSpec.from_dict({"id": "q", "meta": "xyz"})


def test_bytes_that_are_not_a_value_are_refused():
    for bad in [b"", b"not json", b'{"parent": 3}', b'{"lens": [1], "content": 5}']:
        with pytest.raises(xfer.Invalid):
            dist.Chunks.from_bytes(bad)
    with pytest.raises(xfer.Invalid):
        dist.Tree.from_dict({"parent": [None, 5]})
    with pytest.raises(xfer.Invalid):
        dist.Layout.from_dict({"chunks": {"lens": [1], "content": ""}, "peers": [], "tree": {}})
