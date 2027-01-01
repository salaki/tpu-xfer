//! The pure part of the distributed primitives: the chunk grid, the trees, and the layout that
//! places a late joiner or a replacement root. Each test states which peer reads which chunks, or
//! how a value reads back, through the public API alone.

use tpu_xfer::dist::broadcast::{BroadcastOpts, Order};
use tpu_xfer::dist::relay::{FailKind, RelayEvent, RelayParams, Role, RootKind};
use tpu_xfer::dist::{Chunks, Layout, PeerSpec, Read, Tree};
use tpu_xfer::Error;

fn invalid<T: std::fmt::Debug>(r: Result<T, Error>) {
    assert!(matches!(r, Err(Error::Invalid(_))), "{r:?}");
}

fn peer(id: &str, place: &[&str]) -> PeerSpec {
    PeerSpec {
        id: id.to_string(),
        meta: id.as_bytes().to_vec(),
        place: place.iter().map(|s| s.to_string()).collect(),
        ..PeerSpec::default()
    }
}

fn holder(id: &str, place: &[&str], chunks: &Chunks) -> PeerSpec {
    PeerSpec {
        have: (0..chunks.count()).collect(),
        ..peer(id, place)
    }
}

/// Peers `p0`, `p1`, ... with distinct places.
fn peers(n: usize) -> Vec<PeerSpec> {
    (0..n)
        .map(|i| peer(&format!("p{i}"), &[&format!("h{i}")]))
        .collect()
}

fn read(reader: usize, source: usize, chunks: &[usize]) -> Read {
    Read {
        reader,
        source,
        chunks: chunks.to_vec(),
    }
}

fn grid(n: usize) -> Chunks {
    Chunks::even(n as u64 * 100, 100, "v1").unwrap()
}

fn layout(n: usize, tree: Tree, fan_out: usize) -> Layout {
    Layout::new(grid(4), peers(n), tree, fan_out).unwrap()
}

fn parents(l: &Layout) -> Vec<Option<usize>> {
    l.tree.parent.clone()
}

// Chunks

#[test]
fn an_even_grid_covers_the_payload_with_a_short_last_chunk() {
    let c = Chunks::even(1000, 300, "v1").unwrap();
    assert_eq!(c.lens, [300, 300, 300, 100]);
    assert_eq!((c.count(), c.total()), (4, 1000));
    // The windows tile the payload, in order.
    let windows: Vec<_> = (0..c.count()).map(|i| c.window(i)).collect();
    assert_eq!(windows, [0..300, 300..600, 600..900, 900..1000]);
}

#[test]
fn a_payload_smaller_than_a_chunk_is_one_chunk_and_one_byte_chunks_are_allowed() {
    assert_eq!(Chunks::even(5, 128, "v1").unwrap().lens, [5]);
    assert_eq!(Chunks::even(5, 1, "v1").unwrap().lens, [1; 5]);
    assert_eq!(Chunks::even(256, 128, "v1").unwrap().lens, [128, 128]);
}

#[test]
fn an_empty_payload_or_chunk_is_refused() {
    invalid(Chunks::even(0, 100, "v1"));
    invalid(Chunks::even(100, 0, "v1"));
    let grid = Chunks {
        lens: vec![10, 0, 10],
        content: "v1".into(),
    };
    invalid(grid.check());
    let empty = Chunks {
        lens: vec![],
        content: "v1".into(),
    };
    invalid(empty.check());
}

#[test]
fn the_missing_chunks_are_the_grid_less_the_have_set() {
    let c = grid(5);
    assert_eq!(c.missing(&[]), [0, 1, 2, 3, 4]);
    assert_eq!(c.missing(&[1, 3]), [0, 2, 4]);
    assert_eq!(c.missing(&[0, 1, 2, 3, 4]), Vec::<usize>::new());
}

#[test]
fn a_have_set_is_strictly_increasing_and_inside_the_grid() {
    let c = grid(4);
    c.check_have(&[]).unwrap();
    c.check_have(&[0, 3]).unwrap();
    invalid(c.check_have(&[3, 0]));
    invalid(c.check_have(&[1, 1]));
    invalid(c.check_have(&[4]));
}

// Trees

#[test]
fn chain_star_and_fan_out_give_each_peer_its_parent() {
    assert_eq!(Tree::chain(4).parent, [None, Some(0), Some(1), Some(2)]);
    assert_eq!(Tree::star(4).parent, [None, Some(0), Some(0), Some(0)]);
    // Heap order: the children of j are k*j+1 ..= k*(j+1).
    assert_eq!(
        Tree::fan_out(8, 2).unwrap().parent,
        [
            None,
            Some(0),
            Some(0),
            Some(1),
            Some(1),
            Some(2),
            Some(2),
            Some(3)
        ]
    );
    assert_eq!(
        Tree::fan_out(7, 3).unwrap().parent,
        [None, Some(0), Some(0), Some(0), Some(1), Some(1), Some(1)]
    );
    assert!(Tree::chain(0).parent.is_empty());
    assert_eq!(Tree::fan_out(1, 2).unwrap().parent, [None]);
    invalid(Tree::fan_out(4, 0));
}

#[test]
fn a_tree_knows_each_peers_children_and_depth() {
    let t = Tree::fan_out(7, 2).unwrap();
    assert_eq!(t.children(0), [1, 2]);
    assert_eq!(t.children(2), [5, 6]);
    assert!(t.children(6).is_empty());
    assert_eq!((t.depth(0), t.depth(2), t.depth(6)), (0, 1, 2));
    assert_eq!(t.height(), 2);
    assert_eq!(Tree::chain(5).height(), 4);
    assert_eq!(Tree::star(5).height(), 1);
    assert_eq!(Tree::chain(0).height(), 0);
}

#[test]
fn a_tree_that_is_not_a_forest_is_refused() {
    Tree::fan_out(9, 2).unwrap().check().unwrap();
    // Two roots are a forest.
    Tree {
        parent: vec![None, None, Some(0)],
    }
    .check()
    .unwrap();
    invalid(
        Tree {
            parent: vec![Some(0)],
        }
        .check(),
    );
    invalid(
        Tree {
            parent: vec![None, Some(7)],
        }
        .check(),
    );
    invalid(
        Tree {
            parent: vec![None, Some(2), Some(1)],
        }
        .check(),
    );
}

#[test]
fn host_first_with_distinct_places_is_heap_order() {
    for (n, k) in [(1, 2), (2, 2), (7, 2), (10, 3), (16, 4)] {
        assert_eq!(
            Tree::host_first(&peers(n), k).unwrap(),
            Tree::fan_out(n, k).unwrap(),
            "{n} peers, k {k}"
        );
    }
}

#[test]
fn host_first_keeps_an_edge_inside_the_longest_shared_place() {
    // Peer 0 is the root; peers 2 and 4 share its rack, peer 1 shares only its zone, peer 3 nothing.
    let p = vec![
        peer("p0", &["z0", "r0", "h0"]),
        peer("p1", &["z0", "r1", "h1"]),
        peer("p2", &["z0", "r0", "h2"]),
        peer("p3", &["z1", "r2", "h3"]),
        peer("p4", &["z0", "r0", "h4"]),
    ];
    let t = Tree::host_first(&p, 2).unwrap();
    // The root takes its rack mates, in input order; the first of them takes the zone mate and
    // the stranger, whom the root had no slot for.
    assert_eq!(t.parent, [None, Some(2), Some(0), Some(2), Some(0)]);
    // With one slot the root still prefers its rack mate to the input order.
    let t = Tree::host_first(&p, 1).unwrap();
    assert_eq!(t.parent, [None, Some(4), Some(0), Some(1), Some(2)]);
}

#[test]
fn host_first_with_unknown_places_is_input_order() {
    let p: Vec<_> = (0..5).map(|i| peer(&format!("p{i}"), &[])).collect();
    assert_eq!(
        Tree::host_first(&p, 2).unwrap(),
        Tree::fan_out(5, 2).unwrap()
    );
}

#[test]
fn host_first_places_standbys_last_and_gives_them_no_children() {
    let mut p = peers(5);
    p[1].leaf_only = true;
    p[2].leaf_only = true;
    let t = Tree::host_first(&p, 2).unwrap();
    // The two peers that can serve are placed before the standbys, which hang under them.
    assert_eq!(t.parent, [None, Some(3), Some(3), Some(0), Some(0)]);
    for standby in [1, 2] {
        assert!(t.children(standby).is_empty());
    }
}

#[test]
fn host_first_refuses_what_it_cannot_place() {
    invalid(Tree::host_first(&peers(3), 0));
    let mut leaf_root = peers(3);
    leaf_root[0].leaf_only = true;
    invalid(Tree::host_first(&leaf_root, 2));
    // One serving peer with one slot holds one standby, not two.
    let mut standbys = peers(3);
    standbys[1].leaf_only = true;
    standbys[2].leaf_only = true;
    invalid(Tree::host_first(&standbys, 1));
}

/// `engines` engines of `hosts` hosts each, placed `["z0", "e<engine>", "h<host>"]`, engine by
/// engine.
fn engines(engines: usize, hosts: usize) -> Vec<PeerSpec> {
    (0..engines * hosts)
        .map(|i| {
            let (e, h) = (format!("e{}", i / hosts), format!("h{}", i % hosts));
            peer(&format!("p{i}"), &["z0", &e, &h])
        })
        .collect()
}

/// The edges of `t` whose reader and source differ in `peers`' place at `level` or before.
fn edges_across(t: &Tree, peers: &[PeerSpec], level: usize) -> usize {
    (t.parent.iter().enumerate())
        .filter_map(|(c, p)| p.map(|p| (c, p)))
        .filter(|&(c, p)| peers[c].place[..=level] != peers[p].place[..=level])
        .count()
}

/// The edges between engines on the way from the root to peer `i`.
fn engine_hops(t: &Tree, peers: &[PeerSpec], i: usize) -> usize {
    let (mut hops, mut at) = (0, i);
    while let Some(up) = t.parent[at] {
        hops += usize::from(peers[up].place[1] != peers[at].place[1]);
        at = up;
    }
    hops
}

#[test]
fn grouped_enters_each_engine_once() {
    for (e, h, k) in [
        (8, 2, 2),
        (16, 2, 2),
        (8, 4, 2),
        (16, 4, 4),
        (64, 2, 2),
        (3, 2, 1),
    ] {
        let p = engines(e, h);
        let t = Tree::grouped(&p, k).unwrap();
        t.check().unwrap();
        let what = format!("{e} engines of {h} hosts, k {k}");
        assert_eq!(edges_across(&t, &p, 1), e - 1, "{what}");
        assert_eq!(edges_across(&t, &p, 2), e * h - 1, "{what}");
        assert!((0..p.len()).all(|i| t.children(i).len() <= k), "{what}");
    }
    // host_first fills breadth first, so a host of one engine takes the next engine's second
    // host before that engine's first host is served: one edge across engines per host.
    let p = engines(8, 2);
    assert_eq!(edges_across(&Tree::host_first(&p, 2).unwrap(), &p, 1), 14);
}

#[test]
fn grouped_crosses_no_more_engines_on_a_path_than_host_first() {
    for (e, h, k) in [(8, 2, 2), (16, 2, 2), (64, 2, 4), (16, 4, 2)] {
        let p = engines(e, h);
        let g = Tree::grouped(&p, k).unwrap();
        let f = Tree::host_first(&p, k).unwrap();
        let most = |t: &Tree| (0..p.len()).map(|i| engine_hops(t, &p, i)).max().unwrap();
        assert!(most(&g) <= most(&f), "{e} engines of {h} hosts, k {k}");
    }
    // Two hosts at fan-out 2 serve three engines: the head's slot its engine mate leaves free,
    // and both of the mate's.
    let p = engines(8, 2);
    let g = Tree::grouped(&p, 2).unwrap();
    assert_eq!((0..16).map(|i| engine_hops(&g, &p, i)).max(), Some(2));
}

#[test]
fn grouped_enters_engines_given_in_any_order_once() {
    // Engine 0's first host, then every engine's second host, then the other first hosts.
    let all = engines(16, 2);
    let order = std::iter::once(0)
        .chain((1..32).step_by(2))
        .chain((2..32).step_by(2));
    let p: Vec<_> = order.map(|i| all[i].clone()).collect();
    let t = Tree::grouped(&p, 2).unwrap();
    assert_eq!(edges_across(&t, &p, 1), 15);
}

#[test]
fn grouped_with_distinct_or_unknown_places_is_heap_order() {
    for (n, k) in [(1, 2), (2, 2), (7, 2), (10, 3), (16, 4)] {
        assert_eq!(
            Tree::grouped(&peers(n), k).unwrap(),
            Tree::fan_out(n, k).unwrap(),
            "{n} peers, k {k}"
        );
    }
    let p: Vec<_> = (0..5).map(|i| peer(&format!("p{i}"), &[])).collect();
    assert_eq!(Tree::grouped(&p, 2).unwrap(), Tree::fan_out(5, 2).unwrap());
}

#[test]
fn grouped_places_standbys_last_and_refuses_what_it_cannot_place() {
    let mut p = engines(4, 2);
    p[1].leaf_only = true;
    p[5].leaf_only = true;
    let t = Tree::grouped(&p, 2).unwrap();
    for standby in [1, 5] {
        assert!(t.children(standby).is_empty() && t.parent[standby].is_some());
    }
    // The serving hosts still enter each engine once.
    let across = (0..8)
        .filter(|&c| !p[c].leaf_only)
        .filter(|&c| t.parent[c].is_some_and(|q| p[q].place[1] != p[c].place[1]))
        .count();
    assert_eq!(across, 3);
    invalid(Tree::grouped(&peers(3), 0));
    let mut leaf_root = peers(3);
    leaf_root[0].leaf_only = true;
    invalid(Tree::grouped(&leaf_root, 2));
    let mut standbys = peers(3);
    standbys[1].leaf_only = true;
    standbys[2].leaf_only = true;
    invalid(Tree::grouped(&standbys, 1));
}

// Layout: reads

#[test]
fn each_peer_reads_from_its_parent_the_chunks_it_lacks() {
    let mut p = peers(4);
    p[1].have = vec![0, 1];
    p[2].have = vec![0, 1, 2, 3];
    let l = Layout::new(grid(4), p, Tree::chain(4), 1).unwrap();
    // The root reads from outside the layout; peer 2 holds everything and reads nothing.
    assert_eq!(l.reads(), [read(1, 0, &[2, 3]), read(3, 2, &[0, 1, 2, 3])]);
}

#[test]
fn a_layout_refuses_what_is_not_a_plan() {
    let ok = || (grid(4), peers(3), Tree::chain(3));
    let (c, p, t) = ok();
    invalid(Layout::new(c, p, t, 0));
    let (c, p, _) = ok();
    invalid(Layout::new(c, p, Tree::chain(2), 2));
    let (c, mut p, t) = ok();
    p[2].id = "p0".into();
    invalid(Layout::new(c, p, t, 2));
    let (c, mut p, t) = ok();
    p[1].have = vec![2, 1];
    invalid(Layout::new(c, p, t, 2));
    let (c, p, _) = ok();
    invalid(Layout::new(
        c,
        p,
        Tree {
            parent: vec![None, Some(2), Some(1)],
        },
        2,
    ));
}

// Layout: the one call

#[test]
fn a_late_joiner_reads_under_a_peer_with_a_free_edge_slot() {
    // The root serves two readers already; peers 1 and 2 have both slots free.
    let mut l = layout(3, Tree::fan_out(3, 2).unwrap(), 2);
    let added = l.add_peer(peer("late", &["h9"]), &[]).unwrap();
    assert_eq!(added, [read(3, 1, &[0, 1, 2, 3])]);
    assert_eq!(parents(&l)[3], Some(1));
    assert_eq!(l.peers[3].id, "late");
    // Peer 1 is the least loaded no longer: the next joiner goes to peer 2.
    let added = l.add_peer(peer("later", &["h10"]), &[]).unwrap();
    assert_eq!(added, [read(4, 2, &[0, 1, 2, 3])]);
}

#[test]
fn a_chain_grows_at_its_tail() {
    let mut l = layout(3, Tree::chain(3), 1);
    l.add_peer(peer("a", &[]), &[]).unwrap();
    l.add_peer(peer("b", &[]), &[]).unwrap();
    assert_eq!(parents(&l), [None, Some(0), Some(1), Some(2), Some(3)]);
}

#[test]
fn a_late_joiner_prefers_a_peer_in_its_own_place() {
    let mut p = peers(3);
    p[1].place = vec!["z0".into(), "r0".into(), "h1".into()];
    p[2].place = vec!["z0".into(), "r1".into(), "h2".into()];
    let mut l = Layout::new(grid(4), p, Tree::star(3), 3).unwrap();
    // Peers 1 and 2 are equally free; the joiner shares a rack with peer 2 and a zone with peer
    // 1, so peer 2 wins though peer 1 has the lower index.
    let added = l.add_peer(peer("late", &["z0", "r1", "h7"]), &[]).unwrap();
    assert_eq!(added, [read(3, 2, &[0, 1, 2, 3])]);
}

#[test]
fn a_late_joiner_is_never_placed_under_a_full_peer_or_a_standby() {
    let mut p = peers(3);
    p[2].leaf_only = true;
    // Peers 0 and 1 each have one slot, taken; peer 2 is a standby with every slot free.
    let mut l = Layout::new(grid(4), p, Tree::chain(3), 1).unwrap();
    let added = l.add_peer(peer("late", &[]), &[]).unwrap();
    assert!(added.is_empty());
    assert_eq!(parents(&l)[3], None);
    // With a second slot on the root, it reads there rather than under the standby.
    let mut p = peers(3);
    p[2].leaf_only = true;
    let mut l = Layout::new(grid(4), p, Tree::chain(3), 2).unwrap();
    assert_eq!(
        l.add_peer(peer("late", &[]), &[]).unwrap(),
        [read(3, 0, &[0, 1, 2, 3])]
    );
}

#[test]
fn a_late_joiner_reads_only_the_chunks_it_lacks() {
    let mut l = layout(2, Tree::chain(2), 2);
    let mut joiner = peer("late", &[]);
    joiner.have = vec![0, 1];
    // Peer 1 has no reader yet, peer 0 has one.
    assert_eq!(l.add_peer(joiner, &[]).unwrap(), [read(2, 1, &[2, 3])]);
}

#[test]
fn a_joiner_that_holds_every_chunk_reads_nothing_and_serves_the_next() {
    let mut l = layout(2, Tree::chain(2), 1);
    let full = holder("copy", &["h8"], &l.chunks);
    assert!(l.add_peer(full, &[]).unwrap().is_empty());
    assert_eq!(parents(&l)[2], None);
    // Peer 1 and the copy are both free; the copy holds every chunk, so it serves the next joiner.
    assert_eq!(
        l.add_peer(peer("late", &[]), &[]).unwrap(),
        [read(3, 2, &[0, 1, 2, 3])]
    );
}

/// A tree of 5 peers under `p0`: `p0` serves `p1` and `p2`, `p1` serves `p3` and `p4`.
fn five() -> Layout {
    layout(5, Tree::fan_out(5, 2).unwrap(), 2)
}

#[test]
fn removing_a_peer_returns_the_peers_that_read_from_it() {
    let mut l = five();
    // p1 goes: p3 and p4 lose their source, and the indices after p1 move down.
    let starved = l.remove("p1").unwrap();
    assert_eq!(starved, [2, 3]);
    let ids: Vec<_> = l.peers.iter().map(|p| p.id.as_str()).collect();
    assert_eq!(ids, ["p0", "p2", "p3", "p4"]);
    assert_eq!(parents(&l), [None, Some(0), None, None]);
    invalid(l.remove("p1"));
}

#[test]
fn a_replacement_root_serves_the_peers_its_predecessor_starved() {
    let mut l = five();
    let starved = l.remove("p0").unwrap();
    assert_eq!(starved, [0, 1]);
    let root = holder("root2", &["h9"], &l.chunks);
    let added = l.add_peer(root, &starved).unwrap();
    // The new root is peer 4 now; it holds everything, reads nothing, and takes both starved
    // peers, which read every chunk they lack (p1 keeps its readers p3 and p4).
    assert_eq!(
        added,
        [read(0, 4, &[0, 1, 2, 3]), read(1, 4, &[0, 1, 2, 3])]
    );
    assert_eq!(parents(&l), [Some(4), Some(4), Some(0), Some(0), None]);
    assert_eq!(l.tree.height(), 2);
    l.check().unwrap();
}

#[test]
fn a_starved_peer_keeps_the_chunks_it_landed_when_it_reattaches() {
    let mut l = layout(2, Tree::chain(2), 2);
    l.peers[1].have = vec![0, 1, 2];
    let starved = l.remove("p0").unwrap();
    let root = holder("root2", &[], &l.chunks);
    assert_eq!(l.add_peer(root, &starved).unwrap(), [read(0, 1, &[3])]);
}

#[test]
fn starved_peers_beyond_the_new_roots_slots_read_under_the_others() {
    // p0 serves p1, p2 and p3; the replacement root has two slots for three starved peers.
    let mut l = layout(4, Tree::star(4), 3);
    l.fan_out = 2;
    let starved = l.remove("p0").unwrap();
    assert_eq!(starved, [0, 1, 2]);
    let root = holder("root2", &[], &l.chunks);
    let added = l.add_peer(root, &starved).unwrap();
    assert_eq!(added.len(), 3);
    // The third read goes under the first re-attached peer, not back to the full root.
    assert_eq!(parents(&l), [Some(3), Some(3), Some(0), None]);
    l.check().unwrap();
}

#[test]
fn a_replacement_that_holds_every_chunk_is_preferred_to_a_peer_that_is_still_reading() {
    // p0 is a held root with p1 reading; p2 reads from p1. p1 dies and p2 starves.
    let mut l = layout(3, Tree::chain(3), 2);
    let starved = l.remove("p1").unwrap();
    assert_eq!(starved, [1]);
    // The root p0 has a free slot and would win on index, but the copy holds what p2 lacks and
    // the root, a reader here, holds nothing: the copy serves now.
    let copy = holder("copy", &[], &l.chunks);
    assert_eq!(
        l.add_peer(copy, &starved).unwrap(),
        [read(1, 2, &[0, 1, 2, 3])]
    );
}

#[test]
fn a_starved_peer_is_never_placed_under_its_own_readers() {
    // p0 serves p1, which serves p2. The root dies; only p2 and a standby could take p1.
    let mut l = layout(3, Tree::chain(3), 1);
    let starved = l.remove("p0").unwrap();
    assert_eq!(starved, [0]);
    let mut standby = peer("standby", &[]);
    standby.leaf_only = true;
    let added = l.add_peer(standby, &starved).unwrap();
    // p1 stays without a source, and no cycle forms.
    assert!(added.is_empty());
    assert_eq!(parents(&l)[0], None);
    l.check().unwrap();
}

#[test]
fn add_peer_refuses_a_duplicate_id_a_bad_have_set_and_an_unknown_starved_peer() {
    let mut l = five();
    invalid(l.add_peer(peer("p2", &[]), &[]));
    let mut bad = peer("late", &[]);
    bad.have = vec![9];
    invalid(l.add_peer(bad, &[]));
    invalid(l.add_peer(peer("late", &[]), &[42]));
    // A refused call changes nothing.
    assert_eq!(l, five());
}

#[test]
fn the_same_calls_give_the_same_layout() {
    let build = || {
        let mut l = five();
        let starved = l.remove("p1").unwrap();
        l.add_peer(peer("a", &["h5"]), &starved).unwrap();
        l.add_peer(holder("b", &["h6"], &l.chunks.clone()), &[])
            .unwrap();
        l
    };
    let (x, y) = (build(), build());
    assert_eq!(x, y);
    assert_eq!(
        serde_json::to_vec(&x).unwrap(),
        serde_json::to_vec(&y).unwrap()
    );
}

// Serde

#[test]
fn values_read_back_from_their_json() {
    let l = {
        let mut l = five();
        l.add_peer(peer("late", &["z0", "h9"]), &[]).unwrap();
        l
    };
    let back: Layout = serde_json::from_slice(&serde_json::to_vec(&l).unwrap()).unwrap();
    assert_eq!(back, l);
    let r = read(2, 1, &[0, 3]);
    let back: Read = serde_json::from_value(serde_json::to_value(&r).unwrap()).unwrap();
    assert_eq!(back, r);
}

#[test]
fn a_peer_spec_is_json_with_its_metadata_as_hex_and_defaults_for_the_rest() {
    let p = PeerSpec {
        meta: vec![0x0a, 0xff, 0x00],
        ..peer("p0", &["z0"])
    };
    let v = serde_json::to_value(&p).unwrap();
    assert_eq!(v["meta"], "0aff00");
    assert_eq!(v["id"], "p0");
    let back: PeerSpec = serde_json::from_value(v).unwrap();
    assert_eq!(back, p);
    let sparse: PeerSpec = serde_json::from_str(r#"{"id": "q", "meta": ""}"#).unwrap();
    assert_eq!(
        sparse,
        PeerSpec {
            id: "q".into(),
            ..PeerSpec::default()
        }
    );
    assert!(serde_json::from_str::<PeerSpec>(r#"{"id": "q", "meta": "xyz"}"#).is_err());
}

#[test]
fn relay_values_travel_as_tagged_json_with_durations_in_seconds() {
    let params = RelayParams {
        id: "b1".into(),
        peer: "p3".into(),
        role: Role::Root {
            root: RootKind::Pending,
        },
        chunks: grid(2),
        have: vec![1],
        deadline: std::time::Duration::from_millis(90_500),
        stall: Some(std::time::Duration::from_secs(5)),
    };
    let v = serde_json::to_value(&params).unwrap();
    assert_eq!(
        v["role"],
        serde_json::json!({"kind": "root", "root": "pending"})
    );
    assert_eq!(v["deadline"], 90.5);
    assert_eq!(v["stall"], 5.0);
    let back: RelayParams = serde_json::from_value(v).unwrap();
    assert_eq!(back, params);

    let ev = RelayEvent::SourceFailed {
        from: "p1".into(),
        fail: FailKind::Corrupt,
        chunk: Some(7),
        why: "chunk 7 landed with another sum".into(),
    };
    let v = serde_json::to_value(&ev).unwrap();
    assert_eq!(v["kind"], "source_failed");
    assert_eq!(v["fail"], "corrupt");
    let back: RelayEvent = serde_json::from_value(v).unwrap();
    assert_eq!(back, ev);

    let order = Order::AddSource {
        peer: "p2".into(),
        from: "p1".into(),
        meta: vec![1, 2, 255],
        grant: b"{}".to_vec(),
    };
    let v = serde_json::to_value(&order).unwrap();
    assert_eq!(v["kind"], "add_source");
    assert_eq!(v["meta"], "0102ff");
    let back: Order = serde_json::from_value(v).unwrap();
    assert_eq!(back, order);
}

#[test]
fn broadcast_options_have_defaults_and_read_back() {
    let o = BroadcastOpts::default();
    assert_eq!((o.fan_out, o.repairs_per_holder, o.max_sources), (2, 2, 4));
    assert_eq!(o.stall, None);
    assert_eq!(o.deadline, std::time::Duration::from_secs(3600));
    let back: BroadcastOpts = serde_json::from_value(serde_json::to_value(&o).unwrap()).unwrap();
    assert_eq!(back, o);
}
