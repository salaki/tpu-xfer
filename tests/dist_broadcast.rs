//! The broadcast plan, with no network: orders are checked directly on the plan, and whole
//! broadcasts run against a simulated cluster (peers that land chunks in some order, die at chosen
//! points, and report events) that checks every order it is given.

use std::collections::{BTreeMap, BTreeSet};
use std::panic::{catch_unwind, AssertUnwindSafe};

use tpu_xfer::dist::broadcast::{
    Broadcast, BroadcastOpts, BroadcastStatus, Failure, Order, PeerStatus,
};
use tpu_xfer::dist::relay::{
    FailKind, RelayEvent, RelayInfo, RelayParams, RelayReport, RelayState, Role, RootKind,
};
use tpu_xfer::dist::{Chunks, PeerSpec, Tree};
use tpu_xfer::{Error, SourceReport};

// Values

fn spec(i: usize) -> PeerSpec {
    PeerSpec {
        id: format!("p{i}"),
        meta: format!("meta-p{i}").into_bytes(),
        place: vec![format!("h{i}")],
        ..PeerSpec::default()
    }
}

fn specs(n: usize) -> Vec<PeerSpec> {
    (0..n).map(spec).collect()
}

/// `spec(i)` at the given place.
fn at(i: usize, place: &[&str]) -> PeerSpec {
    PeerSpec {
        place: place.iter().map(|s| s.to_string()).collect(),
        ..spec(i)
    }
}

fn grid(n: usize) -> Chunks {
    Chunks::even(n as u64 * 100, 100, "v1").unwrap()
}

fn opts() -> BroadcastOpts {
    BroadcastOpts::default()
}

fn parents(parent: &[Option<usize>]) -> Tree {
    Tree {
        parent: parent.to_vec(),
    }
}

fn plan_of(peers: Vec<PeerSpec>, tree: Tree, root: RootKind, o: BroadcastOpts) -> Broadcast {
    Broadcast::new("b1", grid(4), peers, tree, root, o).unwrap()
}

fn plan(tree: Tree) -> Broadcast {
    plan_of(specs(tree.parent.len()), tree, RootKind::Held, opts())
}

fn invalid<T>(r: Result<T, Error>) {
    match r {
        Err(Error::Invalid(_)) => {}
        Err(e) => panic!("{e:?}, not Invalid"),
        Ok(_) => panic!("accepted"),
    }
}

// Events

fn landed(chunks: usize) -> RelayEvent {
    RelayEvent::Landed {
        chunks,
        bytes: chunks as u64 * 100,
    }
}

fn failed(from: &str, fail: FailKind) -> RelayEvent {
    RelayEvent::SourceFailed {
        from: from.to_string(),
        fail,
        chunk: None,
        why: "test".to_string(),
    }
}

fn starved(missing: usize) -> RelayEvent {
    RelayEvent::Starved { missing }
}

fn closed() -> RelayEvent {
    RelayEvent::Closed {
        why: "test".to_string(),
        phases: Default::default(),
    }
}

fn relay_report(sources: &[&str]) -> RelayReport {
    RelayReport {
        bytes: 400,
        seconds: 1.0,
        first_chunk_s: 0.1,
        sources: sources
            .iter()
            .map(|s| SourceReport {
                peer: s.to_string(),
                descs: 4,
                bytes: 400,
                failed: None,
            })
            .collect(),
        corrupt: vec![],
        chunk_crcs: vec![],
        held_at_start: 0,
        repairs: 0,
        egress: vec![],
        phases: Default::default(),
    }
}

fn complete() -> RelayEvent {
    RelayEvent::Complete {
        report: relay_report(&[]),
    }
}

// What orders say

fn pairs(orders: &[Order], pick: impl Fn(&Order) -> Option<(&str, &str)>) -> Vec<(String, String)> {
    orders
        .iter()
        .filter_map(|o| pick(o).map(|(a, b)| (a.to_string(), b.to_string())))
        .collect()
}

/// `(holder, child)` of each `OpenEdge`.
fn opens(orders: &[Order]) -> Vec<(String, String)> {
    pairs(orders, |o| match o {
        Order::OpenEdge { holder, child } => Some((holder.as_str(), child.as_str())),
        _ => None,
    })
}

/// `(holder, child)` of each `CloseEdge`.
fn closes(orders: &[Order]) -> Vec<(String, String)> {
    pairs(orders, |o| match o {
        Order::CloseEdge { holder, child } => Some((holder.as_str(), child.as_str())),
        _ => None,
    })
}

/// `(peer, from)` of each `AddSource`.
fn adds(orders: &[Order]) -> Vec<(String, String)> {
    pairs(orders, |o| match o {
        Order::AddSource { peer, from, .. } => Some((peer.as_str(), from.as_str())),
        _ => None,
    })
}

/// `(peer, from)` of each `DropSource`.
fn drops(orders: &[Order]) -> Vec<(String, String)> {
    pairs(orders, |o| match o {
        Order::DropSource { peer, from, .. } => Some((peer.as_str(), from.as_str())),
        _ => None,
    })
}

fn spawned(orders: &[Order]) -> Vec<String> {
    orders
        .iter()
        .filter_map(|o| match o {
            Order::Spawn { peer, .. } => Some(peer.clone()),
            _ => None,
        })
        .collect()
}

/// Whether an order is carried out by `peer`'s process.
fn addressed_to(orders: &[Order], peer: &str) -> bool {
    orders.iter().any(|o| match o {
        Order::Spawn { peer: p, .. }
        | Order::AddSource { peer: p, .. }
        | Order::DropSource { peer: p, .. }
        | Order::Close { peer: p } => p == peer,
        Order::OpenEdge { holder, .. } | Order::CloseEdge { holder, .. } => holder == peer,
    })
}

fn pair(a: &str, b: &str) -> (String, String) {
    (a.to_string(), b.to_string())
}

/// Answers each `OpenEdge` of `orders` with a grant, as the holders' processes would, and returns
/// the orders the answers produce.
fn serve(plan: &mut Broadcast, orders: &[Order]) -> Vec<Order> {
    let mut out = vec![];
    for (holder, child) in opens(orders) {
        let grant = format!("grant {holder}>{child}").into_bytes();
        out.extend(plan.on_grant(&holder, &child, grant));
    }
    out
}

fn status(plan: &Broadcast, id: &str) -> PeerStatus {
    plan.report()
        .peers
        .iter()
        .find(|p| p.id == id)
        .unwrap_or_else(|| panic!("no peer {id}"))
        .status
}

/// A plan after `start` with every initial edge granted.
fn running(peers: Vec<PeerSpec>, tree: Tree, root: RootKind, o: BroadcastOpts) -> Broadcast {
    let mut plan = plan_of(peers, tree, root, o);
    let start = plan.start();
    serve(&mut plan, &start);
    plan
}

// Plan: the first orders

#[test]
fn start_spawns_every_peer_root_first_and_opens_each_tree_edge() {
    let mut plan = plan(Tree::fan_out(4, 2).unwrap());
    let orders = plan.start();
    assert_eq!(spawned(&orders), ["p0", "p1", "p2", "p3"]);
    assert!(orders[..4].iter().all(|o| matches!(o, Order::Spawn { .. })));
    assert_eq!(
        opens(&orders),
        [pair("p0", "p1"), pair("p0", "p2"), pair("p1", "p3")]
    );
    assert_eq!(orders.len(), 7);
    // Spawn carries what the relay needs and the plan's options.
    let Order::Spawn { params, .. } = &orders[1] else {
        panic!()
    };
    assert_eq!(
        *params,
        RelayParams {
            id: "b1".to_string(),
            peer: "p1".to_string(),
            role: Role::Node,
            chunks: grid(4),
            have: vec![],
            deadline: opts().deadline,
            stall: None,
        }
    );
}

#[test]
fn the_roots_have_follows_its_kind_and_a_stall_bound_reaches_every_relay() {
    let o = BroadcastOpts {
        stall: Some(std::time::Duration::from_secs(20)),
        ..opts()
    };
    let held = plan_of(specs(2), Tree::chain(2), RootKind::Held, o.clone()).start();
    let Order::Spawn { params, .. } = &held[0] else {
        panic!()
    };
    assert_eq!(
        params.role,
        Role::Root {
            root: RootKind::Held
        }
    );
    assert_eq!(params.have, [0, 1, 2, 3]);
    let pending = plan_of(specs(2), Tree::chain(2), RootKind::Pending, o).start();
    let Order::Spawn { params, .. } = &pending[0] else {
        panic!()
    };
    assert_eq!(
        params.role,
        Role::Root {
            root: RootKind::Pending
        }
    );
    assert_eq!(params.have, Vec::<usize>::new());
    for order in pending.iter().take(2) {
        let Order::Spawn { params, .. } = order else {
            panic!()
        };
        assert_eq!(params.stall, Some(std::time::Duration::from_secs(20)));
    }
}

#[test]
fn a_peer_that_holds_every_chunk_is_spawned_with_them_and_opens_no_edge() {
    let mut peers = specs(3);
    peers[1].have = vec![0, 1, 2, 3];
    peers[2].have = vec![1];
    let mut plan = plan_of(peers, Tree::chain(3), RootKind::Held, opts());
    let orders = plan.start();
    assert_eq!(opens(&orders), [pair("p1", "p2")]);
    let Order::Spawn { params, .. } = &orders[2] else {
        panic!()
    };
    assert_eq!(params.have, [1]);
}

#[test]
fn a_grant_becomes_an_add_source_with_the_holders_meta() {
    let mut plan = plan(Tree::chain(2));
    plan.start();
    let orders = plan.on_grant("p0", "p1", vec![1, 2, 3]);
    assert_eq!(
        orders,
        [Order::AddSource {
            peer: "p1".to_string(),
            from: "p0".to_string(),
            meta: b"meta-p0".to_vec(),
            grant: vec![1, 2, 3],
        }]
    );
    assert_eq!(status(&plan, "p1"), PeerStatus::Reading);
}

#[test]
fn a_grant_nobody_asked_for_or_that_arrives_after_its_child_completed_is_dropped() {
    let mut plan = plan(Tree::chain(2));
    plan.start();
    assert!(plan.on_grant("p1", "p0", vec![1]).is_empty());
    // The child completes before the holder answers: the plan closes the edge it asked for.
    let orders = plan.on_event("p1", complete());
    assert_eq!(closes(&orders), [pair("p0", "p1")]);
    assert!(plan.on_grant("p0", "p1", vec![2]).is_empty());
}

#[test]
fn events_of_a_peer_the_plan_does_not_know_are_ignored() {
    let mut plan = plan(Tree::chain(2));
    plan.start();
    assert!(plan.on_event("nobody", landed(1)).is_empty());
    assert!(plan.on_grant("nobody", "p1", vec![]).is_empty());
    assert!(plan.mark_suspect("nobody").is_empty());
}

#[test]
fn completion_closes_the_edges_that_fed_the_peer() {
    let mut plan = running(specs(3), Tree::chain(3), RootKind::Held, opts());
    plan.on_event("p0", complete());
    assert_eq!(closes(&plan.on_event("p1", complete())), [pair("p0", "p1")]);
    assert_eq!(status(&plan, "p1"), PeerStatus::Complete);
    assert_eq!(plan.report().status, BroadcastStatus::Running);
    plan.on_event("p2", complete());
    assert_eq!(plan.report().status, BroadcastStatus::Complete);
}

// Plan: repair

#[test]
fn a_reader_whose_only_source_failed_opens_edges_at_the_holders_it_has_not_failed() {
    let tree = parents(&[None, Some(0), Some(0), Some(1)]);
    let mut plan = running(specs(4), tree, RootKind::Held, opts());
    plan.on_event("p2", landed(1));
    let orders = plan.on_event("p3", failed("p1", FailKind::Error));
    assert_eq!(closes(&orders), [pair("p1", "p3")]);
    assert_eq!(opens(&orders), [pair("p0", "p3"), pair("p2", "p3")]);
    assert_eq!(
        adds(&serve(&mut plan, &orders)),
        [pair("p3", "p0"), pair("p3", "p2")]
    );
    assert_eq!(status(&plan, "p3"), PeerStatus::Reading);
}

#[test]
fn a_peer_with_nothing_landed_is_not_a_holder_until_a_chunk_lands() {
    let tree = parents(&[None, Some(0), Some(0), Some(2)]);
    let o = BroadcastOpts {
        repairs_per_holder: 1,
        ..opts()
    };
    let mut plan = running(specs(4), tree, RootKind::Held, o);
    let first = plan.on_event("p1", failed("p0", FailKind::Corrupt));
    // p0 is suspect for p1 and p2, p3 have landed nothing: p1 waits.
    assert!(opens(&first).is_empty());
    assert_eq!(status(&plan, "p1"), PeerStatus::Stuck);
    // Once p2 has a chunk to give, p1 reads from it.
    let orders = plan.on_event("p2", landed(1));
    assert_eq!(opens(&orders), [pair("p2", "p1")]);
}

#[test]
fn a_failed_holder_with_k_children_re_attaches_all_k() {
    let tree = parents(&[None, Some(0), Some(1), Some(1), Some(1)]);
    let o = BroadcastOpts {
        fan_out: 3,
        repairs_per_holder: 3,
        ..opts()
    };
    let mut plan = running(specs(5), tree, RootKind::Held, o);
    let mut orders = vec![];
    for child in ["p2", "p3", "p4"] {
        orders.extend(plan.on_event(child, failed("p1", FailKind::Error)));
        orders.extend(plan.on_event(child, starved(4)));
    }
    let mut opened = opens(&orders);
    opened.sort();
    assert_eq!(
        opened,
        [pair("p0", "p2"), pair("p0", "p3"), pair("p0", "p4")]
    );
    for child in ["p2", "p3", "p4"] {
        assert_ne!(status(&plan, child), PeerStatus::Stuck);
    }
}

#[test]
fn a_holder_serves_at_most_repairs_per_holder_repairs_and_the_rest_wait_for_a_free_edge() {
    let tree = parents(&[None, Some(0), Some(1), Some(1)]);
    let o = BroadcastOpts {
        repairs_per_holder: 1,
        max_sources: 1,
        ..opts()
    };
    let mut plan = running(specs(4), tree, RootKind::Held, o);
    let first = plan.on_event("p2", failed("p1", FailKind::Error));
    assert_eq!(opens(&first), [pair("p0", "p2")]);
    serve(&mut plan, &first);
    let second = plan.on_event("p3", failed("p1", FailKind::Error));
    assert!(opens(&second).is_empty());
    assert_eq!(status(&plan, "p3"), PeerStatus::Stuck);
    // p2 completing frees p0's edge, which p3 takes.
    let orders = plan.on_event("p2", complete());
    assert_eq!(closes(&orders), [pair("p0", "p2")]);
    assert_eq!(opens(&orders), [pair("p0", "p3")]);
}

#[test]
fn a_starved_peer_opens_at_most_max_sources_edges_and_a_lost_source_is_replaced_by_one() {
    let tree = parents(&[None, Some(0), Some(0), Some(0), Some(0), Some(1)]);
    let o = BroadcastOpts {
        fan_out: 4,
        max_sources: 2,
        repairs_per_holder: 4,
        ..opts()
    };
    let mut plan = running(specs(6), tree, RootKind::Held, o);
    for p in ["p1", "p2", "p3", "p4"] {
        plan.on_event(p, landed(1));
    }
    let orders = plan.on_event("p5", failed("p1", FailKind::Error));
    assert_eq!(opens(&orders), [pair("p0", "p5"), pair("p2", "p5")]);
    serve(&mut plan, &orders);
    // One of the two sources fails: one replacement, not a refill to the cap.
    let orders = plan.on_event("p5", failed("p0", FailKind::Stall));
    assert_eq!(opens(&orders), [pair("p3", "p5")]);
}

#[test]
fn a_source_failure_the_plan_already_acted_on_opens_nothing_more() {
    let tree = parents(&[None, Some(0), Some(0), Some(1)]);
    let mut plan = running(specs(4), tree, RootKind::Held, opts());
    plan.on_event("p2", landed(1));
    let orders = plan.mark_suspect("p1");
    assert_eq!(drops(&orders), [pair("p3", "p1")]);
    serve(&mut plan, &orders);
    // The reader's own report of the same failure arrives after the plan's drop.
    assert!(opens(&plan.on_event("p3", failed("p1", FailKind::Error))).is_empty());
    assert!(opens(&plan.on_event("p3", starved(4))).is_empty());
}

#[test]
fn a_peer_is_never_placed_under_a_peer_that_reads_from_it() {
    let mut plan = running(specs(4), Tree::chain(4), RootKind::Held, opts());
    for p in ["p1", "p2", "p3"] {
        plan.on_event(p, landed(1));
    }
    plan.on_event("p1", failed("p0", FailKind::Error));
    let orders = plan.on_event("p1", starved(3));
    // p2 and p3 hold a chunk each but read from p1, directly or not.
    assert!(opens(&orders).is_empty());
    assert_eq!(status(&plan, "p1"), PeerStatus::Stuck);
    // A holder of everything joins, and p1 reads from it.
    let mut root = spec(4);
    root.have = vec![0, 1, 2, 3];
    let orders = plan.add_peer(root).unwrap();
    assert_eq!(spawned(&orders), ["p4"]);
    let Order::Spawn { params, .. } = &orders[0] else {
        panic!()
    };
    assert_eq!(
        params.role,
        Role::Root {
            root: RootKind::Held
        }
    );
    assert_eq!(opens(&orders), [pair("p4", "p1")]);
}

#[test]
fn a_peer_that_completed_after_reading_from_a_starved_peer_may_serve_it() {
    let mut plan = running(specs(3), Tree::chain(3), RootKind::Held, opts());
    plan.on_event("p1", landed(1));
    plan.on_event("p2", complete());
    let orders = plan.on_event("p1", failed("p0", FailKind::Error));
    assert_eq!(opens(&orders), [pair("p2", "p1")]);
}

#[test]
fn a_holder_that_served_a_corrupt_chunk_is_suspect_for_that_reader_only() {
    let tree = parents(&[None, Some(0), Some(0), Some(1)]);
    let mut plan = running(specs(4), tree, RootKind::Held, opts());
    plan.on_event("p2", landed(1));
    let orders = plan.on_event(
        "p1",
        RelayEvent::SourceFailed {
            from: "p0".to_string(),
            fail: FailKind::Corrupt,
            chunk: Some(2),
            why: "chunk 2".to_string(),
        },
    );
    // p0 is not offered to p1 again; p3 reads from p1, which p1 cannot read from.
    assert_eq!(opens(&orders), [pair("p2", "p1")]);
    serve(&mut plan, &orders);
    // Another reader is still offered p0.
    let orders = plan.on_event("p3", failed("p1", FailKind::Error));
    assert!(opens(&orders).contains(&pair("p0", "p3")), "{orders:?}");
}

fn same_host_peers() -> Vec<PeerSpec> {
    vec![
        at(0, &["z", "h0"]),
        at(1, &["z", "h1"]),
        at(2, &["z", "h2"]),
        at(3, &["z", "h2"]),
        at(4, &["z", "h4"]),
    ]
}

#[test]
fn an_error_or_stall_makes_the_failed_holders_host_suspect_for_that_reader_but_corruption_does_not()
{
    let tree = parents(&[None, Some(2), Some(0), Some(0), Some(0)]);
    for (fail, expected) in [
        (FailKind::Error, ["p0", "p4"].as_slice()),
        (FailKind::Stall, ["p0", "p4"].as_slice()),
        (FailKind::Corrupt, ["p0", "p3", "p4"].as_slice()),
        (FailKind::Revoked, ["p0", "p3", "p4"].as_slice()),
    ] {
        let o = BroadcastOpts {
            fan_out: 4,
            ..opts()
        };
        let mut plan = running(same_host_peers(), tree.clone(), RootKind::Held, o);
        for p in ["p2", "p3", "p4"] {
            plan.on_event(p, landed(1));
        }
        let orders = plan.on_event("p1", failed("p2", fail));
        let holders: Vec<String> = opens(&orders).into_iter().map(|(h, _)| h).collect();
        assert_eq!(holders, expected, "{fail:?}");
    }
}

#[test]
fn a_holder_two_readers_named_is_suspect_for_every_reader() {
    let tree = parents(&[None, Some(3), Some(3), Some(0), Some(3)]);
    let o = BroadcastOpts {
        fan_out: 3,
        repairs_per_holder: 3,
        ..opts()
    };
    let mut plan = running(specs(5), tree, RootKind::Held, o);
    plan.on_event("p1", failed("p3", FailKind::Error));
    let orders = plan.on_event("p2", failed("p3", FailKind::Revoked));
    // p4 still reads from p3, which is no longer trusted: p4 is told to drop it and is repaired.
    assert_eq!(drops(&orders), [pair("p4", "p3")]);
    let mut readers: Vec<String> = opens(&orders).into_iter().map(|(_, c)| c).collect();
    readers.sort();
    assert_eq!(readers, ["p2", "p4"]);
    // Nobody tells the suspect holder anything.
    assert!(!addressed_to(&orders, "p3"));
}

#[test]
fn mark_suspect_drops_the_peer_from_its_readers_and_repairs_them_without_telling_it() {
    let tree = parents(&[None, Some(0), Some(1), Some(0)]);
    let mut plan = running(specs(4), tree, RootKind::Held, opts());
    plan.on_event("p1", landed(1));
    let orders = plan.mark_suspect("p1");
    assert_eq!(drops(&orders), [pair("p2", "p1")]);
    assert_eq!(closes(&orders), [pair("p0", "p1")]);
    assert_eq!(opens(&orders), [pair("p0", "p2")]);
    assert!(!addressed_to(&orders, "p1"), "{orders:?}");
    assert_eq!(status(&plan, "p1"), PeerStatus::Closed);
    // Its late events and its late grants change nothing.
    assert!(plan.on_event("p1", landed(1)).is_empty());
    assert!(plan.on_grant("p1", "p2", vec![1]).is_empty());
}

#[test]
fn mark_suspect_of_a_holder_with_an_unanswered_edge_repairs_the_reader_at_once() {
    let tree = parents(&[None, Some(0), Some(1)]);
    let mut plan = plan(tree);
    plan.start();
    let orders = plan.mark_suspect("p1");
    assert_eq!(opens(&orders), [pair("p0", "p2")]);
    // p0 is asked to close the edge it may have opened for p1.
    assert_eq!(closes(&orders), [pair("p0", "p1")]);
    assert!(plan.on_grant("p1", "p2", vec![1]).is_empty());
}

#[test]
fn a_node_that_closes_by_itself_before_completing_is_a_suspect_holder_and_its_readers_are_repaired()
{
    let tree = parents(&[None, Some(0), Some(1)]);
    let mut plan = running(specs(3), tree, RootKind::Held, opts());
    plan.on_event("p1", landed(1));
    let orders = plan.on_event("p1", closed());
    assert_eq!(status(&plan, "p1"), PeerStatus::Closed);
    assert_eq!(opens(&orders), [pair("p0", "p2")]);
}

#[test]
fn a_node_that_closes_after_completing_stays_complete_but_is_no_longer_a_holder() {
    let tree = parents(&[None, Some(0), Some(1)]);
    let mut plan = running(specs(3), tree, RootKind::Held, opts());
    plan.on_event("p1", complete());
    plan.on_event("p1", closed());
    assert_eq!(status(&plan, "p1"), PeerStatus::Complete);
    let orders = plan.on_event("p2", failed("p0", FailKind::Error));
    assert!(!opens(&orders).iter().any(|(h, _)| h == "p1"), "{orders:?}");
}

// Plan: the root

#[test]
fn a_pending_root_that_closes_before_commit_fails_the_broadcast_until_another_copy_joins() {
    let tree = Tree::chain(3);
    let mut plan = running(specs(3), tree, RootKind::Pending, opts());
    plan.on_event("p0", landed(2));
    plan.on_event("p1", landed(2));
    assert_eq!(plan.report().status, BroadcastStatus::Running);
    let orders = plan.on_event("p0", closed());
    assert_eq!(drops(&orders), [pair("p1", "p0")]);
    assert_eq!(
        plan.report().status,
        BroadcastStatus::Failed {
            failure: Failure::RootFailed
        }
    );
    assert_eq!(status(&plan, "p0"), PeerStatus::Closed);
    // p1 has nothing to read from: its landed chunks stay with it.
    plan.on_event("p1", starved(2));
    assert_eq!(status(&plan, "p1"), PeerStatus::Stuck);
    let orders = plan.add_peer(PeerSpec {
        have: vec![0, 1, 2, 3],
        ..spec(3)
    });
    let orders = orders.unwrap();
    assert_eq!(opens(&orders), [pair("p3", "p1")]);
    assert_eq!(plan.report().status, BroadcastStatus::Running);
    assert_eq!(adds(&serve(&mut plan, &orders)), [pair("p1", "p3")]);
}

#[test]
fn a_held_root_the_caller_declares_gone_with_no_complete_peer_fails_the_broadcast() {
    let mut plan = running(specs(3), Tree::chain(3), RootKind::Held, opts());
    plan.mark_suspect("p0");
    assert_eq!(
        plan.report().status,
        BroadcastStatus::Failed {
            failure: Failure::RootFailed
        }
    );
}

#[test]
fn a_complete_peer_keeps_the_broadcast_alive_after_the_root_is_gone() {
    let mut plan = running(specs(3), Tree::chain(3), RootKind::Held, opts());
    plan.on_event("p1", complete());
    let orders = plan.mark_suspect("p0");
    assert_eq!(plan.report().status, BroadcastStatus::Running);
    assert!(orders.is_empty() || !addressed_to(&orders, "p0"));
}

// Plan: joining

#[test]
fn a_late_joiner_reads_under_a_peer_with_a_free_edge_slot() {
    let mut plan = running(
        specs(3),
        Tree::fan_out(3, 2).unwrap(),
        RootKind::Held,
        opts(),
    );
    let orders = plan.add_peer(spec(3)).unwrap();
    assert_eq!(opens(&orders), [pair("p1", "p3")]);
    let Order::Spawn { peer, params } = &orders[0] else {
        panic!("{orders:?}")
    };
    assert_eq!(peer, "p3");
    assert_eq!(params.role, Role::Node);
    assert_eq!(params.have, Vec::<usize>::new());
    let report = plan.report();
    assert_eq!(report.peers[3].parent.as_deref(), Some("p1"));
    assert_eq!(report.peers[3].depth, 2);
    assert_eq!(report.peers[3].status, PeerStatus::Waiting);
}

#[test]
fn a_late_joiner_is_spawned_with_the_chunks_it_holds_and_a_complete_one_is_a_root() {
    let mut plan = running(
        specs(3),
        Tree::fan_out(3, 2).unwrap(),
        RootKind::Held,
        opts(),
    );
    let part = PeerSpec {
        have: vec![0, 1],
        ..spec(3)
    };
    let orders = plan.add_peer(part).unwrap();
    let Order::Spawn { params, .. } = &orders[0] else {
        panic!()
    };
    assert_eq!(params.have, [0, 1]);
    assert_eq!(opens(&orders).len(), 1);
    let all = PeerSpec {
        have: vec![0, 1, 2, 3],
        ..spec(4)
    };
    let orders = plan.add_peer(all).unwrap();
    let Order::Spawn { params, .. } = &orders[0] else {
        panic!()
    };
    assert_eq!(
        params.role,
        Role::Root {
            root: RootKind::Held
        }
    );
    assert!(opens(&orders).is_empty());
    assert_eq!(orders.len(), 1);
}

#[test]
fn a_late_joiner_with_no_free_slot_in_the_tree_is_served_by_a_repair_edge() {
    let mut peers = specs(2);
    peers[1].leaf_only = true;
    let o = BroadcastOpts {
        fan_out: 1,
        ..opts()
    };
    let mut plan = running(peers, Tree::chain(2), RootKind::Held, o);
    let orders = plan.add_peer(spec(2)).unwrap();
    assert_eq!(opens(&orders), [pair("p0", "p2")]);
}

#[test]
fn a_late_joiner_is_never_placed_under_a_peer_the_plan_has_lost() {
    let mut plan = running(
        specs(3),
        Tree::fan_out(3, 2).unwrap(),
        RootKind::Held,
        opts(),
    );
    plan.mark_suspect("p1");
    plan.on_event("p2", landed(1));
    let orders = plan.add_peer(spec(3)).unwrap();
    assert_eq!(opens(&orders), [pair("p2", "p3")]);
}

#[test]
fn a_peer_that_joins_with_a_known_id_or_a_bad_have_is_refused() {
    let mut plan = running(specs(2), Tree::chain(2), RootKind::Held, opts());
    invalid(plan.add_peer(spec(1)));
    invalid(plan.add_peer(PeerSpec {
        have: vec![4],
        ..spec(2)
    }));
    invalid(plan.add_peer(PeerSpec {
        have: vec![2, 1],
        ..spec(2)
    }));
    // Nothing of the refused calls is left behind.
    assert_eq!(plan.report().peers.len(), 2);
    assert!(plan.add_peer(spec(2)).is_ok());
}

#[test]
fn a_plan_is_refused_whose_root_is_a_standby_or_not_a_root_or_has_no_source_room() {
    let mut standby = specs(2);
    standby[0].leaf_only = true;
    invalid(Broadcast::new(
        "b1",
        grid(4),
        standby,
        Tree::chain(2),
        RootKind::Held,
        opts(),
    ));
    invalid(Broadcast::new(
        "b1",
        grid(4),
        specs(2),
        parents(&[Some(1), None]),
        RootKind::Held,
        opts(),
    ));
    invalid(Broadcast::new(
        "b1",
        grid(4),
        specs(2),
        Tree::chain(2),
        RootKind::Held,
        BroadcastOpts {
            max_sources: 0,
            ..opts()
        },
    ));
}

// Plan: cancel

#[test]
fn cancel_of_a_peer_closes_it_and_repairs_its_readers() {
    let tree = parents(&[None, Some(0), Some(1)]);
    let mut plan = running(specs(3), tree, RootKind::Held, opts());
    let orders = plan.cancel(Some("p1"));
    assert!(orders.contains(&Order::Close {
        peer: "p1".to_string()
    }));
    assert_eq!(closes(&orders), [pair("p0", "p1")]);
    assert_eq!(opens(&orders), [pair("p0", "p2")]);
    assert_eq!(status(&plan, "p1"), PeerStatus::Closed);
    // A cancelled peer stays Closed whatever it reports.
    assert!(plan.on_event("p1", complete()).is_empty());
    assert_eq!(status(&plan, "p1"), PeerStatus::Closed);
}

#[test]
fn cancel_of_the_whole_broadcast_closes_every_peer_and_ends_it() {
    let mut plan = running(specs(3), Tree::chain(3), RootKind::Held, opts());
    plan.on_event("p2", complete());
    let orders = plan.cancel(None);
    let closed: Vec<&str> = orders
        .iter()
        .filter_map(|o| match o {
            Order::Close { peer } => Some(peer.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(closed, ["p0", "p1", "p2"]);
    let report = plan.report();
    assert_eq!(
        report.status,
        BroadcastStatus::Failed {
            failure: Failure::Cancelled
        }
    );
    assert!(report.peers.iter().all(|p| p.status == PeerStatus::Closed));
    assert!(plan.on_event("p1", landed(1)).is_empty());
    assert!(plan.cancel(None).is_empty());
    invalid(plan.add_peer(spec(3)));
}

// Plan: report

#[test]
fn the_report_gives_each_peers_parent_depth_status_and_what_it_has_read() {
    let tree = parents(&[None, Some(0), Some(1)]);
    let mut plan = running(specs(3), tree, RootKind::Held, opts());
    plan.on_event("p1", landed(2));
    plan.on_event("p1", landed(1));
    plan.on_event("p0", complete());
    plan.on_event(
        "p2",
        RelayEvent::Complete {
            report: relay_report(&["p1"]),
        },
    );
    let report = plan.report();
    assert_eq!(report.status, BroadcastStatus::Running);
    let ids: Vec<&str> = report.peers.iter().map(|p| p.id.as_str()).collect();
    assert_eq!(ids, ["p0", "p1", "p2"]);
    let p1 = &report.peers[1];
    assert_eq!(
        (p1.parent.as_deref(), p1.depth, p1.status, p1.bytes),
        (Some("p0"), 1, PeerStatus::Reading, 300)
    );
    assert_eq!(p1.sources, ["p0"]);
    let p2 = &report.peers[2];
    assert_eq!((p2.parent.as_deref(), p2.depth), (Some("p1"), 2));
    assert_eq!(p2.status, PeerStatus::Complete);
    assert_eq!(p2.held, [0, 1, 2, 3]);
    assert_eq!(p2.sources, ["p1"]);
    assert_eq!(report.peers[0].parent, None);
    assert_eq!(report.peers[0].depth, 0);
}

#[test]
fn a_repair_is_counted_in_the_peers_report() {
    let tree = parents(&[None, Some(0), Some(0), Some(1)]);
    let mut plan = running(specs(4), tree, RootKind::Held, opts());
    let orders = plan.on_event("p3", failed("p1", FailKind::Error));
    serve(&mut plan, &orders);
    let report = plan.report();
    assert_eq!(report.peers[3].repairs, 1);
    assert_eq!(report.peers[3].sources, ["p0"]);
    assert_eq!(report.peers[2].repairs, 0);
}

// Plan: snapshot and resume

fn info(
    peer: &str,
    state: RelayState,
    held: &[usize],
    sources: &[&str],
    edges: &[&str],
) -> RelayInfo {
    RelayInfo {
        id: "b1".to_string(),
        peer: peer.to_string(),
        state,
        held: held.to_vec(),
        sources: sources.iter().map(|s| s.to_string()).collect(),
        edges: edges.iter().map(|s| s.to_string()).collect(),
    }
}

#[test]
fn a_snapshot_is_json_with_a_version_and_resume_refuses_another_version_or_junk() {
    let plan = running(specs(2), Tree::chain(2), RootKind::Held, opts());
    let snapshot = plan.snapshot();
    let mut value: serde_json::Value = serde_json::from_slice(&snapshot).unwrap();
    let v = value["v"].as_u64().expect("a v field");
    value["v"] = (v + 1).into();
    invalid(Broadcast::resume(
        &serde_json::to_vec(&value).unwrap(),
        vec![],
    ));
    invalid(Broadcast::resume(b"not a snapshot", vec![]));
    invalid(Broadcast::resume(b"{}", vec![]));
}

#[test]
fn resume_with_the_survey_of_a_calm_cluster_changes_nothing() {
    let mut plan = running(specs(3), Tree::chain(3), RootKind::Held, opts());
    plan.on_event("p0", complete());
    plan.on_event("p1", landed(2));
    let survey = vec![
        info("p0", RelayState::Complete, &[0, 1, 2, 3], &[], &["p1"]),
        info("p1", RelayState::Reading, &[0, 1], &["p0"], &["p2"]),
        info("p2", RelayState::Reading, &[], &["p1"], &[]),
    ];
    let (resumed, orders) = Broadcast::resume(&plan.snapshot(), survey).unwrap();
    assert!(orders.is_empty());
    let (before, after) = (plan.report(), resumed.report());
    assert_eq!(before.status, after.status);
    for (a, b) in before.peers.iter().zip(&after.peers) {
        assert_eq!((&a.id, a.status), (&b.id, b.status));
    }
    assert_eq!(after.peers[1].held, [0, 1]);
}

#[test]
fn resume_takes_chunk_state_from_the_survey_and_closes_the_edges_whose_grant_was_lost() {
    let plan = running(specs(3), Tree::chain(3), RootKind::Held, opts());
    // p2 never got its AddSource, though p1's edge to it is open.
    let survey = vec![
        info("p0", RelayState::Complete, &[0, 1, 2, 3], &[], &["p1"]),
        info("p1", RelayState::Reading, &[0, 1], &["p0"], &["p2"]),
        info("p2", RelayState::Idle, &[], &[], &[]),
    ];
    let (resumed, orders) = Broadcast::resume(&plan.snapshot(), survey).unwrap();
    assert_eq!(closes(&orders), [pair("p1", "p2")]);
    assert_eq!(opens(&orders), [pair("p0", "p2"), pair("p1", "p2")]);
    let close_at = orders
        .iter()
        .position(|o| matches!(o, Order::CloseEdge { .. }))
        .unwrap();
    let open_at = orders
        .iter()
        .position(|o| {
            *o == Order::OpenEdge {
                holder: "p1".into(),
                child: "p2".into(),
            }
        })
        .unwrap();
    assert!(close_at < open_at, "{orders:?}");
    let report = resumed.report();
    assert_eq!(report.peers[0].status, PeerStatus::Complete);
    assert_eq!(report.peers[1].held, [0, 1]);
}

#[test]
fn resume_treats_a_node_missing_from_the_survey_as_closed_and_repairs_its_readers() {
    let plan = running(specs(3), Tree::chain(3), RootKind::Held, opts());
    let survey = vec![
        info("p0", RelayState::Complete, &[0, 1, 2, 3], &[], &["p1"]),
        info("p2", RelayState::Reading, &[0], &["p1"], &[]),
    ];
    let (resumed, orders) = Broadcast::resume(&plan.snapshot(), survey).unwrap();
    assert_eq!(status(&resumed, "p1"), PeerStatus::Closed);
    assert_eq!(drops(&orders), [pair("p2", "p1")]);
    assert_eq!(closes(&orders), [pair("p0", "p1")]);
    assert_eq!(opens(&orders), [pair("p0", "p2")]);
    assert!(!addressed_to(&orders, "p1"));
}

#[test]
fn resume_keeps_a_cancelled_broadcast_cancelled_and_a_suspects_memory() {
    let mut plan = running(specs(3), Tree::chain(3), RootKind::Held, opts());
    plan.on_event("p1", landed(1));
    plan.on_event("p2", failed("p1", FailKind::Corrupt));
    let survey = vec![
        info(
            "p0",
            RelayState::Complete,
            &[0, 1, 2, 3],
            &[],
            &["p1", "p2"],
        ),
        info("p1", RelayState::Reading, &[0], &["p0"], &[]),
        info("p2", RelayState::Reading, &[], &["p0"], &[]),
    ];
    let (mut resumed, _) = Broadcast::resume(&plan.snapshot(), survey.clone()).unwrap();
    // p1 stays suspect for p2 after the restart.
    let orders = resumed.on_event("p2", failed("p0", FailKind::Error));
    assert!(!opens(&orders).iter().any(|(h, _)| h == "p1"), "{orders:?}");
    plan.cancel(None);
    let (resumed, orders) = Broadcast::resume(&plan.snapshot(), survey).unwrap();
    assert_eq!(
        resumed.report().status,
        BroadcastStatus::Failed {
            failure: Failure::Cancelled
        }
    );
    assert!(orders.is_empty());
}

// The simulated cluster

enum Msg {
    Event(String, RelayEvent),
    Grant {
        holder: String,
        child: String,
        grant: Vec<u8>,
    },
}

impl Msg {
    /// Messages with one key arrive in the order they were sent.
    fn key(&self) -> String {
        match self {
            Msg::Event(peer, _) => peer.clone(),
            Msg::Grant { holder, child, .. } => format!("{holder}>{child}"),
        }
    }
}

struct Node {
    state: RelayState,
    root: Option<RootKind>,
    held: BTreeSet<usize>,
    /// The last chunk of a pending root, which is not served before `commit`.
    withheld: Option<usize>,
    sources: Vec<String>,
    used: BTreeSet<String>,
    /// The open edges, by child, with the grant each was opened with.
    edges: BTreeMap<String, Vec<u8>>,
    dead: bool,
    /// How many times each chunk landed from a source.
    lands: BTreeMap<usize, usize>,
    /// Landed and not yet reported.
    unreported: (usize, u64),
}

impl Node {
    fn serves(&self, chunk: usize) -> bool {
        self.held.contains(&chunk) && self.withheld != Some(chunk)
    }
}

struct Sim {
    plan: Broadcast,
    chunks: Chunks,
    opts: BroadcastOpts,
    specs: BTreeMap<String, PeerSpec>,
    nodes: BTreeMap<String, Node>,
    inbox: Vec<Msg>,
    rng: fastrand::Rng,
    /// Dead peers the caller has not noticed yet.
    dead_unreported: BTreeSet<String>,
    /// `(reader, source, chunk)`: the read of `chunk` by `reader` from `source` lands corrupt.
    corrupt: Vec<(String, String, usize)>,
    /// Edges the tree or a join placed, which need not start at an armed holder.
    placed: BTreeSet<(String, String)>,
    initial_children: BTreeMap<String, usize>,
    /// Whether a turn of a relay lands every chunk it can in the fixed order, or one.
    land_all: bool,
    grants: u64,
    history: Vec<Order>,
    log: Vec<String>,
}

impl Sim {
    fn new(
        seed: u64,
        peers: Vec<PeerSpec>,
        nchunks: usize,
        tree: Tree,
        root: RootKind,
        o: BroadcastOpts,
    ) -> Sim {
        let mut initial_children = BTreeMap::new();
        for parent in tree.parent.iter().flatten() {
            *initial_children
                .entry(peers[*parent].id.clone())
                .or_insert(0) += 1;
        }
        let chunks = grid(nchunks);
        let specs = peers.iter().map(|p| (p.id.clone(), p.clone())).collect();
        let plan = Broadcast::new("b1", chunks.clone(), peers, tree, root, o.clone()).unwrap();
        let mut sim = Sim {
            plan,
            chunks,
            opts: o,
            specs,
            nodes: BTreeMap::new(),
            inbox: vec![],
            rng: fastrand::Rng::with_seed(seed),
            dead_unreported: BTreeSet::new(),
            corrupt: vec![],
            placed: BTreeSet::new(),
            initial_children,
            land_all: true,
            grants: 0,
            history: vec![],
            log: vec![],
        };
        let orders = sim.plan.start();
        sim.place(&orders, None);
        sim.apply(orders);
        sim
    }

    /// Marks the edges of `orders` that the tree placed (`only` is the joiner, or every edge).
    fn place(&mut self, orders: &[Order], only: Option<&str>) {
        for (holder, child) in opens(orders) {
            if only.is_none_or(|c| c == child) {
                self.placed.insert((holder, child));
            }
        }
    }

    fn note(&mut self, line: String) {
        self.log.push(line);
    }

    fn apply(&mut self, orders: Vec<Order>) {
        for order in orders {
            self.note(format!("order {order:?}"));
            self.history.push(order.clone());
            match order {
                Order::Spawn { peer, params } => self.spawn(&peer, params),
                Order::OpenEdge { holder, child } => self.open_edge(&holder, &child),
                Order::AddSource {
                    peer,
                    from,
                    meta,
                    grant,
                } => self.add_source(&peer, &from, meta, grant),
                Order::DropSource { peer, from, .. } => self.drop_source(&peer, &from),
                Order::CloseEdge { holder, child } => {
                    let node = self.nodes.get_mut(&holder).expect("a spawned holder");
                    if !node.dead {
                        node.edges.remove(&child);
                    }
                }
                Order::Close { peer } => self.close(&peer),
            }
        }
    }

    fn spawn(&mut self, peer: &str, params: RelayParams) {
        assert!(!self.nodes.contains_key(peer), "{peer} is spawned twice");
        assert_eq!((params.id.as_str(), params.peer.as_str()), ("b1", peer));
        assert_eq!(params.chunks, self.chunks);
        let all: BTreeSet<usize> = (0..self.chunks.count()).collect();
        let held: BTreeSet<usize> = params.have.iter().copied().collect();
        let last = self.chunks.count() - 1;
        let (state, root, withheld) = match params.role {
            Role::Root {
                root: RootKind::Held,
            } => {
                assert_eq!(held, all, "a held root has every chunk");
                (RelayState::Complete, Some(RootKind::Held), None)
            }
            Role::Root {
                root: RootKind::Pending,
            } => (RelayState::Staging, Some(RootKind::Pending), Some(last)),
            Role::Node if held == all => (RelayState::Complete, None, None),
            Role::Node => (RelayState::Idle, None, None),
        };
        let node = Node {
            state,
            root,
            held,
            withheld,
            sources: vec![],
            used: BTreeSet::new(),
            edges: BTreeMap::new(),
            dead: false,
            lands: BTreeMap::new(),
            unreported: (0, 0),
        };
        self.nodes.insert(peer.to_string(), node);
        if state == RelayState::Complete {
            self.send(
                peer,
                RelayEvent::Complete {
                    report: relay_report(&[]),
                },
            );
        }
    }

    fn send(&mut self, peer: &str, ev: RelayEvent) {
        self.inbox.push(Msg::Event(peer.to_string(), ev));
    }

    /// Whether the plan may give `holder` a reader: it is complete, or reading with chunks to
    /// arm, or a root, or has an event in flight that says otherwise.
    fn holder_ok(&self, holder: &str) -> bool {
        let n = &self.nodes[holder];
        n.dead
            || n.state == RelayState::Complete
            || (matches!(
                n.state,
                RelayState::Idle | RelayState::Reading | RelayState::Staging
            ) && (!n.held.is_empty() || n.root.is_some()))
            || self
                .inbox
                .iter()
                .any(|m| matches!(m, Msg::Event(p, _) if p == holder))
    }

    fn open_edge(&mut self, holder: &str, child: &str) {
        let ok = self.holder_ok(holder);
        let placed = self
            .placed
            .contains(&(holder.to_string(), child.to_string()));
        let node = self.nodes.get_mut(holder).expect("a spawned holder");
        if node.dead {
            self.dead_unreported.insert(holder.to_string());
            return;
        }
        if node.state == RelayState::Closed {
            return;
        }
        assert!(
            ok || placed,
            "{child} is given {holder}, which has nothing to serve ({:?})",
            node.state
        );
        assert!(
            !node.edges.contains_key(child),
            "{holder} already has an edge to {child}"
        );
        self.grants += 1;
        let grant = format!("grant {holder}>{child} #{}", self.grants).into_bytes();
        node.edges.insert(child.to_string(), grant.clone());
        self.inbox.push(Msg::Grant {
            holder: holder.to_string(),
            child: child.to_string(),
            grant,
        });
    }

    fn add_source(&mut self, peer: &str, from: &str, meta: Vec<u8>, grant: Vec<u8>) {
        assert_eq!(meta, self.specs[from].meta, "the holder's meta");
        let holder = &self.nodes[from];
        if !holder.dead && holder.state != RelayState::Closed {
            assert_eq!(
                holder.edges.get(peer),
                Some(&grant),
                "a grant that is not open"
            );
        }
        let node = self.nodes.get_mut(peer).expect("a spawned peer");
        if node.dead {
            self.dead_unreported.insert(peer.to_string());
            return;
        }
        if matches!(node.state, RelayState::Complete | RelayState::Closed) {
            // The relay refuses; the plan has not heard yet that the peer is done.
            assert!(
                self.inbox
                    .iter()
                    .any(|m| matches!(m, Msg::Event(p, _) if p == peer)),
                "AddSource to {peer}, which is {:?}",
                node.state
            );
            return;
        }
        assert!(
            !node.sources.iter().any(|s| s == from),
            "{from} added twice"
        );
        node.sources.push(from.to_string());
        match node.state {
            RelayState::Starved => {
                node.state = RelayState::Reading;
                let sources = node.sources.clone();
                self.send(peer, RelayEvent::Reattached { sources });
            }
            RelayState::Idle => node.state = RelayState::Reading,
            _ => {}
        }
    }

    fn drop_source(&mut self, peer: &str, from: &str) {
        let node = &self.nodes[peer];
        if node.dead || !node.sources.iter().any(|s| s == from) {
            return;
        }
        self.fail_source(peer, from, FailKind::Error, None);
    }

    fn close(&mut self, peer: &str) {
        let node = self.nodes.get_mut(peer).expect("a spawned peer");
        if node.dead {
            self.dead_unreported.insert(peer.to_string());
            return;
        }
        node.state = RelayState::Closed;
        node.edges.clear();
        self.send(peer, closed());
    }

    /// The relay drops source `from` and says so; with none left it is starved.
    fn fail_source(&mut self, peer: &str, from: &str, fail: FailKind, chunk: Option<usize>) {
        let node = self.nodes.get_mut(peer).expect("a spawned peer");
        node.sources.retain(|s| s != from);
        let starved_now = node.sources.is_empty();
        let missing = self.chunks.count() - node.held.len();
        if starved_now {
            node.state = RelayState::Starved;
        }
        self.send(
            peer,
            RelayEvent::SourceFailed {
                from: from.to_string(),
                fail,
                chunk,
                why: "sim".to_string(),
            },
        );
        if starved_now {
            self.send(peer, RelayEvent::Starved { missing });
        }
    }

    fn flush(&mut self, peer: &str) -> bool {
        let node = self.nodes.get_mut(peer).unwrap();
        let (chunks, bytes) = std::mem::take(&mut node.unreported);
        if chunks == 0 {
            return false;
        }
        self.send(peer, RelayEvent::Landed { chunks, bytes });
        true
    }

    fn land(&mut self, peer: &str, chunk: usize, from: &str) {
        let len = self.chunks.lens[chunk];
        let total = self.chunks.count();
        let node = self.nodes.get_mut(peer).unwrap();
        node.held.insert(chunk);
        *node.lands.entry(chunk).or_insert(0) += 1;
        node.unreported.0 += 1;
        node.unreported.1 += len;
        node.used.insert(from.to_string());
        if node.held.len() == total {
            node.state = RelayState::Complete;
            let sources: Vec<String> = node.used.iter().cloned().collect();
            let sources: Vec<&str> = sources.iter().map(String::as_str).collect();
            self.flush(peer);
            self.send(
                peer,
                RelayEvent::Complete {
                    report: relay_report(&sources),
                },
            );
        }
    }

    /// The (chunk, source) pairs `peer` could land now.
    fn options(&self, peer: &str) -> Vec<(usize, String)> {
        let node = &self.nodes[peer];
        let mut options = vec![];
        for chunk in (0..self.chunks.count()).filter(|c| !node.held.contains(c)) {
            for source in &node.sources {
                if self.nodes[source].serves(chunk) {
                    options.push((chunk, source.clone()));
                }
            }
        }
        options
    }

    /// One turn of `peer`'s relay: it notices failed sources and lands chunks (all it can when
    /// `all`, else one). Whether anything happened.
    fn act(&mut self, peer: &str, all: bool) -> bool {
        let node = &self.nodes[peer];
        if node.dead {
            return false;
        }
        if node.state != RelayState::Reading {
            return self.flush(peer);
        }
        let mut progressed = false;
        for source in node.sources.clone() {
            let holder = &self.nodes[&source];
            let fail = if holder.dead {
                Some(FailKind::Error)
            } else if holder.state == RelayState::Closed || !holder.edges.contains_key(peer) {
                Some(FailKind::Revoked)
            } else {
                None
            };
            if let Some(fail) = fail {
                self.fail_source(peer, &source, fail, None);
                progressed = true;
            }
        }
        while self.nodes[peer].state == RelayState::Reading {
            let options = self.options(peer);
            if options.is_empty() {
                break;
            }
            let (chunk, source) = options[self.rng.usize(..options.len())].clone();
            progressed = true;
            let hit = self
                .corrupt
                .iter()
                .position(|(r, s, c)| r == peer && *s == source && *c == chunk);
            if let Some(at) = hit {
                self.corrupt.remove(at);
                self.fail_source(peer, &source, FailKind::Corrupt, Some(chunk));
                continue;
            }
            self.land(peer, chunk, &source);
            if !all {
                break;
            }
        }
        if all || self.rng.bool() {
            progressed |= self.flush(peer);
        }
        progressed
    }

    fn deliverable(&self) -> Vec<usize> {
        let mut seen = BTreeSet::new();
        (0..self.inbox.len())
            .filter(|&i| seen.insert(self.inbox[i].key()))
            .collect()
    }

    fn deliver(&mut self, at: usize) {
        let orders = match self.inbox.remove(at) {
            Msg::Event(peer, ev) => {
                self.note(format!("event {peer} {ev:?}"));
                self.plan.on_event(&peer, ev)
            }
            Msg::Grant {
                holder,
                child,
                grant,
            } => {
                self.note(format!("grant {holder}>{child}"));
                self.plan.on_grant(&holder, &child, grant)
            }
        };
        self.apply(orders);
    }

    /// The caller learns that `peer` is gone.
    fn notice(&mut self, peer: &str) {
        self.dead_unreported.remove(peer);
        self.note(format!("caller: {peer} is suspect"));
        let orders = self.plan.mark_suspect(peer);
        self.apply(orders);
    }

    fn kill(&mut self, peer: &str) {
        self.note(format!("kill {peer}"));
        let node = self.nodes.get_mut(peer).unwrap();
        node.dead = true;
        node.unreported = (0, 0);
        self.dead_unreported.insert(peer.to_string());
    }

    fn corrupt(&mut self, reader: &str, from: &str, chunk: usize) {
        self.corrupt
            .push((reader.to_string(), from.to_string(), chunk));
    }

    fn add_peer(&mut self, p: PeerSpec) -> Result<(), Error> {
        let id = p.id.clone();
        self.note(format!("caller: add_peer {id}"));
        self.specs.insert(id.clone(), p.clone());
        let orders = self.plan.add_peer(p)?;
        self.place(&orders, Some(&id));
        self.apply(orders);
        Ok(())
    }

    fn land_root(&mut self, root: &str, chunks: &[usize]) {
        let len: Vec<u64> = chunks.iter().map(|&c| self.chunks.lens[c]).collect();
        let node = self.nodes.get_mut(root).unwrap();
        for (c, len) in chunks.iter().zip(len) {
            node.held.insert(*c);
            node.unreported.0 += 1;
            node.unreported.1 += len;
        }
        self.flush(root);
    }

    fn commit_root(&mut self, root: &str) {
        let node = self.nodes.get_mut(root).unwrap();
        assert_eq!(
            node.held.len() + 1,
            self.chunks.count(),
            "all but the last chunk landed"
        );
        node.held.insert(self.chunks.count() - 1);
        node.withheld = None;
        node.state = RelayState::Complete;
        self.flush(root);
        self.send(
            root,
            RelayEvent::Complete {
                report: relay_report(&[]),
            },
        );
    }

    fn fail_root(&mut self, root: &str) {
        self.close(root);
    }

    /// One step in a fixed order: the oldest message, else the first peer that can act, else the
    /// caller noticing a dead peer. Whether anything happened.
    fn fifo_step(&mut self) -> bool {
        if !self.inbox.is_empty() {
            self.deliver(0);
            return true;
        }
        for peer in self.nodes.keys().cloned().collect::<Vec<_>>() {
            if self.act(&peer, self.land_all) {
                return true;
            }
        }
        if let Some(dead) = self.dead_unreported.first().cloned() {
            self.notice(&dead);
            return true;
        }
        false
    }

    /// One step in a random order. Whether anything happened.
    fn random_step(&mut self) -> bool {
        enum Act {
            Deliver(usize),
            Peer(String),
            Notice(String),
        }
        let mut acts: Vec<Act> = self.deliverable().into_iter().map(Act::Deliver).collect();
        acts.extend(self.nodes.keys().cloned().map(Act::Peer));
        for dead in self.dead_unreported.clone() {
            if self.rng.usize(..8) == 0 {
                acts.push(Act::Notice(dead));
            }
        }
        self.rng.shuffle(&mut acts);
        for act in acts {
            match act {
                Act::Deliver(at) => {
                    self.deliver(at);
                    return true;
                }
                Act::Peer(peer) => {
                    if self.act(&peer, false) {
                        return true;
                    }
                }
                Act::Notice(dead) => {
                    self.notice(&dead);
                    return true;
                }
            }
        }
        false
    }

    /// Runs in the fixed order until nothing can happen.
    fn settle(&mut self) {
        for _ in 0..200_000 {
            if !self.fifo_step() {
                return;
            }
            self.check();
        }
        panic!("the broadcast never went quiet");
    }

    fn landings(&self) -> usize {
        self.nodes
            .values()
            .map(|n| n.lands.values().sum::<usize>())
            .sum()
    }

    /// Runs in a random order until `n` chunks have landed in all, or nothing can happen.
    fn run_until_landings(&mut self, n: usize) {
        while self.landings() < n {
            if !self.random_step() {
                return;
            }
            self.check();
        }
    }

    fn state(&self, peer: &str) -> RelayState {
        self.nodes[peer].state
    }

    fn survey(&self) -> Vec<RelayInfo> {
        self.nodes
            .iter()
            .filter(|(_, n)| !n.dead)
            .map(|(id, n)| RelayInfo {
                id: "b1".to_string(),
                peer: id.clone(),
                state: n.state,
                held: n.held.iter().copied().collect(),
                sources: n.sources.clone(),
                edges: n.edges.keys().cloned().collect(),
            })
            .collect()
    }

    /// The coordinator dies with its messages in flight, and another resumes from the last
    /// snapshot and a survey of the nodes.
    fn restart(&mut self) {
        self.note("coordinator restarts".to_string());
        let snapshot = self.plan.snapshot();
        let (plan, orders) = Broadcast::resume(&snapshot, self.survey()).unwrap();
        self.plan = plan;
        self.inbox.clear();
        self.dead_unreported.clear();
        self.apply(orders);
    }

    /// What must hold after every step.
    fn check(&self) {
        let limit = |id: &str| {
            let tree = self.initial_children.get(id).copied().unwrap_or(0);
            tree.max(self.opts.fan_out) + self.opts.repairs_per_holder
        };
        let live =
            |n: &Node| !n.dead && !matches!(n.state, RelayState::Closed | RelayState::Complete);
        for (id, n) in &self.nodes {
            for (chunk, times) in &n.lands {
                assert_eq!(*times, 1, "{id} landed chunk {chunk} {times} times");
            }
            assert!(
                n.dead || n.edges.len() <= limit(id),
                "{id} has {} open edges, over its limit {}",
                n.edges.len(),
                limit(id)
            );
        }
        // No cycle of peers that wait on each other: a reader waits on each of its sources, unless
        // one of the two is done.
        for start in self.nodes.keys() {
            let mut seen = BTreeSet::new();
            let mut stack = vec![start.clone()];
            while let Some(reader) = stack.pop() {
                if !live(&self.nodes[&reader]) {
                    continue;
                }
                for holder in &self.nodes[&reader].sources {
                    if live(&self.nodes[holder]) {
                        assert_ne!(holder, start, "{start} waits on itself through {reader}");
                        if seen.insert(holder.clone()) {
                            stack.push(holder.clone());
                        }
                    }
                }
            }
        }
    }

    /// Every live peer is complete with the exact chunks, the plan says so, and no edge is left
    /// open to a completed peer.
    fn assert_done(&self) {
        let all: BTreeSet<usize> = (0..self.chunks.count()).collect();
        for (id, n) in &self.nodes {
            if n.dead || n.state == RelayState::Closed {
                continue;
            }
            assert_eq!(n.state, RelayState::Complete, "{id}\n{}", self.tail());
            assert_eq!(n.held, all, "{id}");
            for child in n.edges.keys() {
                let c = &self.nodes[child];
                assert!(
                    c.dead || c.state != RelayState::Complete,
                    "{id} still has an edge to {child}, which is complete"
                );
            }
        }
        let report = self.plan.report();
        assert_eq!(report.status, BroadcastStatus::Complete, "{}", self.tail());
        for p in &report.peers {
            let n = &self.nodes[&p.id];
            if n.dead || n.state == RelayState::Closed {
                // A peer that completed before it went stays complete.
                assert!(
                    matches!(p.status, PeerStatus::Closed | PeerStatus::Complete),
                    "{} is {:?}",
                    p.id,
                    p.status
                );
            } else {
                assert_eq!(p.status, PeerStatus::Complete, "{}", p.id);
                assert_eq!(p.held, all.iter().copied().collect::<Vec<_>>());
            }
        }
    }

    fn tail(&self) -> String {
        let from = self.log.len().saturating_sub(70);
        self.log[from..].join("\n")
    }

    /// `(peer, status, held)` of the plan's report.
    fn outcome(&self) -> (BroadcastStatus, Vec<(String, PeerStatus, Vec<usize>)>) {
        let report = self.plan.report();
        let peers = report
            .peers
            .into_iter()
            .map(|p| {
                let held = if p.status == PeerStatus::Closed {
                    vec![]
                } else {
                    p.held
                };
                (p.id, p.status, held)
            })
            .collect();
        (report.status, peers)
    }
}

fn cluster(n: usize, nchunks: usize, tree: Tree, root: RootKind, o: BroadcastOpts) -> Sim {
    Sim::new(7, specs(n), nchunks, tree, root, o)
}

/// The sources the plan gave `peer`, in order, from the orders after `from` of the history.
fn sources_after(sim: &Sim, from: usize, peer: &str) -> Vec<String> {
    sim.history[from..]
        .iter()
        .filter_map(|o| match o {
            Order::AddSource { peer: p, from, .. } if p == peer => Some(from.clone()),
            _ => None,
        })
        .collect()
}

// Whole broadcasts

#[test]
fn every_shape_delivers_every_chunk_to_every_peer_once() {
    let shapes = [
        Tree::chain(5),
        Tree::star(5),
        Tree::fan_out(7, 2).unwrap(),
        Tree::fan_out(9, 3).unwrap(),
    ];
    for tree in shapes {
        let n = tree.parent.len();
        for root in [RootKind::Held, RootKind::Pending] {
            let mut sim = cluster(n, 6, tree.clone(), root, opts());
            if root == RootKind::Pending {
                sim.land_root("p0", &[3, 1, 0, 2, 4]);
                sim.settle();
                sim.commit_root("p0");
            }
            sim.settle();
            sim.assert_done();
            for (id, node) in &sim.nodes {
                let landed: usize = node.lands.values().sum();
                let expected = if node.root.is_some() { 0 } else { 6 };
                assert_eq!(landed, expected, "{id}");
            }
        }
    }
}

#[test]
fn a_pending_root_lands_out_of_order_and_no_child_completes_before_the_commit() {
    let mut sim = cluster(3, 5, Tree::chain(3), RootKind::Pending, opts());
    sim.land_root("p0", &[3]);
    sim.settle();
    sim.land_root("p0", &[0, 2, 1]);
    sim.settle();
    assert_eq!(sim.nodes["p1"].held.len(), 4);
    assert_eq!(sim.nodes["p2"].held.len(), 4);
    for p in ["p0", "p1", "p2"] {
        assert_ne!(sim.state(p), RelayState::Complete, "{p}");
    }
    assert_eq!(sim.plan.report().status, BroadcastStatus::Running);
    sim.commit_root("p0");
    sim.settle();
    sim.assert_done();
}

#[test]
fn a_failed_holder_with_children_loses_nothing_and_every_child_finds_another_source() {
    let tree = parents(&[None, Some(0), Some(1), Some(1), Some(1), Some(0)]);
    let o = BroadcastOpts {
        fan_out: 3,
        repairs_per_holder: 3,
        ..opts()
    };
    let mut sim = Sim::new(3, specs(6), 6, tree, RootKind::Held, o);
    sim.run_until_landings(5);
    let mark = sim.history.len();
    sim.kill("p1");
    sim.settle();
    sim.assert_done();
    for child in ["p2", "p3", "p4"] {
        let sources = sources_after(&sim, mark, child);
        assert!(!sources.is_empty(), "{child} got no new source");
        assert!(sources.iter().all(|s| s != "p1"), "{child}: {sources:?}");
    }
}

#[test]
fn a_reader_attached_to_a_holder_that_is_behind_gets_every_chunk_as_the_holder_lands_it() {
    let peers = vec![
        at(0, &["za", "h0"]),
        at(1, &["zb", "h1"]),
        at(2, &["zb", "h2"]),
        at(3, &["zb", "h3"]),
    ];
    let tree = parents(&[None, Some(0), Some(0), Some(1)]);
    let o = BroadcastOpts {
        max_sources: 1,
        ..opts()
    };
    let mut sim = Sim::new(5, peers, 6, tree, RootKind::Held, o);
    // Deliver the start-up messages, then let p2 land one chunk and nobody else land any.
    for _ in 0..20 {
        if sim.inbox.is_empty() {
            break;
        }
        sim.deliver(0);
    }
    assert!(sim.act("p2", false));
    sim.flush("p2");
    while !sim.inbox.is_empty() {
        sim.deliver(0);
    }
    assert_eq!(sim.nodes["p2"].held.len(), 1);
    let mark = sim.history.len();
    sim.kill("p1");
    sim.settle();
    sim.assert_done();
    // p3 had p1 only; it reads from p2, which shares its zone and is behind.
    assert_eq!(sources_after(&sim, mark, "p3"), ["p2"]);
}

#[test]
fn killing_a_held_root_and_replacing_it_with_a_peer_that_holds_everything_completes_everyone() {
    let mut sim = cluster(4, 6, Tree::chain(4), RootKind::Held, opts());
    sim.run_until_landings(4);
    sim.kill("p0");
    sim.settle();
    let report = sim.plan.report();
    assert_eq!(
        report.status,
        BroadcastStatus::Failed {
            failure: Failure::RootFailed
        }
    );
    let root = PeerSpec {
        have: (0..6).collect(),
        ..spec(4)
    };
    sim.add_peer(root).unwrap();
    sim.settle();
    sim.assert_done();
    // Landed chunks were kept: every chunk landed once at each of the three readers.
    assert_eq!(sim.landings(), 3 * 6);
}

#[test]
fn a_pending_root_that_fails_before_commit_completes_no_child_and_a_replacement_completes_them() {
    let mut sim = cluster(
        4,
        5,
        Tree::fan_out(4, 2).unwrap(),
        RootKind::Pending,
        opts(),
    );
    sim.land_root("p0", &[0, 1, 2]);
    sim.settle();
    sim.fail_root("p0");
    sim.settle();
    assert_eq!(
        sim.plan.report().status,
        BroadcastStatus::Failed {
            failure: Failure::RootFailed
        }
    );
    for p in ["p1", "p2", "p3"] {
        assert_ne!(sim.state(p), RelayState::Complete, "{p}");
        assert_eq!(sim.nodes[p].held.len(), 3, "{p}");
    }
    let before: Vec<usize> = ["p1", "p2", "p3"]
        .iter()
        .map(|p| sim.nodes[*p].lands.values().sum())
        .collect();
    let root = PeerSpec {
        have: (0..5).collect(),
        ..spec(4)
    };
    sim.add_peer(root).unwrap();
    sim.settle();
    sim.assert_done();
    // The three chunks each reader held were not read again.
    for (p, before) in ["p1", "p2", "p3"].iter().zip(before) {
        assert_eq!(
            sim.nodes[*p].lands.values().sum::<usize>(),
            before + 2,
            "{p}"
        );
    }
}

#[test]
fn a_corrupt_chunk_is_read_from_another_holder_and_the_corrupting_holder_is_not_offered_again() {
    let tree = parents(&[None, Some(0), Some(0)]);
    let mut sim = cluster(3, 4, tree, RootKind::Held, opts());
    sim.corrupt("p1", "p0", 1);
    sim.settle();
    sim.assert_done();
    let again = sim
        .history
        .iter()
        .filter(
            |o| matches!(o, Order::OpenEdge { holder, child } if holder == "p0" && child == "p1"),
        )
        .count();
    assert_eq!(again, 1, "{}", sim.tail());
    assert!(sim.nodes["p1"].used.contains("p2"));
}

#[test]
fn a_late_joiner_at_any_stage_completes_and_never_reads_the_chunks_it_holds() {
    for (landed, have) in [
        (0, vec![]),
        (12, vec![]),
        (23, vec![2, 5]),
        (24, vec![0, 1]),
        (30, vec![3]),
    ] {
        let mut sim = cluster(4, 8, Tree::fan_out(4, 2).unwrap(), RootKind::Held, opts());
        sim.run_until_landings(landed);
        let joiner = PeerSpec {
            have: have.clone(),
            place: vec!["h1".to_string()],
            ..spec(4)
        };
        sim.add_peer(joiner).unwrap();
        sim.settle();
        sim.assert_done();
        let node = &sim.nodes["p4"];
        assert_eq!(
            node.lands.values().sum::<usize>(),
            8 - have.len(),
            "{landed}"
        );
        for c in have {
            assert!(!node.lands.contains_key(&c), "chunk {c} was read again");
        }
    }
}

#[test]
fn a_joiner_that_holds_everything_serves_the_peers_that_come_after() {
    let mut sim = cluster(2, 4, Tree::chain(2), RootKind::Held, opts());
    sim.settle();
    sim.add_peer(PeerSpec {
        have: (0..4).collect(),
        ..spec(2)
    })
    .unwrap();
    sim.add_peer(spec(3)).unwrap();
    sim.settle();
    sim.assert_done();
}

#[test]
fn a_restart_of_the_coordinator_at_any_step_gives_the_same_final_result() {
    // A fan-out tree whose inner peer dies and one of whose reads is corrupt.
    fn run(restart_at: Option<usize>) -> (BroadcastStatus, Vec<(String, PeerStatus, Vec<usize>)>) {
        let tree = parents(&[None, Some(0), Some(0), Some(1), Some(1), Some(2)]);
        let mut sim = Sim::new(9, specs(6), 5, tree, RootKind::Held, opts());
        sim.land_all = false;
        sim.corrupt("p5", "p2", 1);
        let mut killed = false;
        for step in 0.. {
            if restart_at == Some(step) {
                sim.restart();
            }
            if !killed && sim.nodes["p1"].held.len() >= 2 {
                sim.kill("p1");
                killed = true;
            }
            if !sim.fifo_step() {
                break;
            }
            sim.check();
            assert!(step < 5_000, "no end");
        }
        sim.assert_done();
        sim.outcome()
    }
    let baseline = run(None);
    // The script has fewer steps than this; later restarts are of a finished broadcast.
    for step in 0..200 {
        assert_eq!(run(Some(step)), baseline, "a restart before step {step}");
    }
}

// Random broadcasts

/// A cluster of random shape and size under random failures, joins and a coordinator restart,
/// run in a random order. Panics with the plan's last steps if anything is wrong.
fn random_case(seed: u64, restart: bool) {
    let mut rng = fastrand::Rng::with_seed(seed);
    let n = rng.usize(2..=9);
    let nchunks = rng.usize(1..=6);
    let k = rng.usize(1..=3);
    // A host that failed a reader is not offered to it again, with the peers on that host: the
    // roots have hosts of their own, so some copy is always on offer.
    let mut peers: Vec<PeerSpec> = (0..n)
        .map(|i| match i {
            0 => at(0, &["zr", "hr"]),
            _ => at(
                i,
                &[
                    &format!("z{}", rng.usize(0..2)),
                    &format!("h{}", rng.usize(0..4)),
                ],
            ),
        })
        .collect();
    let tree = match rng.usize(0..5) {
        0 => Tree::chain(n),
        1 => Tree::star(n),
        2 => Tree::fan_out(n, k).unwrap(),
        3 => Tree::host_first(&peers, k).unwrap(),
        _ => Tree::grouped(&peers, k).unwrap(),
    };
    for (i, p) in peers.iter_mut().enumerate().skip(1) {
        p.leaf_only = tree.children(i).is_empty() && rng.usize(0..6) == 0;
    }
    let o = BroadcastOpts {
        fan_out: k,
        repairs_per_holder: rng.usize(1..=3),
        max_sources: rng.usize(1..=4),
        ..opts()
    };
    let root = if rng.bool() {
        RootKind::Held
    } else {
        RootKind::Pending
    };
    let mut sim = Sim::new(seed, peers, nchunks, tree, root, o);

    // The schedule: at each step index, what the test does besides the random step.
    #[derive(Clone)]
    enum Do {
        Kill(String),
        Join(PeerSpec),
        Land(usize),
        Commit,
        RootDies,
        Restart,
    }
    let mut script: Vec<(usize, Do)> = vec![];
    for i in 1..n {
        if rng.usize(0..4) == 0 && script.len() < n / 2 {
            script.push((rng.usize(0..300), Do::Kill(format!("p{i}"))));
        }
    }
    let newcomer = |id: String, have: Vec<usize>, rng: &mut fastrand::Rng| PeerSpec {
        meta: id.clone().into_bytes(),
        id,
        place: vec![
            format!("z{}", rng.usize(0..2)),
            format!("h{}", rng.usize(0..4)),
        ],
        have,
        leaf_only: false,
    };
    for j in 0..rng.usize(0..=2) {
        let have: Vec<usize> = match rng.usize(0..4) {
            0 => (0..nchunks).collect(),
            _ => (0..nchunks).filter(|_| rng.usize(0..3) == 0).collect(),
        };
        let mut p = newcomer(format!("j{j}"), have, &mut rng);
        p.leaf_only = rng.usize(0..6) == 0;
        script.push((rng.usize(0..300), Do::Join(p)));
    }
    let mut commit_at = 0;
    if root == RootKind::Pending {
        let mut order: Vec<usize> = (0..nchunks - 1).collect();
        rng.shuffle(&mut order);
        for c in order {
            let when = rng.usize(0..200);
            commit_at = commit_at.max(when);
            script.push((when, Do::Land(c)));
        }
        if rng.usize(0..3) == 0 {
            script.push((rng.usize(0..=commit_at), Do::RootDies));
        } else {
            script.push((commit_at + rng.usize(1..60), Do::Commit));
        }
    } else if rng.usize(0..8) == 0 {
        script.push((rng.usize(0..300), Do::RootDies));
    }
    if restart {
        script.push((rng.usize(0..300), Do::Restart));
    }
    if let Some((when, _)) = script.iter().find(|(_, d)| matches!(d, Do::RootDies)) {
        let mut replacement = newcomer("replacement".to_string(), (0..nchunks).collect(), &mut rng);
        replacement.place = vec!["zr".to_string(), "hr2".to_string()];
        script.push((*when + rng.usize(0..80), Do::Join(replacement)));
    }
    script.sort_by_key(|(step, _)| *step);

    let mut pending = script.into_iter().peekable();
    let mut root_gone = false;
    let mut step = 0;
    loop {
        while pending.peek().is_some_and(|(when, _)| *when <= step) {
            match pending.next().unwrap().1 {
                Do::Kill(p) => sim.kill(&p),
                Do::Join(p) => sim.add_peer(p).unwrap(),
                Do::Land(c) => {
                    if !root_gone {
                        sim.land_root("p0", &[c]);
                    }
                }
                Do::Commit => {
                    if !root_gone {
                        sim.commit_root("p0");
                    }
                }
                Do::RootDies => {
                    root_gone = true;
                    if root == RootKind::Pending && rng.bool() {
                        sim.fail_root("p0");
                    } else {
                        sim.kill("p0");
                    }
                }
                Do::Restart => sim.restart(),
            }
        }
        let progressed = sim.random_step();
        sim.check();
        step += 1;
        if (!progressed && pending.peek().is_none()) || step > 20_000 {
            break;
        }
        if !progressed {
            // Nothing to do until the next scheduled step.
            step = pending.peek().map_or(step, |(when, _)| (*when).max(step));
        }
    }
    sim.settle();
    sim.assert_done();
}

fn run_seeds(seeds: std::ops::Range<u64>, restart: bool) {
    let mut failures = vec![];
    for seed in seeds.clone() {
        let outcome = catch_unwind(AssertUnwindSafe(|| random_case(seed, restart)));
        if let Err(payload) = outcome {
            let msg = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            failures.push(format!("seed {seed}: {msg}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} seeds failed; the first three:\n{}",
        failures.len(),
        seeds.count(),
        failures
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n---\n")
    );
}

#[test]
fn random_broadcasts_with_failures_and_joins_complete_every_live_peer() {
    run_seeds(0..200, false);
}

#[test]
fn random_broadcasts_with_a_coordinator_restart_complete_every_live_peer() {
    run_seeds(1000..1200, true);
}
