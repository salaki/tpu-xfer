//! [`Relay`]: bytes down chains of agents of one process, over memcpy and over tcp, the chunks a
//! node serves while it reads, a source that fails and the one that replaces it, and what a closed
//! relay leaves. A peer "of another process" is one `peer_of` makes, so that its bytes go over
//! tcp and the data server of each agent counts them.

use super::test_util::*;
use super::*;
use crate::dist::relay::{
    FailKind, Relay, RelayEvent, RelayInfo, RelayParams, RelayState, RelayWatch, Role, RootKind,
};
use crate::dist::Chunks;

const COPY: usize = 64 << 10;
const HELD: Role = Role::Root {
    root: RootKind::Held,
};
const PENDING: Role = Role::Root {
    root: RootKind::Pending,
};

fn grid(lens: &[usize]) -> Chunks {
    Chunks {
        lens: lens.iter().map(|&l| l as u64).collect(),
        content: "payload".into(),
    }
}

/// Where chunk `i` starts in the payload.
fn at(chunks: &Chunks, i: usize) -> usize {
    chunks.lens[..i].iter().sum::<u64>() as usize
}

fn part<'a>(chunks: &Chunks, bytes: &'a [u8], i: usize) -> &'a [u8] {
    let from = at(chunks, i);
    &bytes[from..from + chunks.lens[i] as usize]
}

fn params(id: &str, name: &str, role: Role, chunks: &Chunks, have: Vec<usize>) -> RelayParams {
    RelayParams {
        id: id.into(),
        peer: name.into(),
        role,
        chunks: chunks.clone(),
        have,
        deadline: T,
        stall: None,
    }
}

/// An agent, the memory its relay writes, and the relay.
struct Node {
    name: String,
    agent: Agent,
    region: Region,
    relay: Relay,
    chunks: Chunks,
}

impl Node {
    /// A relay of broadcast `id` into a region holding `bytes`, or zeros.
    fn new(id: &str, name: &str, chunks: &Chunks, role: Role, bytes: Option<&[u8]>) -> Node {
        Self::with_have(id, name, chunks, role, bytes, Vec::new())
    }

    fn with_have(
        id: &str,
        name: &str,
        chunks: &Chunks,
        role: Role,
        bytes: Option<&[u8]>,
        have: Vec<usize>,
    ) -> Node {
        let agent = small(name);
        let region = match bytes {
            Some(bytes) => agent.register_vec(bytes.to_vec()),
            None => agent.register_vec(vec![0; chunks.total() as usize]),
        };
        let dest = DescList(
            (0..chunks.count())
                .map(|i| region.desc(at(chunks, i) as u64, chunks.lens[i]))
                .collect(),
        );
        let relay = agent
            .relay(params(id, name, role, chunks, have), dest)
            .unwrap();
        Node {
            name: name.into(),
            agent,
            region,
            relay,
            chunks: chunks.clone(),
        }
    }

    /// The caller's stage: chunk `i` of `want` is written, and landed.
    fn stage(&self, want: &[u8], i: usize) {
        fill(
            &self.region,
            at(&self.chunks, i),
            part(&self.chunks, want, i),
        );
        self.relay.land(i, None).unwrap();
    }

    fn info(&self) -> RelayInfo {
        let mut all = self.agent.relays("");
        assert_eq!(all.len(), 1, "{all:?}");
        all.remove(0)
    }

    fn bytes(&self) -> Vec<u8> {
        bytes_of(&self.region)
    }
}

/// `child` reads from `holder`, as a plan would order it: `holder`'s edge to `child`, added.
fn link(holder: &Node, child: &Node, tcp: bool) {
    let grant = holder.relay.open_edge(&child.name).unwrap();
    let peer = peer_of(&child.agent, &holder.agent, tcp);
    child.relay.add_source(&holder.name, peer, grant).unwrap();
}

/// A relay's events as they come.
struct Log {
    watch: RelayWatch,
    seen: Vec<RelayEvent>,
}

impl Log {
    fn new(relay: &Relay) -> Log {
        Log {
            watch: relay.watch(),
            seen: Vec::new(),
        }
    }

    /// Reads events until `done` holds of all so far.
    async fn until(&mut self, what: &str, done: impl Fn(&[RelayEvent]) -> bool) {
        loop {
            self.seen.extend(self.watch.events());
            if done(&self.seen) {
                return;
            }
            let more = tokio::time::timeout(T, self.watch.changed()).await;
            let more = more.unwrap_or_else(|_| panic!("no {what}: {:?}", self.seen));
            assert!(more, "the relay closed before {what}: {:?}", self.seen);
        }
    }
}

fn landed(events: &[RelayEvent]) -> usize {
    let n = |e: &RelayEvent| match e {
        RelayEvent::Landed { chunks, .. } => *chunks,
        _ => 0,
    };
    events.iter().map(n).sum()
}

fn starved(events: &[RelayEvent]) -> bool {
    events
        .iter()
        .any(|e| matches!(e, RelayEvent::Starved { .. }))
}

/// The kinds of `events`, in order.
fn kinds(events: &[RelayEvent]) -> Vec<&'static str> {
    let kind = |e: &RelayEvent| match e {
        RelayEvent::Landed { .. } => "landed",
        RelayEvent::SourceFailed { .. } => "source_failed",
        RelayEvent::Starved { .. } => "starved",
        RelayEvent::Reattached { .. } => "reattached",
        RelayEvent::Complete { .. } => "complete",
        RelayEvent::Closed { .. } => "closed",
    };
    let mut kinds: Vec<_> = events.iter().map(kind).collect();
    kinds.dedup();
    kinds
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bytes_arrive_intact_down_a_chain_of_three_and_each_hop_sends_each_byte_once() {
    let shapes = [
        vec![COPY, COPY, 12345],
        vec![100_000],
        vec![1],
        vec![1, COPY, 1],
    ];
    for tcp in [false, true] {
        for lens in &shapes {
            let chunks = grid(lens);
            let total = chunks.total();
            let want = pattern(total as usize, 7);
            let root = Node::new("chain", "root", &chunks, HELD, Some(&want));
            let a = Node::new("chain", "a", &chunks, Role::Node, None);
            let b = Node::new("chain", "b", &chunks, Role::Node, None);
            link(&root, &a, tcp);
            link(&a, &b, tcp);
            let (ra, rb) = (a.relay.done().await.unwrap(), b.relay.done().await.unwrap());
            let rr = root.relay.done().await.unwrap();
            let ctx = format!("tcp {tcp}, chunks {lens:?}");
            assert!(a.bytes() == want && b.bytes() == want, "{ctx}");
            let crcs: Vec<u32> = (0..chunks.count())
                .map(|i| crc32c::crc32c(part(&chunks, &want, i)))
                .collect();
            assert_eq!(rr.chunk_crcs, crcs, "{ctx}");
            assert_eq!((&ra.chunk_crcs, &rb.chunk_crcs), (&crcs, &crcs), "{ctx}");
            assert_eq!((ra.bytes, rb.bytes, rr.bytes), (total, total, 0), "{ctx}");
            assert_eq!((rr.held_at_start, ra.held_at_start), (chunks.count(), 0));
            assert!(ra.corrupt.is_empty() && ra.repairs == 0, "{ctx}: {ra:?}");
            let [read] = &rb.sources[..] else {
                panic!("{ctx}: {rb:?}")
            };
            assert_eq!((read.peer.as_str(), read.bytes), ("a", total), "{ctx}");
            // What a node served while it was still reading is counted by the time it is done.
            let served = a.relay.done().await.unwrap().egress;
            assert_eq!(served, vec![("b".to_string(), total)], "{ctx}");
            assert_eq!(
                root.relay.done().await.unwrap().egress,
                [("a".to_string(), total)]
            );
            let sent_by = [sent(&root.agent).await, sent(&a.agent).await];
            let once = if tcp { [total, total] } else { [0, 0] };
            assert_eq!(sent_by, once, "{ctx}");
            assert_eq!(sent(&b.agent).await, 0, "{ctx}");
            for n in [&a, &b, &root] {
                n.relay.close().await;
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_report_says_when_each_phase_ran_and_what_the_checksums_cost() {
    for tcp in [false, true] {
        let chunks = grid(&[COPY, COPY, 12345]);
        let want = pattern(chunks.total() as usize, 7);
        let root = Node::new("phases", "root", &chunks, HELD, Some(&want));
        let a = Node::new("phases", "a", &chunks, Role::Node, None);
        let b = Node::new("phases", "b", &chunks, Role::Node, None);
        link(&root, &a, tcp);
        link(&a, &b, tcp);
        let (rr, ra, rb) = (
            root.relay.done().await.unwrap(),
            a.relay.done().await.unwrap(),
            b.relay.done().await.unwrap(),
        );
        let ctx = format!("tcp {tcp}");
        // A root sums the chunks it holds, and arms each as its sum is taken; a node takes sums as
        // chunks land; the last node arms nothing. A phase that did not run has no span.
        let (sum, arm) = (rr.phases.sum.unwrap(), rr.phases.arm.unwrap());
        assert!(
            rr.phases.recv.is_none() && rr.phases.crc_s > 0.0,
            "{ctx}: {rr:?}"
        );
        assert!(
            sum.first <= sum.last && sum.last <= arm.last,
            "{ctx}: {rr:?}"
        );
        assert!(
            ra.phases.sum.is_none() && ra.phases.arm.is_some(),
            "{ctx}: {ra:?}"
        );
        assert!(
            rb.phases.sum.is_none() && rb.phases.arm.is_none(),
            "{ctx}: {rb:?}"
        );
        for r in [&ra, &rb] {
            let recv = r.phases.recv.unwrap();
            assert!(
                recv.first <= recv.last && recv.last <= r.seconds,
                "{ctx}: {r:?}"
            );
        }
        if tcp {
            assert!(ra.phases.crc_s > 0.0 && rb.phases.crc_s > 0.0, "{ctx}");
        }
        let unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs_f64();
        assert!(
            (unix - rr.phases.started_unix_s).abs() < 600.0,
            "{ctx}: {rr:?}"
        );
        for n in [&a, &b, &root] {
            n.relay.close().await;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_relay_closed_after_serving_a_child_that_came_after_its_completion_reports_those_arms() {
    let chunks = grid(&[COPY, COPY, 12345]);
    let want = pattern(chunks.total() as usize, 9);
    let root = Node::new("late", "root", &chunks, HELD, Some(&want));
    let mut log = Log::new(&root.relay);
    let done = root.relay.done().await.unwrap();
    assert!(done.phases.arm.is_none(), "{done:?}");
    let a = Node::new("late", "a", &chunks, Role::Node, None);
    link(&root, &a, false);
    a.relay.done().await.unwrap();
    assert!(a.bytes() == want);
    root.relay.close().await;
    log.until("closed", |ev| kinds(ev).last() == Some(&"closed"))
        .await;
    let Some(RelayEvent::Closed { phases, .. }) = log.seen.last() else {
        panic!("{:?}", log.seen)
    };
    let arm = phases.arm.unwrap_or_else(|| panic!("no arm: {phases:?}"));
    assert!(
        arm.first >= done.seconds && arm.first <= arm.last,
        "{phases:?}"
    );
    assert_eq!(phases.sum, done.phases.sum);
    assert_eq!(phases.started_unix_s, done.phases.started_unix_s);
    a.relay.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_held_root_arms_each_chunk_once_its_own_sum_is_taken_not_after_a_longer_one_before_it() {
    // A first chunk whose sum takes far longer than the others' together.
    let mut lens = vec![64 << 20];
    lens.extend([COPY; 15]);
    let chunks = grid(&lens);
    let want = pattern(chunks.total() as usize, 12);
    let root = Node::new("order", "root", &chunks, HELD, Some(&want));
    let a = Node::new("order", "a", &chunks, Role::Node, None);
    link(&root, &a, false);
    // The chunks the root holds checked, and serves, the first time it serves any.
    let first = tokio::time::timeout(T, async {
        loop {
            let held = root.info().held;
            if !held.is_empty() {
                return held;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    });
    let first = first.await.expect("the root serves a chunk");
    assert!(!first.contains(&0), "{first:?}");
    let ra = a.relay.done().await.unwrap();
    assert!(a.bytes() == want);
    let crcs: Vec<u32> = (0..chunks.count())
        .map(|i| crc32c::crc32c(part(&chunks, &want, i)))
        .collect();
    assert_eq!(ra.chunk_crcs, crcs);
    assert_eq!(root.relay.done().await.unwrap().chunk_crcs, crcs);
    for n in [&a, &root] {
        n.relay.close().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_node_serves_the_chunks_it_has_landed_while_it_reads_and_no_child_completes_before_commit(
) {
    let chunks = grid(&[COPY; 6]);
    let want = pattern(chunks.total() as usize, 8);
    let p = Node::new("stage", "p", &chunks, PENDING, None);
    let (a, b) = (
        Node::new("stage", "a", &chunks, Role::Node, None),
        Node::new("stage", "b", &chunks, Role::Node, None),
    );
    assert_eq!(p.info().state, RelayState::Staging);
    // Chunks land out of order, and not the last.
    for i in [2, 0, 1] {
        p.stage(&want, i);
    }
    link(&p, &a, true);
    link(&a, &b, true);
    let mut at_b = Log::new(&b.relay);
    at_b.until("three chunks at b", |ev| landed(ev) >= 3).await;
    assert_eq!(a.info().state, RelayState::Reading);
    assert_eq!(p.info().state, RelayState::Staging);
    for i in 3..6 {
        p.stage(&want, i);
    }
    at_b.until("five chunks at b", |ev| landed(ev) >= 5).await;
    // The last chunk is held back, so nothing is complete, though every chunk has landed.
    let early = tokio::time::timeout(Duration::from_millis(300), b.relay.done()).await;
    assert!(early.is_err(), "b completed before the commit");
    assert_eq!(a.info().held.len(), 5);
    p.relay.commit().unwrap();
    let rb = b.relay.done().await.unwrap();
    a.relay.done().await.unwrap();
    assert!(a.bytes() == want && b.bytes() == want);
    assert_eq!(rb.bytes, chunks.total());
    assert_eq!(p.info().state, RelayState::Complete);
    // Each byte of the stage is sent once, to its one child.
    assert_eq!(sent(&p.agent).await, chunks.total());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stage_that_fails_completes_no_child_and_a_new_source_resumes_it_from_the_chunks_it_holds(
) {
    let chunks = grid(&[COPY; 6]);
    let want = pattern(chunks.total() as usize, 9);
    let p = Node::new("fail", "p", &chunks, PENDING, None);
    let a = Node::new("fail", "a", &chunks, Role::Node, None);
    for i in 0..3 {
        p.stage(&want, i);
    }
    link(&p, &a, true);
    let mut at_a = Log::new(&a.relay);
    at_a.until("three chunks", |ev| landed(ev) >= 3).await;
    p.relay.fail("the stage failed");
    at_a.until("starved", starved).await;
    let failed = at_a.seen.iter().find_map(|e| match e {
        RelayEvent::SourceFailed { from, fail, .. } => Some((from.as_str(), *fail)),
        _ => None,
    });
    assert_eq!(failed, Some(("p", FailKind::Revoked)), "{:?}", at_a.seen);
    assert!(at_a.seen.contains(&RelayEvent::Starved { missing: 3 }));
    let info = a.info();
    assert_eq!(
        (info.state, info.held),
        (RelayState::Starved, vec![0, 1, 2])
    );
    assert!(matches!(p.relay.done().await, Err(Error::PeerFailed(_))));
    let early = tokio::time::timeout(Duration::from_millis(200), a.relay.done()).await;
    assert!(early.is_err(), "a completed with no source");

    let h = Node::new("fail", "h", &chunks, HELD, Some(&want));
    link(&h, &a, true);
    let report = a.relay.done().await.unwrap();
    assert!(a.bytes() == want);
    assert_eq!(report.repairs, 1);
    at_a.until("complete", |ev| kinds(ev).last() == Some(&"complete"))
        .await;
    let order = kinds(&at_a.seen);
    assert_eq!(
        order,
        [
            "landed",
            "source_failed",
            "starved",
            "reattached",
            "landed",
            "complete"
        ]
    );
    // No window is read twice: the first source sent what landed from it, the second the rest.
    assert_eq!(sent(&p.agent).await, 3 * COPY as u64);
    assert_eq!(sent(&h.agent).await, 3 * COPY as u64);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_source_that_fails_while_another_is_live_is_replaced_with_no_window_read_twice() {
    let chunks = grid(&[COPY; 6]);
    let want = pattern(chunks.total() as usize, 10);
    let (p, h) = (
        Node::new("repair", "p", &chunks, PENDING, None),
        Node::new("repair", "h", &chunks, PENDING, None),
    );
    let a = Node::new("repair", "a", &chunks, Role::Node, None);
    for i in 0..3 {
        p.stage(&want, i);
    }
    for i in 0..5 {
        h.stage(&want, i);
    }
    link(&p, &a, true);
    let mut at_a = Log::new(&a.relay);
    at_a.until("three chunks", |ev| landed(ev) >= 3).await;
    // `h` takes the rest as it arms it, while `p` is still a source.
    link(&h, &a, true);
    at_a.until("five chunks", |ev| landed(ev) >= 5).await;
    p.relay.fail("killed");
    at_a.until("p's failure", |ev| kinds(ev).contains(&"source_failed"))
        .await;
    h.stage(&want, 5);
    h.relay.commit().unwrap();
    let report = a.relay.done().await.unwrap();
    assert!(a.bytes() == want);
    assert!(!starved(&at_a.seen), "{:?}", at_a.seen);
    assert_eq!(report.repairs, 1);
    let [rp, rh] = &report.sources[..] else {
        panic!("{report:?}")
    };
    assert!(rp.failed.is_some() && rh.failed.is_none(), "{report:?}");
    assert_eq!((rp.descs, rh.descs), (3, 3), "{report:?}");
    assert_eq!(sent(&p.agent).await, 3 * COPY as u64);
    assert_eq!(sent(&h.agent).await, 3 * COPY as u64);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_source_the_coordinator_drops_fails_with_its_reason_and_the_others_finish_the_read() {
    let chunks = grid(&[COPY; 4]);
    let want = pattern(chunks.total() as usize, 11);
    let p = Node::new("drop", "p", &chunks, PENDING, None);
    let h = Node::new("drop", "h", &chunks, PENDING, None);
    let a = Node::new("drop", "a", &chunks, Role::Node, None);
    link(&p, &a, true);
    link(&h, &a, true);
    a.relay.drop_source("p", "the coordinator says").unwrap();
    for i in 0..4 {
        h.stage(&want, i);
    }
    h.relay.commit().unwrap();
    let report = a.relay.done().await.unwrap();
    assert!(a.bytes() == want);
    let mut log = Log::new(&a.relay);
    log.until("the failure", |ev| kinds(ev).contains(&"source_failed"))
        .await;
    let failure = log.seen.iter().find_map(|e| match e {
        RelayEvent::SourceFailed {
            from, fail, why, ..
        } => Some((from, *fail, why)),
        _ => None,
    });
    let (from, fail, why) = failure.unwrap();
    assert_eq!((from.as_str(), fail), ("p", FailKind::Error));
    assert_eq!(why, "the coordinator says");
    assert_eq!(report.sources[0].failed.as_deref(), Some(why.as_str()));
    // A source that has failed is dropped already; one never added is an error.
    a.relay.drop_source("p", "again").unwrap();
    let unknown = a.relay.drop_source("nobody", "never added");
    assert!(matches!(unknown, Err(Error::Invalid(_))), "{unknown:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_chunk_that_changed_after_its_arm_names_the_source_and_is_read_again_from_another_holder()
{
    let chunks = grid(&[COPY; 4]);
    let want = pattern(chunks.total() as usize, 12);
    let r = Node::new("corrupt", "r", &chunks, HELD, Some(&want));
    r.relay.done().await.unwrap();
    let mut flipped = part(&chunks, &want, 1).to_vec();
    flipped[100] ^= 0x40;
    fill(&r.region, at(&chunks, 1), &flipped);
    let a = Node::new("corrupt", "a", &chunks, Role::Node, None);
    link(&r, &a, true);
    let mut at_a = Log::new(&a.relay);
    at_a.until("starved", starved).await;
    let failure = at_a.seen.iter().find_map(|e| match e {
        RelayEvent::SourceFailed {
            from, fail, chunk, ..
        } => Some((from, *fail, *chunk)),
        _ => None,
    });
    assert_eq!(
        failure,
        Some((&"r".to_string(), FailKind::Corrupt, Some(1)))
    );
    let held = a.info().held;
    assert!(!held.contains(&1));
    let h = Node::new("corrupt", "h", &chunks, HELD, Some(&want));
    link(&h, &a, true);
    let report = a.relay.done().await.unwrap();
    assert!(a.bytes() == want);
    assert_eq!(report.corrupt.len(), 1, "{report:?}");
    let rest: u64 = (0..4)
        .filter(|i| !held.contains(i))
        .map(|i| chunks.lens[i])
        .sum();
    assert_eq!(sent(&h.agent).await, rest);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_node_with_chunks_serves_them_before_it_has_a_source_and_reads_only_the_rest() {
    let chunks = grid(&[COPY; 4]);
    let want = pattern(chunks.total() as usize, 13);
    let root = Node::new("late", "root", &chunks, HELD, Some(&want));
    let mut half = vec![0; want.len()];
    for i in [0, 2] {
        let from = at(&chunks, i);
        half[from..from + COPY].copy_from_slice(part(&chunks, &want, i));
    }
    let a = Node::with_have("late", "a", &chunks, Role::Node, Some(&half), vec![0, 2]);
    let c = Node::new("late", "c", &chunks, Role::Node, None);
    link(&a, &c, true);
    let mut at_c = Log::new(&c.relay);
    at_c.until("two chunks at c", |ev| landed(ev) >= 2).await;
    assert_eq!(a.info().state, RelayState::Idle);
    link(&root, &a, true);
    let report = a.relay.done().await.unwrap();
    c.relay.done().await.unwrap();
    assert!(a.bytes() == want && c.bytes() == want);
    assert_eq!((report.held_at_start, report.bytes), (2, 2 * COPY as u64));
    assert_eq!(sent(&root.agent).await, 2 * COPY as u64);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_relay_goes_through_its_states_in_order_and_refuses_what_its_state_does_not_allow() {
    let chunks = grid(&[COPY; 3]);
    let want = pattern(chunks.total() as usize, 14);
    let p = Node::new("states", "p", &chunks, PENDING, None);
    let a = Node::new("states", "a", &chunks, Role::Node, None);
    let mut at_a = Log::new(&a.relay);
    assert_eq!(a.info().state, RelayState::Idle);
    let invalid = |r: Result<()>| assert!(matches!(r, Err(Error::Invalid(_))), "{r:?}");
    invalid(a.relay.land(0, None));
    invalid(a.relay.commit());
    // A commit with no chunk landed names the first, and arms nothing.
    let early = p.relay.commit();
    assert!(
        matches!(&early, Err(Error::Invalid(m)) if m.contains("chunk 0")),
        "{early:?}"
    );
    let grant = p.relay.open_edge("a").unwrap();
    invalid(p.relay.open_edge("a").map(drop));
    let peer = peer_of(&a.agent, &p.agent, true);
    a.relay
        .add_source("p", peer.clone(), grant.clone())
        .unwrap();
    assert_eq!(a.info().state, RelayState::Reading);
    assert_eq!(a.info().sources, ["p"]);
    assert_eq!(p.info().edges, ["a"]);
    invalid(a.relay.add_source("p", peer.clone(), grant));
    invalid(
        p.relay
            .add_source("x", peer, p.relay.open_edge("x").unwrap()),
    );
    p.stage(&want, 0);
    invalid(p.relay.land(0, None));
    invalid(p.relay.land(3, None));
    // The last chunk landed, another not: the commit still refuses, naming the one missing.
    p.stage(&want, 2);
    let early = p.relay.commit();
    assert!(
        matches!(&early, Err(Error::Invalid(m)) if m.contains("chunk 1")),
        "{early:?}"
    );
    assert_eq!(p.info().state, RelayState::Staging);
    p.stage(&want, 1);
    p.relay.commit().unwrap();
    invalid(p.relay.commit());
    assert_eq!(p.info().state, RelayState::Complete);
    a.relay.done().await.unwrap();
    assert_eq!(a.info().state, RelayState::Complete);
    assert!(a.info().sources.is_empty());
    let another = p.relay.open_edge("a2").unwrap();
    let peer = peer_of(&a.agent, &p.agent, true);
    invalid(a.relay.add_source("p2", peer, another));
    a.relay.close().await;
    // A second close, one at once with another, and one after the deadline are no-ops.
    tokio::join!(a.relay.close(), a.relay.close());
    a.relay.close().await;
    assert_eq!(a.info_closed(), 0);
    at_a.until("closed", |ev| kinds(ev).last() == Some(&"closed"))
        .await;
    assert_eq!(kinds(&at_a.seen), ["landed", "complete", "closed"]);
    invalid(a.relay.open_edge("z").map(drop));
    assert!(
        a.relay.done().await.is_ok(),
        "done keeps its report once closed"
    );
    // A watch of a closed relay ends once its events are read.
    assert!(!at_a.watch.changed().await);
}

impl Node {
    /// The relays this node's agent has open: none, once closed.
    fn info_closed(&self) -> usize {
        self.agent.relays("").len()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_agent_surveys_its_relays_by_id_prefix_and_refuses_an_id_it_has() {
    let chunks = grid(&[COPY; 2]);
    let agent = small("survey");
    let region = agent.register_vec(vec![0; chunks.total() as usize]);
    let dest = || {
        DescList(
            (0..2)
                .map(|i| region.desc((i * COPY) as u64, COPY as u64))
                .collect(),
        )
    };
    let relay = |id: &str| agent.relay(params(id, "me", Role::Node, &chunks, vec![]), dest());
    let (x1, x2, y) = (
        relay("x/1").unwrap(),
        relay("x/2").unwrap(),
        relay("y/1").unwrap(),
    );
    let ids =
        |prefix: &str| -> Vec<String> { agent.relays(prefix).into_iter().map(|i| i.id).collect() };
    assert_eq!(ids("x/"), ["x/1", "x/2"]);
    assert_eq!(ids(""), ["x/1", "x/2", "y/1"]);
    assert_eq!(ids("z"), Vec::<String>::new());
    assert!(matches!(relay("x/1"), Err(Error::Invalid(_))));
    // An id is free again once its relay is closed.
    x1.close().await;
    assert_eq!(ids("x/"), ["x/2"]);
    relay("x/1").unwrap().close().await;
    for r in [x2, y] {
        r.close().await;
    }
    assert!(ids("").is_empty());
    // Destinations that are not cut as the chunks are, and chunk sets that are not sets.
    let short = DescList(vec![region.desc(0, COPY as u64)]);
    let r = agent.relay(params("bad", "me", Role::Node, &chunks, vec![]), short);
    assert!(matches!(r, Err(Error::Invalid(_))));
    let r = agent.relay(params("bad", "me", Role::Node, &chunks, vec![1, 0]), dest());
    assert!(matches!(r, Err(Error::Invalid(_))));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_relay_closes_itself_at_its_deadline_and_close_revokes_the_grants_it_made() {
    let chunks = grid(&[COPY; 2]);
    let want = pattern(chunks.total() as usize, 15);
    let agent = small("deadline");
    let region = agent.register_vec(vec![0; want.len()]);
    let dest = DescList(
        (0..2)
            .map(|i| region.desc((i * COPY) as u64, COPY as u64))
            .collect(),
    );
    let mut p = params("deadline", "me", PENDING, &chunks, vec![]);
    p.deadline = Duration::from_millis(400);
    let relay = agent.relay(p, dest).unwrap();
    let grant = relay.open_edge("child").unwrap();
    let mut log = Log::new(&relay);
    let ended = relay.done().await;
    assert!(matches!(ended, Err(Error::Cancelled)), "{ended:?}");
    log.until("closed", |ev| kinds(ev).last() == Some(&"closed"))
        .await;
    let closed = log.seen.last();
    assert!(
        matches!(closed, Some(RelayEvent::Closed { why, .. }) if why == "deadline"),
        "{closed:?}"
    );
    assert!(agent.relays("").is_empty());
    // The grant was revoked: a read of it is refused.
    let reader = small("reader");
    let into = reader.register_vec(vec![0; want.len()]);
    let peer = peer_of(&reader, &agent, true);
    let read = reader.request(
        Side::Remote(peer, grant),
        Side::Local(into.descs()),
        ReqOpts::new(Duration::from_secs(5)),
    );
    let got = read.unwrap().post().unwrap().done().await;
    assert!(got.is_err(), "{got:?}");
    relay.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn closing_an_edge_ends_that_child_alone() {
    let chunks = grid(&[COPY; 3]);
    let want = pattern(chunks.total() as usize, 16);
    let p = Node::new("edge", "p", &chunks, PENDING, None);
    let (c1, c2) = (
        Node::new("edge", "c1", &chunks, Role::Node, None),
        Node::new("edge", "c2", &chunks, Role::Node, None),
    );
    link(&p, &c1, true);
    link(&p, &c2, true);
    assert_eq!(p.info().edges, ["c1", "c2"]);
    p.stage(&want, 0);
    let mut at_c1 = Log::new(&c1.relay);
    at_c1.until("a chunk", |ev| landed(ev) >= 1).await;
    p.relay.close_edge("c1");
    p.relay.close_edge("nobody");
    assert_eq!(p.info().edges, ["c2"]);
    p.stage(&want, 1);
    p.stage(&want, 2);
    p.relay.commit().unwrap();
    c2.relay.done().await.unwrap();
    assert!(c2.bytes() == want);
    at_c1.until("c1 starved", starved).await;
    assert_eq!(c1.info().state, RelayState::Starved);
}
