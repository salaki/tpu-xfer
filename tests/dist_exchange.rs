//! Scatter and many-to-many exchange between real agents: each test states which node holds
//! which bytes, who pulls what, and what each node ends up with. The schedule tests need no
//! agent. The in-process tests read by memory copy; the process tests run the same exchange and
//! scatter over tcp between several OS processes, each the test binary run again for the ignored
//! test [`node_process`], which trade their fields through files in a directory all know.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tpu_xfer::dist::exchange::{Exchange, ExchangeReport, PairReport};
use tpu_xfer::{
    Agent, AgentConfig, Desc, DescList, Error, ExposeOpts, Grant, HostKind, Peer, Region, ReqOpts,
    Side, Status, Sum,
};

const T: Duration = Duration::from_secs(30);
/// The bytes of one part: not a multiple of a page, so that no part ends where a chunk does.
const PART: usize = (1 << 20) + 4093;

fn pattern(n: usize, seed: u64) -> Vec<u8> {
    let mut rng = fastrand::Rng::with_seed(seed);
    (0..n).map(|_| rng.u8(..)).collect()
}

fn crc(bytes: &[u8]) -> Sum {
    Sum::Crc32c(crc32c::crc32c(bytes))
}

fn listening(name: &str, max_posted: Option<usize>) -> Agent {
    // An agent is made within a runtime.
    let _in = rt().enter();
    let mut cfg = AgentConfig {
        listen: Some("127.0.0.1:0".into()),
        threads_per_node: 2,
        ..AgentConfig::default()
    };
    if let Some(max) = max_posted {
        cfg.max_posted = max;
    }
    Agent::new(name, cfg).unwrap()
}

/// `buf` registered with `agent`; the caller reads `buf` only while no request writes it.
fn register(agent: &Agent, buf: &mut [u8]) -> Region {
    let (ptr, len) = (buf.as_mut_ptr(), buf.len() as u64);
    // SAFETY: `buf` outlives the region in every caller, which reads it only between requests.
    unsafe { agent.register_host(ptr, len, HostKind::Pageable, Box::new(())) }.unwrap()
}

/// The runtime every agent of the tests runs its tasks on, and that the tests wait on.
fn rt() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| tokio::runtime::Runtime::new().unwrap())
}

fn invalid<T: std::fmt::Debug>(r: Result<T, Error>) {
    assert!(matches!(r, Err(Error::Invalid(_))), "{r:?}");
}

// ---- the schedule

const SIZES: [usize; 5] = [1, 2, 3, 8, 16];

#[test]
fn a_node_pulls_from_each_other_node_once_and_never_from_itself() {
    for n in SIZES {
        for me in 0..n {
            let order = Exchange::schedule(n, me);
            assert_eq!(order.len(), n - 1, "n {n} me {me}");
            let set: BTreeSet<usize> = order.iter().copied().collect();
            let others: BTreeSet<usize> = (0..n).filter(|&k| k != me).collect();
            assert_eq!(set, others, "n {n} me {me}: {order:?}");
        }
    }
}

#[test]
fn every_pair_of_nodes_is_pulled_exactly_once_across_the_nodes() {
    for n in SIZES {
        let mut pairs = BTreeMap::new();
        for puller in 0..n {
            for (round, source) in Exchange::schedule(n, puller).into_iter().enumerate() {
                assert!(pairs.insert((puller, source), round).is_none());
            }
        }
        assert_eq!(pairs.len(), n * (n - 1), "n {n}");
    }
}

#[test]
fn in_each_round_every_node_serves_and_pulls_one_part() {
    for n in SIZES {
        let schedules: Vec<Vec<usize>> = (0..n).map(|me| Exchange::schedule(n, me)).collect();
        for round in 0..n - 1 {
            let sources: BTreeSet<usize> = schedules.iter().map(|s| s[round]).collect();
            assert_eq!(sources.len(), n, "n {n} round {round}: a hot source");
        }
    }
}

#[test]
fn with_a_bound_of_c_each_node_serves_c_readers_in_each_window_of_c_rounds() {
    for n in SIZES {
        for c in 1..=n.max(2) - 1 {
            let schedules: Vec<Vec<usize>> = (0..n).map(|me| Exchange::schedule(n, me)).collect();
            for window in (0..n - 1).step_by(c) {
                let rounds = window..(window + c).min(n - 1);
                let mut readers = vec![0usize; n];
                for s in &schedules {
                    for r in rounds.clone() {
                        readers[s[r]] += 1;
                    }
                }
                assert!(
                    readers.iter().all(|&k| k == rounds.len()),
                    "n {n} c {c} rounds {rounds:?}: {readers:?}"
                );
            }
        }
    }
}

#[test]
fn the_schedule_is_the_rotation_from_the_next_node_and_the_same_on_every_call() {
    for n in SIZES {
        for me in 0..n {
            let rotation: Vec<usize> = (1..n).map(|k| (me + k) % n).collect();
            assert_eq!(Exchange::schedule(n, me), rotation);
            assert_eq!(Exchange::schedule(n, me), Exchange::schedule(n, me));
        }
    }
}

// ---- nodes in one process

/// The bytes node `from` holds for node `to`.
fn expected(from: usize, to: usize) -> Vec<u8> {
    pattern(PART, 1 + (from * 64 + to) as u64)
}

/// An agent holding a part for each node, and room for a part from each node.
struct Node {
    // The agent and the regions go before the buffers they register.
    agent: Agent,
    out_region: Region,
    in_region: Region,
    out: Vec<u8>,
    inb: Vec<u8>,
}

impl Node {
    fn new(me: usize, n: usize, max_posted: Option<usize>) -> Node {
        let agent = listening(&format!("node{me}"), max_posted);
        let mut out = vec![0u8; n * PART];
        for to in (0..n).filter(|&to| to != me) {
            out[to * PART..(to + 1) * PART].copy_from_slice(&expected(me, to));
        }
        let mut inb = vec![0u8; n * PART];
        Node {
            out_region: register(&agent, &mut out),
            in_region: register(&agent, &mut inb),
            agent,
            out,
            inb,
        }
    }

    /// The part for `to`, with the sum of its bytes.
    fn part(&self, to: usize) -> DescList {
        let bytes = &self.out[to * PART..(to + 1) * PART];
        DescList(vec![Desc {
            sum: Some(crc(bytes)),
            ..self.out_region.desc((to * PART) as u64, PART as u64)
        }])
    }

    fn slot(&self, from: usize) -> DescList {
        DescList(vec![self.in_region.desc((from * PART) as u64, PART as u64)])
    }

    fn received(&self, from: usize) -> &[u8] {
        &self.inb[from * PART..(from + 1) * PART]
    }

    fn peer_of(&self, other: &Node) -> Peer {
        self.agent.load_remote(&other.agent.local_meta()).unwrap()
    }
}

struct Group {
    nodes: Vec<Node>,
    exchanges: Vec<Exchange>,
    /// `grants[from][to]`: what node `from` offered node `to`.
    grants: Vec<Vec<Option<Grant>>>,
}

impl Group {
    /// `n` nodes that offer each other their parts, with `concurrency`, without pulling yet.
    fn offered(n: usize, concurrency: usize, max_posted: Option<usize>) -> Group {
        let nodes: Vec<Node> = (0..n).map(|me| Node::new(me, n, max_posted)).collect();
        let exchanges: Vec<Exchange> = (0..n)
            .map(|me| nodes[me].agent.exchange("x", me, n, concurrency).unwrap())
            .collect();
        let grants = (0..n)
            .map(|from| {
                (0..n)
                    .map(|to| {
                        (to != from).then(|| {
                            let opts = ExposeOpts::read(T);
                            exchanges[from]
                                .offer(to, &nodes[from].part(to), opts)
                                .unwrap()
                        })
                    })
                    .collect()
            })
            .collect();
        Group {
            nodes,
            exchanges,
            grants,
        }
    }

    /// Node `to` pulls node `from`'s part.
    fn pull(&self, to: usize, from: usize) {
        let peer = self.nodes[to].peer_of(&self.nodes[from]);
        let grant = self.grants[from][to].clone().unwrap();
        let into = self.nodes[to].slot(from);
        self.exchanges[to].pull(from, peer, grant, into).unwrap();
    }

    fn pull_all(&self) {
        let n = self.nodes.len();
        for to in 0..n {
            for from in (0..n).filter(|&from| from != to) {
                self.pull(to, from);
            }
        }
    }

    fn run_all(&self) -> Vec<ExchangeReport> {
        let runs = self.exchanges.iter().map(|e| e.run());
        rt().block_on(futures::future::join_all(runs))
            .into_iter()
            .map(Result::unwrap)
            .collect()
    }
}

fn by_peer(report: &ExchangeReport) -> BTreeMap<usize, &PairReport> {
    report.pairs.iter().map(|p| (p.peer, p)).collect()
}

#[test]
fn every_node_gets_the_part_meant_for_it_from_every_other_node_byte_for_byte() {
    for (n, concurrency) in [(2, 1), (3, 2), (5, 2), (8, 3)] {
        let group = Group::offered(n, concurrency, None);
        group.pull_all();
        let reports = group.run_all();
        for (to, report) in reports.iter().enumerate() {
            let pairs = by_peer(report);
            let others: BTreeSet<usize> = (0..n).filter(|&k| k != to).collect();
            assert_eq!(pairs.keys().copied().collect::<BTreeSet<_>>(), others);
            assert_eq!(report.pairs.len(), n - 1);
            for (&from, pair) in &pairs {
                assert_eq!(pair.error, None, "n {n}: {from} to {to}");
                assert_eq!(pair.bytes, PART as u64);
                assert!(pair.seconds >= 0.0);
                assert!(
                    group.nodes[to].received(from) == expected(from, to),
                    "n {n}: {from} to {to}"
                );
            }
        }
    }
}

#[test]
fn a_report_lists_the_pulls_in_the_order_they_were_registered() {
    let group = Group::offered(4, 2, None);
    for from in [3, 1, 2] {
        group.pull(0, from);
    }
    let report = rt().block_on(group.exchanges[0].run()).unwrap();
    let order: Vec<usize> = report.pairs.iter().map(|p| p.peer).collect();
    assert_eq!(order, [3, 1, 2]);
}

#[test]
fn a_part_whose_sum_is_wrong_fails_its_own_pair_and_no_other() {
    let n = 3;
    let mut group = Group::offered(n, 2, None);
    // Node 1 offers node 0 a part under a sum its bytes do not have.
    let wrong = DescList(vec![Desc {
        sum: Some(Sum::Crc32c(0xdead_beef)),
        ..group.nodes[1].part(0).0[0]
    }]);
    let grant = group.exchanges[1]
        .offer(0, &wrong, ExposeOpts::read(T))
        .unwrap();
    group.grants[1][0] = Some(grant);
    group.pull_all();
    let reports = group.run_all();
    let pairs = by_peer(&reports[0]);
    assert!(pairs[&1].error.is_some(), "{:?}", pairs[&1]);
    assert_eq!(pairs[&2].error, None);
    assert!(group.nodes[0].received(2) == expected(2, 0));
    for to in [1, 2] {
        assert!(by_peer(&reports[to]).values().all(|p| p.error.is_none()));
    }
}

#[test]
fn a_failed_pair_is_run_again_by_offering_and_pulling_it_again() {
    let group = Group::offered(2, 1, None);
    // The first offer is revoked before node 0 pulls it.
    assert!(group.nodes[1]
        .agent
        .revoke(group.grants[1][0].as_ref().unwrap()));
    group.pull(0, 1);
    let report = rt().block_on(group.exchanges[0].run()).unwrap();
    assert!(report.pairs[0].error.is_some());
    assert_eq!(report.pairs[0].bytes, 0);

    let fresh = group.exchanges[1]
        .offer(0, &group.nodes[1].part(0), ExposeOpts::read(T))
        .unwrap();
    let peer = group.nodes[0].peer_of(&group.nodes[1]);
    let into = group.nodes[0].slot(1);
    group.exchanges[0].pull(1, peer, fresh, into).unwrap();
    let report = rt().block_on(group.exchanges[0].run()).unwrap();
    assert_eq!(report.pairs[0].error, None);
    assert!(group.nodes[0].received(1) == expected(1, 0));
}

#[test]
fn an_exchange_refuses_what_is_not_a_node_or_not_a_bound() {
    let agent = listening("solo", None);
    invalid(agent.exchange("x", 2, 2, 1));
    invalid(agent.exchange("x", 0, 1, 1));
    invalid(agent.exchange("x", 0, 2, 0));
    let group = Group::offered(3, 1, None);
    let ex = &group.exchanges[0];
    let descs = group.nodes[0].part(1);
    invalid(ex.offer(0, &descs, ExposeOpts::read(T)));
    invalid(ex.offer(3, &descs, ExposeOpts::read(T)));
    let peer = group.nodes[0].peer_of(&group.nodes[1]);
    let grant = group.grants[1][0].clone().unwrap();
    invalid(ex.pull(0, peer.clone(), grant.clone(), group.nodes[0].slot(1)));
    invalid(ex.pull(3, peer.clone(), grant.clone(), group.nodes[0].slot(1)));
    ex.pull(1, peer.clone(), grant.clone(), group.nodes[0].slot(1))
        .unwrap();
    invalid(ex.pull(1, peer, grant, group.nodes[0].slot(1)));
}

/// A pull that waits for a part its holder has not landed (a pending grant): `from`'s offer to
/// `to` made pending, which `landed` arms.
fn pending_offers(group: &Group, to: usize, from: &[usize]) -> Vec<Grant> {
    from.iter()
        .map(|&f| {
            let mut opts = ExposeOpts::read(T);
            opts.pending = true;
            group.exchanges[f]
                .offer(to, &group.nodes[f].part(to), opts)
                .unwrap()
        })
        .collect()
}

/// Node 0 of `n` pulls from every other, whose parts are pending until 300 ms in, with `max`
/// requests posted at most: the pairs' reports.
fn pull_waiting_parts(n: usize, concurrency: usize, max: usize) -> ExchangeReport {
    let group = Group::offered(n, concurrency, Some(max));
    let sources: Vec<usize> = (1..n).collect();
    let grants = pending_offers(&group, 0, &sources);
    for (&from, grant) in sources.iter().zip(&grants) {
        let peer = group.nodes[0].peer_of(&group.nodes[from]);
        let into = group.nodes[0].slot(from);
        group.exchanges[0]
            .pull(from, peer, grant.clone(), into)
            .unwrap();
    }
    let land = async {
        tokio::time::sleep(Duration::from_millis(300)).await;
        for (&from, grant) in sources.iter().zip(&grants) {
            group.nodes[from].agent.landed(grant, &[0]).unwrap();
        }
    };
    let (report, ()) = rt().block_on(async { tokio::join!(group.exchanges[0].run(), land) });
    report.unwrap()
}

#[test]
fn no_more_pulls_than_the_bound_are_in_flight() {
    // The puller admits two posted requests: a third pull posted while two wait is refused.
    let report = pull_waiting_parts(5, 2, 2);
    assert!(report.pairs.iter().all(|p| p.error.is_none()), "{report:?}");
    let report = pull_waiting_parts(5, 4, 2);
    let failed: Vec<usize> = (report.pairs.iter())
        .filter(|p| p.error.as_deref().is_some_and(|e| e.contains("too many")))
        .map(|p| p.peer)
        .collect();
    assert_eq!(failed, [3, 4], "{report:?}");
}

#[test]
fn a_grant_revoked_while_its_pull_is_in_flight_fails_that_pair_alone() {
    let group = Group::offered(3, 2, None);
    let grants = pending_offers(&group, 0, &[1]);
    let peer = group.nodes[0].peer_of(&group.nodes[1]);
    group.exchanges[0]
        .pull(1, peer, grants[0].clone(), group.nodes[0].slot(1))
        .unwrap();
    group.pull(0, 2);
    let revoke = async {
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(group.nodes[1].agent.revoke(&grants[0]));
    };
    let started = Instant::now();
    let (report, ()) = rt().block_on(async { tokio::join!(group.exchanges[0].run(), revoke) });
    let report = report.unwrap();
    let pairs = by_peer(&report);
    assert!(started.elapsed() < Duration::from_secs(10));
    assert!(pairs[&1].error.as_deref().unwrap().contains("refused"));
    assert_eq!(pairs[&2].error, None);
    assert!(group.nodes[0].received(2) == expected(2, 0));
}

// ---- scatter

const L: usize = 1 << 20;
const NAMES: [&str; 4] = ["p0", "p1", "p2", "p3"];

/// The four parts of a source of `8 * L` bytes: one block, two blocks apart, sixty-four strided
/// blocks, and one block; each plain block with its sum.
fn parts_of(region: &Region, bytes: &[u8]) -> Vec<(&'static str, DescList)> {
    let block = |at: usize, len: usize| Desc {
        sum: Some(crc(&bytes[at..at + len])),
        ..region.desc(at as u64, len as u64)
    };
    let strided = region.desc_strided(5 * L as u64, 1024, 4096, 64);
    vec![
        (NAMES[0], DescList(vec![block(0, L)])),
        (
            NAMES[1],
            DescList(vec![block(L, L / 2), block(3 * L, L / 2)]),
        ),
        (NAMES[2], DescList(vec![strided])),
        (NAMES[3], DescList(vec![block(7 * L, L)])),
    ]
}

/// What part `i` of [`parts_of`] holds.
fn part_bytes(i: usize, bytes: &[u8]) -> Vec<u8> {
    match i {
        0 => bytes[..L].to_vec(),
        1 => [&bytes[L..L + L / 2], &bytes[3 * L..3 * L + L / 2]].concat(),
        2 => (0..64)
            .flat_map(|k| bytes[5 * L + k * 4096..5 * L + k * 4096 + 1024].to_vec())
            .collect(),
        _ => bytes[7 * L..].to_vec(),
    }
}

fn source_bytes() -> Vec<u8> {
    pattern(8 * L, 77)
}

/// Reads `grant`, a part of `source`'s, into the start of `dst` as peer agent `reader` does.
fn read_part(reader: &Agent, source: &Agent, grant: &Grant, dst: &Region) -> tpu_xfer::Posted {
    let peer = reader.load_remote(&source.local_meta()).unwrap();
    let side = Side::Remote(peer, grant.clone());
    let into = DescList(vec![dst.desc(0, grant.bytes())]);
    let req = reader.request(side, Side::Local(into), ReqOpts::new(T));
    req.unwrap().post().unwrap()
}

#[test]
fn each_peer_pulls_its_own_part_of_one_source_byte_for_byte() {
    let source = listening("source", None);
    let mut bytes = source_bytes();
    let region = register(&source, &mut bytes);
    let offer = source
        .scatter(
            "s",
            &parts_of(&region, &source_bytes()),
            ExposeOpts::read(T),
        )
        .unwrap();
    let names: Vec<&str> = offer.grants().iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, NAMES);
    rt().block_on(async {
        for (i, (name, grant)) in offer.grants().iter().enumerate() {
            let reader = listening(name, None);
            let want = part_bytes(i, &source_bytes());
            let mut got = vec![0u8; want.len()];
            let dst = register(&reader, &mut got);
            let report = read_part(&reader, &source, grant, &dst)
                .done()
                .await
                .unwrap();
            assert_eq!(report.bytes, want.len() as u64);
            assert!(got == want, "part {name}");
        }
    });
}

#[test]
fn a_part_is_read_once_by_default_and_a_second_read_is_refused() {
    let source = listening("source", None);
    let mut bytes = source_bytes();
    let region = register(&source, &mut bytes);
    let offer = source
        .scatter(
            "s",
            &parts_of(&region, &source_bytes()),
            ExposeOpts::read(T),
        )
        .unwrap();
    let reader = listening("reader", None);
    let mut got = vec![0u8; L];
    let dst = register(&reader, &mut got);
    let grant = &offer.grants()[0].1;
    rt().block_on(async {
        read_part(&reader, &source, grant, &dst)
            .done()
            .await
            .unwrap();
        let second = read_part(&reader, &source, grant, &dst).done().await;
        assert!(matches!(second, Err(Error::Revoked)), "{second:?}");
    });
}

#[test]
fn parts_that_share_a_byte_are_refused_and_parts_that_interleave_are_not() {
    let source = listening("source", None);
    let mut bytes = vec![0u8; 1 << 16];
    let region = register(&source, &mut bytes);
    let strided = DescList(vec![region.desc_strided(0, 16, 64, 4)]);
    let at = |offset| DescList(vec![region.desc(offset, 16)]);
    let opts = || ExposeOpts::read(T);
    let interleaved = [("a", strided.clone()), ("b", at(16))];
    source.scatter("s", &interleaved, opts()).unwrap();
    invalid(source.scatter("s", &[("a", strided.clone()), ("b", at(8))], opts()));
    invalid(source.scatter("s", &[("a", at(0)), ("b", at(15))], opts()));
    invalid(source.scatter("s", &[("a", at(0)), ("a", at(32))], opts()));
    invalid(source.scatter("s", &[], opts()));
}

#[test]
fn a_revoked_offer_is_refused_to_every_peer_and_revoking_twice_is_harmless() {
    let source = listening("source", None);
    let mut bytes = source_bytes();
    let region = register(&source, &mut bytes);
    let offer = source
        .scatter(
            "s",
            &parts_of(&region, &source_bytes()),
            ExposeOpts::read(T),
        )
        .unwrap();
    offer.revoke();
    offer.revoke();
    let reader = listening("reader", None);
    let mut got = vec![0u8; L];
    let dst = register(&reader, &mut got);
    rt().block_on(async {
        for (_, grant) in offer.grants() {
            let done = read_part(&reader, &source, grant, &dst).done().await;
            assert!(matches!(done, Err(Error::Revoked)), "{done:?}");
        }
    });
}

fn pending() -> ExposeOpts {
    let mut opts = ExposeOpts::read(T);
    opts.pending = true;
    opts
}

#[test]
fn a_revoke_while_a_peer_waits_for_its_part_ends_that_read_at_once() {
    let source = listening("source", None);
    let mut bytes = source_bytes();
    let region = register(&source, &mut bytes);
    let offer = source
        .scatter("s", &parts_of(&region, &source_bytes()), pending())
        .unwrap();
    let reader = listening("reader", None);
    let mut got = vec![0u8; L];
    let dst = register(&reader, &mut got);
    rt().block_on(async {
        let posted = read_part(&reader, &source, &offer.grants()[0].1, &dst);
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(matches!(posted.status(), Status::InProgress { .. }));
        let started = Instant::now();
        offer.revoke();
        let done = posted.done().await;
        assert!(matches!(done, Err(Error::Revoked)), "{done:?}");
        assert!(started.elapsed() < Duration::from_secs(10));
    });
}

#[test]
fn a_withdrawn_offer_is_not_read_until_its_parts_are_landed_again() {
    let source = listening("source", None);
    let mut bytes = source_bytes();
    let region = register(&source, &mut bytes);
    let offer = source
        .scatter("s", &parts_of(&region, &source_bytes()), pending())
        .unwrap();
    for (_, grant) in offer.grants() {
        source.landed(grant, &[0]).unwrap();
    }
    let reader = listening("reader", None);
    let mut got = vec![0u8; L];
    let dst = register(&reader, &mut got);
    rt().block_on(async {
        offer.withdraw().await;
        let posted = read_part(&reader, &source, &offer.grants()[0].1, &dst);
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(matches!(posted.status(), Status::InProgress { .. }));
        source.landed(&offer.grants()[0].1, &[0]).unwrap();
        posted.done().await.unwrap();
    });
    assert!(got == part_bytes(0, &source_bytes()));
}

// ---- nodes in several processes

const DIR: &str = "TPU_XFER_TEST_DIR";
const ROLE: &str = "TPU_XFER_TEST_ROLE";
const INDEX: &str = "TPU_XFER_TEST_INDEX";
const COUNT: &str = "TPU_XFER_TEST_COUNT";
const DEAD: &str = "TPU_XFER_TEST_DEAD";

/// What a node gives the others.
#[derive(Serialize, Deserialize)]
struct Fields {
    meta: String,
    /// For an exchange: the grant for each node by index (none for itself).
    grants: Vec<Option<Grant>>,
}

/// Writes `body` to `dir/name` whole, so that a reader never sees part of it.
fn publish(dir: &Path, name: &str, body: &str) {
    let path = dir.join(name);
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, body).unwrap();
    std::fs::rename(tmp, path).unwrap();
}

/// The text of `dir/name` once it exists; fails if a child exits with an error meanwhile.
fn wait_for(dir: &Path, name: &str, children: &mut [Child]) -> String {
    let deadline = Instant::now() + T;
    loop {
        if let Ok(text) = std::fs::read_to_string(dir.join(name)) {
            return text;
        }
        assert!(Instant::now() < deadline, "{name} never appeared");
        for child in children.iter_mut() {
            if let Some(status) = child.try_wait().unwrap() {
                assert!(status.success(), "a node failed: {status}");
            }
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn threads() -> usize {
    std::fs::read_dir("/proc/self/task").unwrap().count()
}

/// Waits until the process has no more threads than `base`, for at most the test's bound.
fn assert_threads_back_to(base: usize) {
    let deadline = Instant::now() + T;
    while threads() > base {
        assert!(
            Instant::now() < deadline,
            "{} threads, {base} before the agent",
            threads()
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn spawn_nodes(dir: &Path, role: &str, n: usize, dead: Option<usize>) -> Vec<Child> {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    (1..n)
        .map(|index| {
            let mut cmd = Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", "node_process", "--ignored", "--nocapture"])
                .env(DIR, dir)
                .env(ROLE, role)
                .env(INDEX, index.to_string())
                .env(COUNT, n.to_string())
                .stdout(Stdio::null());
            if let Some(dead) = dead {
                cmd.env(DEAD, dead.to_string());
            }
            cmd.spawn().unwrap()
        })
        .collect()
}

fn finish(children: Vec<Child>) {
    let deadline = Instant::now() + T;
    for (i, mut child) in children.into_iter().enumerate() {
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                assert!(status.success(), "node {} failed: {status}", i + 1);
                break;
            }
            assert!(Instant::now() < deadline, "node {} is still running", i + 1);
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

/// Node `me` of an exchange among `n` processes, `dead` of which exits once it has offered:
/// checks its own report and bytes, and keeps serving until every live node has finished.
fn exchange_node(dir: &Path, me: usize, n: usize, dead: Option<usize>, children: &mut [Child]) {
    rt();
    let base = threads();
    {
        let mut out = vec![0u8; n * PART];
        for to in (0..n).filter(|&to| to != me) {
            out[to * PART..(to + 1) * PART].copy_from_slice(&expected(me, to));
        }
        let mut inb = vec![0u8; n * PART];
        let agent = listening(&format!("node{me}"), None);
        let (out_region, in_region) = (register(&agent, &mut out), register(&agent, &mut inb));
        let ex = agent.exchange("x", me, n, 2).unwrap();
        let grants = (0..n)
            .map(|to| {
                (to != me).then(|| {
                    let bytes = &out[to * PART..(to + 1) * PART];
                    let descs = DescList(vec![Desc {
                        sum: Some(crc(bytes)),
                        ..out_region.desc((to * PART) as u64, PART as u64)
                    }]);
                    ex.offer(to, &descs, ExposeOpts::read(T)).unwrap()
                })
            })
            .collect();
        let fields = Fields {
            meta: String::from_utf8(agent.local_meta()).unwrap(),
            grants,
        };
        publish(
            dir,
            &format!("fields{me}"),
            &serde_json::to_string(&fields).unwrap(),
        );
        if dead == Some(me) {
            // Gone with its grants out and no one served.
            std::process::exit(0);
        }
        for from in (0..n).filter(|&from| from != me) {
            let text = wait_for(dir, &format!("fields{from}"), children);
            let theirs: Fields = serde_json::from_str(&text).unwrap();
            let peer = agent.load_remote(theirs.meta.as_bytes()).unwrap();
            let grant = theirs.grants[me].clone().unwrap();
            let into = DescList(vec![in_region.desc((from * PART) as u64, PART as u64)]);
            ex.pull(from, peer, grant, into).unwrap();
        }
        let report = rt().block_on(ex.run()).unwrap();
        assert_eq!(report.pairs.len(), n - 1);
        for pair in &report.pairs {
            if dead == Some(pair.peer) {
                assert!(pair.error.is_some(), "a pull from the dead node: {pair:?}");
                assert_eq!(pair.bytes, 0);
            } else {
                assert_eq!(pair.error, None);
                assert_eq!(pair.bytes, PART as u64);
                let got = &inb[pair.peer * PART..(pair.peer + 1) * PART];
                assert!(got == expected(pair.peer, me), "from {}", pair.peer);
            }
        }
        publish(dir, &format!("done{me}"), "");
        for other in (0..n).filter(|&k| k != me && dead != Some(k)) {
            wait_for(dir, &format!("done{other}"), children);
        }
        drop(ex);
    }
    if me != 0 {
        assert_threads_back_to(base);
    }
}

#[test]
fn four_processes_exchange_their_parts_over_tcp() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("xfer-exchange-4");
    let mut children = spawn_nodes(&dir, "exchange", 4, None);
    exchange_node(&dir, 0, 4, None, &mut children);
    finish(children);
}

#[test]
fn a_node_that_died_after_offering_is_a_failed_pair_and_the_others_finish() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("xfer-exchange-dead");
    let mut children = spawn_nodes(&dir, "exchange", 3, Some(2));
    exchange_node(&dir, 0, 3, Some(2), &mut children);
    finish(children);
}

#[test]
fn three_processes_each_pull_their_part_of_a_scatter_over_tcp() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("xfer-scatter");
    let mut children = spawn_nodes(&dir, "scatter", 4, None);
    let source = listening("source", None);
    let mut bytes = source_bytes();
    let region = register(&source, &mut bytes);
    let offer = source
        .scatter(
            "s",
            &parts_of(&region, &source_bytes()),
            ExposeOpts::read(T),
        )
        .unwrap();
    let fields = Fields {
        meta: String::from_utf8(source.local_meta()).unwrap(),
        grants: offer
            .grants()
            .iter()
            .map(|(_, g)| Some(g.clone()))
            .collect(),
    };
    publish(&dir, "fields0", &serde_json::to_string(&fields).unwrap());
    for index in 1..4 {
        wait_for(&dir, &format!("done{index}"), &mut children);
    }
    offer.revoke();
    finish(children);
}

/// A scatter peer: reads part `index` of the source's offer and checks it.
fn scatter_node(dir: &Path, index: usize) {
    rt();
    let base = threads();
    {
        let text = wait_for(dir, "fields0", &mut []);
        let theirs: Fields = serde_json::from_str(&text).unwrap();
        let want = part_bytes(index - 1, &source_bytes());
        let mut got = vec![0u8; want.len()];
        let agent = listening(&format!("peer{index}"), None);
        let dst = register(&agent, &mut got);
        let peer = agent.load_remote(theirs.meta.as_bytes()).unwrap();
        let grant = theirs.grants[index - 1].clone().unwrap();
        let req = agent.request(
            Side::Remote(peer, grant),
            Side::Local(dst.descs()),
            ReqOpts::new(T),
        );
        rt().block_on(req.unwrap().post().unwrap().done()).unwrap();
        assert!(got == want);
        publish(dir, &format!("done{index}"), "");
    }
    assert_threads_back_to(base);
}

/// A node of the process tests, run by them with its role in the environment.
#[test]
#[ignore = "a node of the process tests, run by them"]
fn node_process() {
    let dir = PathBuf::from(std::env::var_os(DIR).expect("run by a process test"));
    let var = |name: &str| std::env::var(name).unwrap();
    let index: usize = var(INDEX).parse().unwrap();
    match var(ROLE).as_str() {
        "exchange" => {
            let n: usize = var(COUNT).parse().unwrap();
            let dead = std::env::var(DEAD).ok().map(|d| d.parse().unwrap());
            exchange_node(&dir, index, n, dead, &mut []);
        }
        "scatter" => scatter_node(&dir, index),
        role => panic!("role {role}"),
    }
}
