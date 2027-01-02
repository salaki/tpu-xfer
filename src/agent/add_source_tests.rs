//! [`Posted::add_source`]: a source added to a read of copies as it runs joins it, and no
//! descriptor is read twice. The sources are of another process, so that the bytes each one's
//! data server sends are counted (a read in process is not), except where the test says.

use super::test_util::*;
use super::*;

const COPY: u64 = 64 << 10;
const N: usize = 8;

/// Descriptors of `want`, each with its CRC-32C, in a region of `agent`'s.
fn descs_of(agent: &Agent, want: &[u8]) -> (Region, DescList) {
    let region = agent.register_vec(want.to_vec());
    (region.clone(), cut(&region, COPY, true))
}

/// A copy of `want` held by `agent`, every descriptor armed: a plain read grant.
fn full(agent: &Agent, want: &[u8]) -> (Region, Grant) {
    let (region, descs) = descs_of(agent, want);
    (region, agent.expose(&descs, ExposeOpts::read(T)).unwrap())
}

/// A copy of `want` held by `agent` that arms its descriptors only as `arm` says: a pending
/// grant.
struct Late {
    agent: Agent,
    grant: Grant,
    descs: DescList,
    _region: Region,
}

impl Late {
    fn new(agent: &Agent, want: &[u8]) -> Late {
        let (region, descs) = descs_of(agent, want);
        let sizes: Vec<(u64, Option<Sum>)> = descs.0.iter().map(|d| (d.len, d.sum)).collect();
        let grant = agent.expose_pending(&sizes, ExposeOpts::read(T)).unwrap();
        Late {
            agent: agent.clone(),
            grant,
            descs,
            _region: region,
        }
    }

    fn arm(&self, which: std::ops::Range<usize>) {
        for i in which {
            self.agent.land(&self.grant, i, &self.descs.0[i]).unwrap();
        }
    }
}

struct Setup {
    dst: Agent,
    into: Region,
    want: Vec<u8>,
}

impl Setup {
    fn new() -> Setup {
        let want = pattern(N * COPY as usize, 41);
        let dst = small("dst");
        let into = dst.register_vec(vec![0; want.len()]);
        Setup { dst, into, want }
    }

    /// `at`'s peer of another process, which the reader reaches over tcp.
    fn peer(&self, at: &Agent) -> Peer {
        peer_of(&self.dst, at, true)
    }

    fn post(&self, first: &Late, source_stall: Option<Duration>) -> Posted {
        let mut opts = ReqOpts::new(T);
        opts.source_stall = source_stall;
        let sources = Side::Copies(vec![vec![(self.peer(&first.agent), first.grant.clone())]]);
        let to = Side::Local(cut(&self.into, COPY, false));
        self.dst.request(sources, to, opts).unwrap().post().unwrap()
    }

    fn landed(&self) -> bool {
        bytes_of(&self.into) == self.want
    }
}

/// Resolves once `posted` has landed `n` descriptors.
async fn landed(posted: &Posted, n: usize) {
    let mut watch = posted.copies_watch().unwrap();
    loop {
        let st = watch.state();
        if st.landed.iter().filter(|&&l| l).count() >= n {
            return;
        }
        let changed = tokio::time::timeout(T, watch.changed()).await;
        assert!(changed.unwrap(), "the request ended at {st:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_source_added_before_any_descriptor_has_landed_serves_the_whole_read() {
    let s = Setup::new();
    let (a, b) = (small("a"), small("b"));
    let first = Late::new(&a, &s.want);
    let (_rb, gb) = full(&b, &s.want);
    let posted = s.post(&first, None);
    assert_eq!(posted.add_source(vec![(s.peer(&b), gb)]).unwrap(), 1);
    let report = posted.done().await.unwrap();
    assert!(s.landed());
    let [ra, rb] = &report.sources[..] else {
        panic!("{report:?}")
    };
    assert_eq!((ra.descs, rb.descs), (0, N), "{report:?}");
    assert_eq!((sent(&a).await, sent(&b).await), (0, N as u64 * COPY));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_source_added_part_way_reads_only_the_descriptors_not_landed_or_in_flight() {
    for landed_first in [N / 2, N - 1] {
        let s = Setup::new();
        let (a, b) = (small("a"), small("b"));
        let first = Late::new(&a, &s.want);
        let (_rb, gb) = full(&b, &s.want);
        let posted = s.post(&first, None);
        first.arm(0..landed_first);
        landed(&posted, landed_first).await;
        assert_eq!(posted.add_source(vec![(s.peer(&b), gb)]).unwrap(), 1);
        let report = posted.done().await.unwrap();
        assert!(s.landed());
        let [ra, rb] = &report.sources[..] else {
            panic!("{report:?}")
        };
        let rest = N - landed_first;
        assert_eq!((ra.descs, rb.descs), (landed_first, rest), "{report:?}");
        let (from_a, from_b) = (sent(&a).await, sent(&b).await);
        assert_eq!(from_a, landed_first as u64 * COPY, "{landed_first} landed");
        assert_eq!(from_b, rest as u64 * COPY, "{landed_first} landed");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_source_added_while_the_first_has_descriptors_in_flight_reads_none_of_them_again() {
    let s = Setup::new();
    let (a, b) = (small("a"), small("b"));
    let first = Late::new(&a, &s.want);
    let (_rb, gb) = full(&b, &s.want);
    // Every descriptor but the last, which only the added source has, so that the read cannot
    // end before the source is added.
    first.arm(0..N - 1);
    let posted = s.post(&first, None);
    posted.add_source(vec![(s.peer(&b), gb)]).unwrap();
    let report = posted.done().await.unwrap();
    assert!(s.landed());
    let [ra, rb] = &report.sources[..] else {
        panic!("{report:?}")
    };
    assert_eq!(ra.descs + rb.descs, N, "{report:?}");
    assert!(rb.descs >= 1, "{report:?}");
    let (from_a, from_b) = (sent(&a).await, sent(&b).await);
    assert_eq!(from_a + from_b, N as u64 * COPY, "a window was read twice");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_source_added_as_the_first_fails_takes_over_its_pending_descriptors() {
    let s = Setup::new();
    let (a, b) = (small("a"), small("b"));
    let first = Late::new(&a, &s.want);
    // A copy that arms nothing until the first has failed, so that it cannot end the read before.
    let lb = Late::new(&b, &s.want);
    let posted = s.post(&first, None);
    first.arm(0..3);
    landed(&posted, 3).await;
    // The new source is taken in before the failure of the first is, whichever the run sees first.
    posted
        .add_source(vec![(s.peer(&b), lb.grant.clone())])
        .unwrap();
    posted.fail_source(0, "its process died").unwrap();
    lb.arm(0..N);
    let report = posted.done().await.unwrap();
    assert!(s.landed());
    let [ra, rb] = &report.sources[..] else {
        panic!("{report:?}")
    };
    assert_eq!(ra.failed.as_deref(), Some("its process died"), "{report:?}");
    assert_eq!((ra.descs, rb.descs), (3, N - 3), "{report:?}");
    assert_eq!(sent(&b).await, (N - 3) as u64 * COPY);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_source_added_after_the_last_source_failed_is_refused() {
    let s = Setup::new();
    let (a, b) = (small("a"), small("b"));
    let first = Late::new(&a, &s.want);
    let (_rb, gb) = full(&b, &s.want);
    let posted = s.post(&first, None);
    posted.fail_source(0, "gone").unwrap();
    let ended = posted.done().await;
    assert!(matches!(ended, Err(Error::PeerFailed(_))), "{ended:?}");
    let added = posted.add_source(vec![(s.peer(&b), gb)]);
    assert!(
        matches!(&added, Err(Error::Invalid(m)) if m.contains("ended")),
        "{added:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_source_is_refused_by_a_request_that_has_ended_one_that_is_not_a_read_of_copies_and_a_non_copy(
) {
    let s = Setup::new();
    let (a, b) = (small("a"), small("b"));
    let first = Late::new(&a, &s.want);
    first.arm(0..N);
    let posted = s.post(&first, None);
    // Another copy: other bytes of the same count and lengths have other sums.
    let other = pattern(N * COPY as usize, 42);
    let (_ro, go) = full(&b, &other);
    let added = posted.add_source(vec![(s.peer(&b), go)]);
    assert!(
        matches!(&added, Err(Error::Invalid(m)) if m.contains("not a copy")),
        "{added:?}"
    );
    // Descriptors of other lengths.
    let (_rs, gs) = full(&b, &s.want[..(N - 1) * COPY as usize]);
    let added = posted.add_source(vec![(s.peer(&b), gs)]);
    assert!(
        matches!(&added, Err(Error::Invalid(m)) if m.contains("not a copy")),
        "{added:?}"
    );
    posted.done().await.unwrap();
    let (_rb, gb) = full(&b, &s.want);
    let added = posted.add_source(vec![(s.peer(&b), gb.clone())]);
    assert!(
        matches!(&added, Err(Error::Invalid(m)) if m.contains("ended")),
        "{added:?}"
    );

    // A request of one remote read is no read of copies.
    let into = s.dst.register_vec(vec![0; s.want.len()]);
    let read = Side::Remote(s.peer(&b), gb);
    let req = s
        .dst
        .request(read, Side::Local(into.descs()), ReqOpts::new(T));
    let posted = req.unwrap().post().unwrap();
    let (_rb, gb) = full(&b, &s.want);
    let added = posted.add_source(vec![(s.peer(&b), gb)]);
    assert!(matches!(added, Err(Error::Invalid(_))));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_added_source_can_be_failed_at_once_by_its_index() {
    let s = Setup::new();
    let (a, b, c) = (small("a"), small("b"), small("c"));
    let first = Late::new(&a, &s.want);
    // Copies that arm nothing until the test says, so that no source ends the read before c
    // is added.
    let (lb, lc) = (Late::new(&b, &s.want), Late::new(&c, &s.want));
    let posted = s.post(&first, None);
    let ib = posted
        .add_source(vec![(s.peer(&b), lb.grant.clone())])
        .unwrap();
    let ic = posted
        .add_source(vec![(s.peer(&c), lc.grant.clone())])
        .unwrap();
    assert_eq!((ib, ic), (1, 2));
    posted.fail_source(ib, "gone").unwrap();
    lb.arm(0..N);
    lc.arm(0..N);
    let report = posted.done().await.unwrap();
    assert!(s.landed());
    let [ra, rb, rc] = &report.sources[..] else {
        panic!("{report:?}")
    };
    assert_eq!((ra.descs, rb.descs, rc.descs), (0, 0, N), "{report:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_source_of_this_process_added_to_a_read_joins_it_as_one_over_tcp_does() {
    let s = Setup::new();
    let (a, b) = (small("a"), small("b"));
    let first = Late::new(&a, &s.want);
    let (_rb, gb) = full(&b, &s.want);
    let posted = s.post(&first, None);
    first.arm(0..N / 2);
    landed(&posted, N / 2).await;
    posted
        .add_source(vec![(peer_of(&s.dst, &b, false), gb)])
        .unwrap();
    let report = posted.done().await.unwrap();
    assert!(s.landed());
    let [ra, rb] = &report.sources[..] else {
        panic!("{report:?}")
    };
    assert_eq!((ra.descs, rb.descs), (N / 2, N / 2), "{report:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_source_added_to_a_post_is_not_a_source_of_the_next_post_of_the_request() {
    let s = Setup::new();
    let (a, b) = (small("a"), small("b"));
    let first = Late::new(&a, &s.want);
    first.arm(0..N);
    let sources = Side::Copies(vec![vec![(s.peer(&a), first.grant.clone())]]);
    let to = Side::Local(cut(&s.into, COPY, false));
    let req = s.dst.request(sources, to, ReqOpts::new(T)).unwrap();
    let posted = req.post().unwrap();
    let (_rb, gb) = full(&b, &s.want);
    // The post may end before the source is added, which refuses it: then there is nothing to check.
    let added = posted.add_source(vec![(s.peer(&b), gb)]).is_ok();
    posted.done().await.unwrap();
    let next = req.post().unwrap();
    assert_eq!(next.copies().unwrap().sources.len(), 1, "added {added}");
    next.cancel();
    let _ = next.done().await;
}
