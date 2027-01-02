//! A host-to-host chunk transport. A `ChunkServer` lends armed byte ranges, each to one pull that
//! gives the arm's token (16 random bytes its armer chose); a `ChunkClient` lands a chunk in a
//! buffer of the caller's over several TCP streams at once, each stream one stripe of the chunk.
//!
//! A request is `REQUEST_BYTES`: the arm's uuid, its token, and the stripe's offset and length
//! (little-endian u64s around the 16 token bytes). The answer is one status byte, then on `OK`
//! the stripe's bytes. An arm is consumed once its every byte has been taken as many times as it
//! was armed for, and refused once past its deadline, disarmed or consumed, as is a wrong token.
//! An arm its lender withdraws is unarmed again, unless a pull has begun it, when it is refused
//! until armed again; a stripe of it being sent stops there, its stream closed. A request for a
//! uuid not armed yet waits for its arm until the stream closes: a consumer may be told of an arm
//! before its host has made it. A request of no bytes answers once its arm is there and takes
//! nothing: a pull asks it first, on a stream of its own, so that its stripes ask only for an arm
//! that is there and never hold one of the client's streams while they wait. Of no bytes at offset
//! `SUM_ASK`, the `OK` is followed by the sum the arm was made with, `SUM_BYTES`: a tag byte (0
//! none, 1 a CRC-32C, 2 a device checksum) and two little-endian u32s (a CRC in the first, 0 in
//! the second). A server that keeps no sums answers such a request `OUT_OF_RANGE` once the arm is
//! there, which a client takes as an arm with no sum.
//!
//! A watch is a request of no bytes at offset `WATCH_ASK` whose uuid field is a count of uuids,
//! each a little-endian u64, that follow it, all under its token. It is answered once one of them
//! is armed or refused: `OK`, a little-endian u32 count of rows, and per uuid armed or refused
//! then, `WATCH_ROW_BYTES`: its index in the request's list as a little-endian u32, `OK` or
//! `REFUSED`, and the sum it was armed with as `SUM_ASK` answers it. A uuid not armed yet is in no
//! row. A watch takes nothing of its arms, and a request for more than `MAX_WATCH` uuids is
//! answered `OUT_OF_RANGE` and its stream closed. A server advertises watches in its agent's
//! metadata (`Peer::arm_watch`); a client asks no server that does not.
//!
//! A subscription is a request of no bytes at offset `PUSH_ASK`, framed as a watch: the uuid field
//! is a count of uuids that follow it, under its token. The server answers with frames, each as a
//! watch's answer, whenever some of the uuids are armed or refused: each uuid is in exactly one
//! row, and none is sent again. Once every uuid has had its row the stream serves requests again.
//! A request for more than `MAX_WATCH` uuids is answered `OUT_OF_RANGE` and its stream closed.
//!
//! A request at offset `WARM_ASK` for uuid `WARM_UUID`, under the server's warm-up token (which
//! its agent's metadata gives), is answered `OK` and as many zero bytes as it asks for, at most
//! `WARM_REQUEST_BYTES`: a warm-up arm, outside the table of arms, which a client takes to bring
//! its streams to the server up to speed before a pull's first request.
//!
//! A stream opens with the client's hello, `HELLO_BYTES`: the magic `TXFR`, then the client's
//! wire version ([`crate::WIRE_VERSION`]) as a little-endian u32. A server of that version
//! answers `OK` and its data addresses: a count byte, then of each address a family byte (4 or 6),
//! the IP's bytes and the port as a little-endian u16. They are the addresses the server accepts
//! streams at on each of its data NICs, in the NICs' order, and none on a host of fewer than two.
//! A server of another version, or a hello of another magic, is answered `WIRE_MISMATCH` and the
//! server's own version, a little-endian u32, and the stream closed. The client reads the answer
//! before its first request.
//!
//! A client of two or more data NICs ([`ChunkClient::with_nics`]) spreads the stripes of each pull
//! from a server that lists two or more addresses over the pairs of their NICs, its k-th NIC's
//! address to the server's k-th address. Both ends count the bytes of stripes by the local address
//! of the stream that carried them, so that the bytes over each of a host's NICs can be told
//! apart.

use std::cell::UnsafeCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpSocket, TcpStream};
use tokio::sync::{watch, Notify, OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinHandle;
use tokio::time::Instant;

use crate::backend::{Backend, Batch, BatchId, Completion, MemKind, Pair, Source, Span};
use crate::sums::CrcTime;
use crate::topology::{Nic, NicKind};
use crate::{Error, Sum, WIRE_VERSION};

#[cfg(test)]
mod idle_tests;
mod push;
#[cfg(test)]
mod read_path_tests;
#[cfg(test)]
mod retry_tests;
mod sources;
mod warm;
mod window;

use push::ArmsPushed;
use sources::Sources;
pub use warm::{Warmed, WARM_REQUEST_BYTES};
use window::PullWindow;

/// A pull's proof that its consumer was given the arm.
pub type Token = [u8; 16];

/// The bytes an arm lends, kept alive until the arm is consumed, replaced or expired.
pub type Lent = Arc<dyn AsRef<[u8]> + Send + Sync>;

pub(crate) const REQUEST_BYTES: usize = 40;
pub(crate) const HELLO_BYTES: usize = 8;
const HELLO: [u8; HELLO_BYTES] = {
    let v = WIRE_VERSION.to_le_bytes();
    [b'T', b'X', b'F', b'R', v[0], v[1], v[2], v[3]]
};
const OK: u8 = 0;
const REFUSED: u8 = 1;
const OUT_OF_RANGE: u8 = 2;
const WIRE_MISMATCH: u8 = 3;
/// The offset of a request of no bytes that asks for its arm's sum.
pub(crate) const SUM_ASK: u64 = u64::MAX;
/// The bytes of an arm's sum after the `OK` of a request at `SUM_ASK`.
pub(crate) const SUM_BYTES: usize = 9;
/// The offset of a request of no bytes that watches the arms of the uuids that follow it.
pub(crate) const WATCH_ASK: u64 = u64::MAX - 1;
/// The offset of a request of no bytes that subscribes to the arms of the uuids that follow it.
pub(crate) const PUSH_ASK: u64 = u64::MAX - 2;
/// The bytes of a row of a watch's answer: an index, a status and a sum.
pub(crate) const WATCH_ROW_BYTES: usize = 4 + 1 + SUM_BYTES;
/// The most uuids a watch or subscription asks after.
const MAX_WATCH: u64 = 1 << 20;
/// The smallest stripe a chunk is cut into: below it a stream's per-request cost dominates.
pub const MIN_STRIPE_BYTES: usize = 1 << 20;
/// The bytes of a stripe received at a time when its CRC-32C is taken as it lands: each piece is
/// summed while it is still in cache.
const CRC_PIECE_BYTES: usize = 256 << 10;
/// The attempts a stripe makes at most, its first included.
const STRIPE_TRIES: u32 = 4;
/// The bounds of the time a stripe's probe of its arm may take, which is eight round trips of the
/// server's.
const PROBE_MIN: Duration = Duration::from_millis(200);
const PROBE_MAX: Duration = Duration::from_secs(5);
/// The bounds of the time an idle stream is kept, which is four times the gap at which idle
/// streams are used again: a stream idle for longer than the gaps its peer has been seen to come
/// back after is not likely to be used.
const IDLE_MIN: Duration = Duration::from_secs(10);
const IDLE_MAX: Duration = Duration::from_secs(300);
/// How often idle streams are looked for.
const IDLE_SWEEP: Duration = Duration::from_millis(2500);

/// A moving average of the gaps at which idle streams were used again, in microseconds: 0 before
/// the first.
#[derive(Default)]
struct Reuse(AtomicU64);

impl Reuse {
    fn observe(&self, gap: Duration) {
        average(&self.0, gap.as_micros() as u64);
    }

    /// How long a stream may be idle before it is closed.
    fn limit(&self) -> Duration {
        let gap = Duration::from_micros(self.0.load(Ordering::Relaxed));
        (4 * gap).clamp(IDLE_MIN, IDLE_MAX)
    }
}

/// Idle streams, each with the time it went idle.
type Kept = Mutex<Vec<(TcpStream, Instant)>>;

fn keep(pool: &Kept, conn: TcpStream) {
    pool.lock().unwrap().push((conn, Instant::now()));
}

/// The stream that went idle last, if any, which its peer may have closed since.
fn reuse(pool: &Kept, gaps: &Reuse) -> Option<TcpStream> {
    let (conn, since) = pool.lock().unwrap().pop()?;
    gaps.observe(since.elapsed());
    Some(conn)
}

/// Closes the streams of `pool` that have been idle for longer than `limit` at `now`; how many.
fn reap(pool: &Kept, now: Instant, limit: Duration) -> usize {
    let mut kept = pool.lock().unwrap();
    let before = kept.len();
    kept.retain(|(_, since)| now.saturating_duration_since(*since) <= limit);
    before - kept.len()
}
/// The fewest streams to a server a client uses at once ([`streams_for`]), those of a host with
/// no physical data NIC, such as a pod whose `eth0` is a veth: TCP between two v5p or 7x hosts
/// reaches one link's line rate, about 21.6 GB/s, from 16 streams one way, and both ways at once
/// only from 32.
pub const STREAMS: usize = 32;
/// The most streams [`streams_for`] gives, the largest count measured between two such hosts.
pub const MAX_STREAMS: usize = 128;
/// The streams [`streams_for`] gives each [`STREAMS_LINK_GBPS`] of physical link. Twice the
/// streams that fill a link both ways: on 7x (two 200 Gb/s NICs, 53 runtime workers, CRCs on),
/// one host's read of another ran at 35.16 GB/s over 64 streams, 32 a NIC, and at 42.66 over
/// 128; with CRCs off over 64 at 33.4, the reader's cores 16.5 busy. One way, the streams, not
/// the workers, bound the rate.
const STREAMS_PER_LINK: usize = 64;
/// The link [`STREAMS_PER_LINK`] are counted by: v5p's NIC, and each of 7x's two, in Gb/s.
const STREAMS_LINK_GBPS: u64 = 200;

/// The streams to a server a client on `nics`, a host's data NICs, uses at once:
/// `STREAMS_PER_LINK` for each 200 Gb/s of their physical links, and at least one a queue of
/// theirs, so that receive side scaling spreads the streams over every queue; from `STREAMS` to
/// `MAX_STREAMS`. A virtual interface's speed is its driver's nominal one, not a link's, so only
/// its queues count: a pod's `eth0` of one queue takes `STREAMS`.
pub fn streams_for(nics: &[Nic]) -> usize {
    let links = (link_mbps(nics) / 1000).div_ceil(STREAMS_LINK_GBPS) as usize;
    let by_link = STREAMS_PER_LINK * links;
    let queues: usize = nics.iter().map(|n| n.rx_queues.max(n.tx_queues)).sum();
    by_link.max(queues).clamp(STREAMS, MAX_STREAMS)
}

/// The most servers [`sources_for`] has a client pull from at once, of streams enough to fill its
/// links. On 7x (128 streams a server), one host's gather of 16 GiB from 1 and 3 others ran at
/// 42.4 and 43.2 GB/s, from 7 at 34.2, from 15 at 11.7 and from 31 at 10.6, while plain TCP from 31
/// into one host ran at 48.5 over 62 streams; from 31 at 8 streams each, 248 streams in all, the
/// gather still ran at 15.8. What slows a gather is the count of servers it pulls from at once, not
/// the streams alone; 4 is the nearest power of two above the last count that ran at the rate of
/// one.
const SOURCES: usize = 4;

/// The most servers a client pulls stripes from at once, of `streams` streams to each:
/// `SOURCES`, or more where their streams together would be fewer than [`STREAMS`], the streams
/// that fill a host's links. A gather from more servers pulls from each further one as an
/// earlier one's pulls end.
pub fn sources_for(streams: usize) -> usize {
    SOURCES.max(STREAMS.div_ceil(streams))
}

/// The fewest and the most streams [`default_streams`] gives a host with no accelerator.
const NODE_STREAMS_MIN: usize = 2;
const NODE_STREAMS_MAX: usize = 4;

/// The streams to a server that a client on `nics`, a host's data NICs, uses at once if the host
/// has `accelerators` (TPU functions): [`streams_for`] them, or if it has none, a queue of theirs
/// each, from `NODE_STREAMS_MIN` to `NODE_STREAMS_MAX`. A host with no accelerator moves host
/// memory with many peers at once, whose streams together fill its links, so each peer's bytes
/// need only a stream for each queue of the NIC, which receive side scaling spreads; the streams
/// that fill one link from one peer would be held, and served, for each of its peers.
pub fn default_streams(nics: &[Nic], accelerators: usize) -> usize {
    if accelerators > 0 {
        return streams_for(nics);
    }
    let queues: usize = nics.iter().map(|n| n.rx_queues.max(n.tx_queues)).sum();
    queues.clamp(NODE_STREAMS_MIN, NODE_STREAMS_MAX)
}

/// The Mb/s of the physical links of `nics`: a virtual interface's speed is nominal, no link's.
fn link_mbps(nics: &[Nic]) -> u64 {
    (nics.iter())
        .filter(|n| n.kind == NicKind::Physical)
        .filter_map(|n| n.speed_mbps)
        .sum()
}

/// The runtime workers [`workers_for`] gives a host at least, or its CPUs where they are fewer.
const MIN_WORKERS: usize = 16;

/// The worker threads of the runtime a host's transfers run on, for `nics`, its data NICs, and
/// `cpus`, the CPUs it may use: `MIN_WORKERS`, or `cpus` where they are fewer, and more only as
/// both the link and the CPUs allow, up to enough to receive and send at once at the line rate
/// of the NICs' physical links, `ceil(L × 0.9 / 0.85)` for L GB/s of them, and no more than half
/// the CPUs, which the host's other work keeps.
///
/// A tcp read costs about 0.59 CPU-seconds a GB received with CRC-32Cs taken, and 0.31 a GB
/// sent: a tpu-7x-128 host read another's pool at 29.35 GB/s with 17.3 cores busy on the
/// reader and 9.0 on the sender, its 16 workers saturated. A host that reads and serves at
/// once so pays about 0.9 a GB each way, and 0.85 of the workers' time leaves them headroom. A
/// 7x host's two 200 Gb/s NICs (L = 50) take 53; a v5p host's one (L = 25) takes 27.
///
/// A host whose data NICs report no physical link's speed, as a pod's veth, takes
/// `MIN_WORKERS`: a pod relaying a read of copies, receiving at about 18.6 GB/s and sending at
/// 17.1, kept about 14 of its 16 workers busy, and 27 workers moved the bytes no faster. The
/// Python module's agents can set the count (`Agent(runtime_workers=...)`).
pub fn workers_for(nics: &[Nic], cpus: usize) -> usize {
    // ceil(L × 0.9 / 0.85) with L = mbps / 8000, in integers.
    let by_link = (link_mbps(nics) * 9).div_ceil(68_000) as usize;
    MIN_WORKERS.min(cpus).max(by_link.min(cpus / 2)).max(1)
}

/// Bytes by the local address of the streams that carried them.
#[derive(Default)]
pub struct ByAddr(Mutex<HashMap<IpAddr, u64>>);

impl ByAddr {
    pub fn add(&self, addr: IpAddr, bytes: u64) {
        *self.0.lock().unwrap().entry(addr).or_default() += bytes;
    }

    pub fn get(&self) -> HashMap<IpAddr, u64> {
        self.0.lock().unwrap().clone()
    }
}

tokio::task_local! {
    /// The bytes a request's tcp pulls landed, by local address: set on the task that runs the
    /// request, which posts each of its batches to a backend.
    pub(crate) static REQUEST_BYTES_BY_ADDR: Arc<ByAddr>;
}

#[derive(Debug, thiserror::Error)]
pub enum PullError {
    #[error("the chunk's pull passed its deadline")]
    Deadline,
    #[error("the chunk's pull was stopped")]
    Stopped,
    #[error("the server refused the arm: unknown, consumed, expired or another token")]
    Refused,
    #[error("the stripe at {offset}+{len} is outside the arm")]
    OutOfRange { offset: u64, len: u64 },
    /// The server at `server` is of wire version `theirs`, another than this library's.
    #[error("the server {server} speaks wire version {theirs}")]
    Wire { server: String, theirs: u32 },
    #[error("{0}")]
    Io(#[from] io::Error),
}

fn slice(l: &Lent) -> &[u8] {
    (**l).as_ref()
}

/// Equality whose time does not depend on where the tokens differ.
pub(crate) fn same(a: &Token, b: &Token) -> bool {
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

struct Arm {
    token: Token,
    bytes: Lent,
    deadline: Instant,
    /// Bytes not yet sent: the arm is consumed at 0. The bytes of a stripe being sent are
    /// counted here until its send has returned.
    left: u64,
    /// The bytes of `left` that stripes being sent have taken, which no other request is given.
    in_flight: u64,
    /// The bytes left when the arm was made: a pull has taken some once fewer are left.
    whole: u64,
    /// Which arm of its uuid this is: a stripe's end counts only for the arm that gave it.
    generation: u64,
    /// Of bytes their lender may take back ([`ChunkServer::arm_stoppable`]): set once it does.
    stop: Option<watch::Receiver<bool>>,
    /// The sum the bytes were armed with, if any, answered at `SUM_ASK`.
    sum: Option<Sum>,
}

/// How long a uuid whose arm is gone (consumed, disarmed or expired) is remembered, so that a
/// request for it is refused rather than left waiting for an arm that never comes.
const GONE_KEPT: Duration = Duration::from_secs(600);

/// The entries `Table::deadlines` keeps beyond twice the live arms before it drops those of arms
/// no longer live.
const DEADLINES_SLACK: usize = 1024;

#[derive(Default)]
struct Table {
    live: HashMap<u64, Arm>,
    /// The deadline of each arm made, soonest first, with its uuid. Every live arm has its entry
    /// here; the entry of an arm since consumed, withdrawn or replaced expires nothing, and stays
    /// until its deadline passes or `insert` drops it.
    deadlines: BinaryHeap<Reverse<(Instant, u64)>>,
    /// The uuids whose arm is gone, and when it went.
    gone: HashMap<u64, Instant>,
    /// Each going of a uuid into `gone`, oldest first: the times are nondecreasing, each taken
    /// under the table's lock. An entry forgets its uuid only while `gone` holds the entry's time
    /// for it: not once the uuid is armed again or has gone again since.
    went: VecDeque<(Instant, u64)>,
    /// The subscriptions ([`push`]) waiting for each uuid not armed yet, which an arm of the
    /// uuid, or its going, answers.
    subs: HashMap<u64, Vec<push::Sub>>,
    /// The subscriptions made, which gives each its id.
    subscriptions: u64,
    /// The arms made, which gives each its generation.
    made: u64,
}

impl Table {
    /// Drops the arms past their deadline and forgets the uuids gone longer than `GONE_KEPT`; its
    /// cost, amortized over the arms made, is O(log n) an arm, of n live.
    fn expire(&mut self) {
        let now = Instant::now();
        while let Some(&Reverse((deadline, uuid))) = self.deadlines.peek() {
            if deadline > now {
                break;
            }
            self.deadlines.pop();
            // The uuid's live arm may be a later one, which expires only past its own deadline.
            if self.live.get(&uuid).is_some_and(|a| a.deadline <= now) {
                self.live.remove(&uuid);
                self.mark_gone(uuid, now);
            }
        }
        while let Some(&(at, uuid)) = self.went.front() {
            if now.duration_since(at) < GONE_KEPT {
                break;
            }
            self.went.pop_front();
            if self.gone.get(&uuid) == Some(&at) {
                self.gone.remove(&uuid);
            }
        }
    }

    /// Arms `uuid` with `arm`, once the arms past their deadline are dropped; the arm it replaces.
    fn insert(&mut self, uuid: u64, mut arm: Arm) -> Option<Arm> {
        self.expire();
        self.made += 1;
        arm.generation = self.made;
        self.gone.remove(&uuid);
        self.arrived(uuid, &arm);
        self.deadlines.push(Reverse((arm.deadline, uuid)));
        let old = self.live.insert(uuid, arm);
        if self.deadlines.len() > 2 * self.live.len() + DEADLINES_SLACK {
            let live = &self.live;
            self.deadlines
                .retain(|&Reverse((at, u))| live.get(&u).is_some_and(|a| a.deadline == at));
        }
        old
    }

    fn remove(&mut self, uuid: u64) -> Option<Arm> {
        let arm = self.live.remove(&uuid);
        self.mark_gone(uuid, Instant::now());
        arm
    }

    /// Records that `uuid`'s arm went at `at`.
    fn mark_gone(&mut self, uuid: u64, at: Instant) {
        self.gone.insert(uuid, at);
        self.went.push_back((at, uuid));
        self.vanished(uuid);
    }
}

/// What a request for a stripe gets.
enum Taken {
    /// The arm's bytes, what stops the stripe's sending once their lender takes them back, and
    /// the stripe's hold on the arm's bytes.
    Bytes(Lent, Option<watch::Receiver<bool>>, Reserved),
    /// The uuid is not armed yet.
    Unarmed,
    Status(u8),
    /// The arm's sum, asked for at `SUM_ASK`.
    Sum(Option<Sum>),
}

/// A stripe's hold on bytes of its arm while the stripe is sent: the arm counts them sent
/// ([`Self::commit`]) only once the send has returned, and gives them to another request again if
/// the send fails or is dropped.
struct Reserved {
    arms: Arc<Arms>,
    uuid: u64,
    generation: u64,
    len: u64,
    committed: bool,
}

impl Reserved {
    /// Counts the stripe's bytes sent, consuming the arm if they were its last.
    fn commit(mut self) {
        self.committed = true;
        let mut table = self.arms.table.lock().unwrap();
        let Some(arm) = self.held(&mut table) else {
            return;
        };
        arm.in_flight -= self.len;
        arm.left -= self.len;
        if arm.left == 0 {
            table.remove(self.uuid);
        }
    }

    /// The arm the hold is on, unless it has been replaced or has gone.
    fn held<'a>(&self, table: &'a mut Table) -> Option<&'a mut Arm> {
        let arm = table.live.get_mut(&self.uuid)?;
        (arm.generation == self.generation).then_some(arm)
    }
}

impl Drop for Reserved {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let arms = self.arms.clone();
        let mut table = arms.table.lock().unwrap();
        if let Some(arm) = self.held(&mut table) {
            arm.in_flight -= self.len;
        }
    }
}

/// `sum` as it follows the `OK` of a request at `SUM_ASK`.
fn sum_bytes(sum: Option<Sum>) -> [u8; SUM_BYTES] {
    let (tag, a, b) = match sum {
        None => (0, 0, 0),
        Some(Sum::Crc32c(c)) => (1, c, 0),
        Some(Sum::Device([a, b])) => (2, a, b),
    };
    let mut out = [0u8; SUM_BYTES];
    out[0] = tag;
    out[1..5].copy_from_slice(&a.to_le_bytes());
    out[5..9].copy_from_slice(&b.to_le_bytes());
    out
}

/// The sum of [`sum_bytes`]; `None` of a tag it does not know.
fn sum_of_bytes(bytes: &[u8; SUM_BYTES]) -> Option<Sum> {
    let a = u32::from_le_bytes(bytes[1..5].try_into().unwrap());
    let b = u32::from_le_bytes(bytes[5..9].try_into().unwrap());
    match bytes[0] {
        1 => Some(Sum::Crc32c(a)),
        2 => Some(Sum::Device([a, b])),
        _ => None,
    }
}

/// A uuid of a watch as its answer gives it: armed, with the sum it was armed with, or refused
/// (gone, under another token or past its deadline).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Watched {
    Armed(Option<Sum>),
    Refused,
}

#[derive(Default)]
struct Arms {
    table: Mutex<Table>,
    /// Told of every new arm and every uuid disarmed.
    armed: Notify,
    sent: ByAddr,
    /// The token of the server's warm-up arm.
    warm: Token,
    /// Bytes of the warm-up arm sent.
    warmed: AtomicU64,
    /// The streams open, by id, which the idle ones are closed from.
    conns: Mutex<HashMap<u64, Conn>>,
    next_conn: AtomicU64,
    /// The gaps at which idle streams of clients were used again.
    gaps: Reuse,
}

/// A client's stream to the server, as the server's reaper sees it.
struct Conn {
    /// Since when the stream has waited for its client's next request, if it does.
    idle_since: Option<Instant>,
    /// Whether the stream has had a request.
    served: bool,
    close: Arc<Notify>,
}

/// A stream's place in the server's table of them, which it leaves when dropped.
struct OpenConn {
    arms: Arc<Arms>,
    id: u64,
    close: Arc<Notify>,
}

impl OpenConn {
    /// Marks the stream as waiting for a request.
    fn idle(&self) {
        let mut conns = self.arms.conns.lock().unwrap();
        if let Some(c) = conns.get_mut(&self.id) {
            c.idle_since = Some(Instant::now());
        }
    }

    /// Marks the stream as serving a request, which an idle stream's use again is of its gap.
    fn busy(&self) {
        let mut conns = self.arms.conns.lock().unwrap();
        let Some(c) = conns.get_mut(&self.id) else {
            return;
        };
        if let (Some(since), true) = (c.idle_since.take(), c.served) {
            self.arms.gaps.observe(since.elapsed());
        }
        c.served = true;
    }

    /// Resolves once the server's reaper closes the stream.
    async fn closed(&self) {
        self.close.notified().await;
    }
}

impl Drop for OpenConn {
    fn drop(&mut self) {
        self.arms.conns.lock().unwrap().remove(&self.id);
    }
}

impl Arms {
    /// Enters a new stream in the table of the streams open.
    fn open_conn(self: &Arc<Self>) -> OpenConn {
        let id = self.next_conn.fetch_add(1, Ordering::Relaxed);
        let close = Arc::new(Notify::new());
        let conn = Conn {
            idle_since: None,
            served: false,
            close: close.clone(),
        };
        self.conns.lock().unwrap().insert(id, conn);
        OpenConn {
            arms: self.clone(),
            id,
            close,
        }
    }

    /// Tells each stream that has waited for a request for longer than the gaps of its clients
    /// allow, at `now`, to close; how many. A stream serving a request, or waiting for an arm, is
    /// not told.
    fn reap(&self, now: Instant) -> usize {
        let limit = self.gaps.limit();
        let conns = self.conns.lock().unwrap();
        (conns.values())
            .filter(|c| (c.idle_since).is_some_and(|t| now.saturating_duration_since(t) > limit))
            .map(|c| c.close.notify_one())
            .count()
    }

    /// The bytes of stripe `offset`+`len` of arm `uuid` if `token` is its and it is live, with the
    /// stripe's hold on them, which consumes the arm once its last byte is committed; `OK` alone
    /// for a stripe of no bytes, and the arm's sum for one at `SUM_ASK`; `Unarmed` if `uuid` was
    /// never armed, is forgotten or was withdrawn untaken; else the status to answer, `OUT_OF_RANGE`
    /// too of a stripe that the bytes held by stripes being sent leave too few for.
    fn take(self: &Arc<Self>, uuid: u64, token: &Token, offset: u64, len: u64) -> Taken {
        let mut table = self.table.lock().unwrap();
        let Some(arm) = table.live.get_mut(&uuid) else {
            if table.gone.contains_key(&uuid) {
                return Taken::Status(REFUSED);
            }
            return Taken::Unarmed;
        };
        if !same(&arm.token, token) || arm.deadline <= Instant::now() {
            return Taken::Status(REFUSED);
        }
        if len == 0 && offset == SUM_ASK {
            return Taken::Sum(arm.sum);
        }
        let size = slice(&arm.bytes).len() as u64;
        if offset.checked_add(len).is_none_or(|end| end > size) || len > arm.left - arm.in_flight {
            return Taken::Status(OUT_OF_RANGE);
        }
        if len == 0 {
            return Taken::Status(OK);
        }
        arm.in_flight += len;
        let held = Reserved {
            arms: self.clone(),
            uuid,
            generation: arm.generation,
            len,
            committed: false,
        };
        Taken::Bytes(arm.bytes.clone(), arm.stop.clone(), held)
    }

    /// Each of `uuids` armed or refused for `token` now, by its index, as a watch answers them:
    /// none of those not armed yet, those withdrawn untaken included.
    fn watch(&self, uuids: &[u64], token: &Token) -> Vec<(u32, Watched)> {
        let table = self.table.lock().unwrap();
        let now = Instant::now();
        (uuids.iter().enumerate())
            .filter_map(|(k, &u)| table.seen(u, token, now).map(|w| (k as u32, w)))
            .collect()
    }
}

/// The address of each of `nics` of IPv4 (`v4`) or else IPv6, with its NIC's NUMA node, of the
/// NICs that have one: the NICs a pull's stripes are spread over. None unless two or more have one.
fn data_ips(nics: &[Nic], v4: bool) -> Vec<(IpAddr, Option<u32>)> {
    let ips: Vec<(IpAddr, Option<u32>)> = (nics.iter())
        .filter_map(|n| {
            let ip = n.addrs.iter().find(|a| a.is_ipv4() == v4)?;
            Some((*ip, n.node))
        })
        .collect();
    if ips.len() < 2 {
        return Vec::new();
    }
    ips
}

/// The answer to a hello of this wire version: `OK`, then `addrs`, as the module's doc gives it.
fn hello_answer(addrs: &[SocketAddr]) -> Vec<u8> {
    let n = u8::try_from(addrs.len()).expect("a host of fewer than 256 data NICs");
    let mut answer = vec![OK, n];
    for a in addrs {
        match a.ip() {
            IpAddr::V4(ip) => {
                answer.push(4);
                answer.extend(ip.octets());
            }
            IpAddr::V6(ip) => {
                answer.push(6);
                answer.extend(ip.octets());
            }
        }
        answer.extend(a.port().to_le_bytes());
    }
    answer
}

/// Reads the answer of the server at `server` to the hello sent on `conn`: the server's data
/// addresses. Refuses a server of another wire version.
async fn read_hello_answer(
    conn: &mut TcpStream,
    server: &str,
) -> Result<Vec<SocketAddr>, PullError> {
    let mut status = [0u8; 2];
    conn.read_exact(&mut status[..1]).await?;
    if status[0] == WIRE_MISMATCH {
        let mut theirs = [0u8; 4];
        conn.read_exact(&mut theirs).await?;
        return Err(PullError::Wire {
            server: server.to_string(),
            theirs: u32::from_le_bytes(theirs),
        });
    }
    let bad = |what: String| {
        let e = format!("{server} answered the hello with {what}");
        PullError::Io(io::Error::new(io::ErrorKind::InvalidData, e))
    };
    if status[0] != OK {
        return Err(bad(format!("status {}", status[0])));
    }
    conn.read_exact(&mut status[1..]).await?;
    let mut addrs = Vec::with_capacity(status[1].into());
    for _ in 0..status[1] {
        let mut family = [0u8; 1];
        conn.read_exact(&mut family).await?;
        let ip = match family[0] {
            4 => {
                let mut ip = [0u8; 4];
                conn.read_exact(&mut ip).await?;
                IpAddr::from(ip)
            }
            6 => {
                let mut ip = [0u8; 16];
                conn.read_exact(&mut ip).await?;
                IpAddr::from(ip)
            }
            f => return Err(bad(format!("address family {f}"))),
        };
        let mut port = [0u8; 2];
        conn.read_exact(&mut port).await?;
        addrs.push(SocketAddr::new(ip, u16::from_le_bytes(port)));
    }
    Ok(addrs)
}

/// A chunk server listening on its own tasks of the runtime it was started on.
pub struct ChunkServer {
    pub addr: SocketAddr,
    /// The address the server accepts streams at on each of its data NICs, in the NICs' order,
    /// which its answer to each stream's hello lists: none of fewer than two NICs with an address
    /// of `addr`'s family.
    pub data_addrs: Vec<SocketAddr>,
    arms: Arc<Arms>,
    accepts: Vec<JoinHandle<()>>,
}

impl ChunkServer {
    pub async fn start(bind: &str) -> io::Result<Self> {
        Self::start_on_nics(bind, &[]).await
    }

    /// [`Self::start`] that also accepts streams at the address of each of `nics`, a host's data
    /// NICs, of `bind`'s family, when two or more NICs have one: on the NIC's address, a port of
    /// its own, unless `bind` is that address or the unspecified one, which accepts there already.
    pub async fn start_on_nics(bind: &str, nics: &[Nic]) -> io::Result<Self> {
        Self::listen(TcpListener::bind(bind).await?, nics)
    }

    /// A server on `listener`, already bound, and on `nics` as [`Self::start_on_nics`] listens;
    /// called within a tokio runtime.
    pub fn from_std(listener: std::net::TcpListener, nics: &[Nic]) -> io::Result<Self> {
        listener.set_nonblocking(true)?;
        Self::listen(TcpListener::from_std(listener)?, nics)
    }

    fn listen(listener: TcpListener, nics: &[Nic]) -> io::Result<Self> {
        let addr = listener.local_addr()?;
        let mut listeners = vec![listener];
        let mut data_addrs = Vec::new();
        for (ip, _) in data_ips(nics, addr.is_ipv4()) {
            if addr.ip().is_unspecified() || addr.ip() == ip {
                data_addrs.push(SocketAddr::new(ip, addr.port()));
                continue;
            }
            let on_nic = std::net::TcpListener::bind(SocketAddr::new(ip, 0))?;
            on_nic.set_nonblocking(true)?;
            let on_nic = TcpListener::from_std(on_nic)?;
            data_addrs.push(on_nic.local_addr()?);
            listeners.push(on_nic);
        }
        let arms = Arc::new(Arms {
            warm: crate::agent::random(),
            ..Arms::default()
        });
        let answer: Arc<[u8]> = hello_answer(&data_addrs).into();
        let mut accepts: Vec<JoinHandle<()>> = (listeners.into_iter())
            .map(|l| {
                let (arms, answer) = (arms.clone(), answer.clone());
                tokio::spawn(async move {
                    while let Ok((conn, _)) = l.accept().await {
                        let _ = conn.set_nodelay(true);
                        tokio::spawn(serve(conn, arms.clone(), answer.clone()));
                    }
                })
            })
            .collect();
        let swept = Arc::downgrade(&arms);
        accepts.push(tokio::spawn(async move {
            loop {
                tokio::time::sleep(IDLE_SWEEP).await;
                let Some(arms) = swept.upgrade() else {
                    return;
                };
                arms.reap(Instant::now());
            }
        }));
        Ok(Self {
            addr,
            data_addrs,
            arms,
            accepts,
        })
    }

    /// Lends `bytes` to one pull of `uuid` that gives `token`, until `deadline`, replacing an
    /// earlier arm of `uuid` (a consumer's retry). Drops the arms past their deadline.
    pub fn arm(&self, uuid: u64, token: Token, bytes: Lent, deadline: Instant) {
        self.arm_uses(uuid, token, bytes, deadline, 1);
    }

    /// [`Self::arm`] for `uses` pulls of the whole of `bytes`: the arm is consumed once that many
    /// times its bytes have been taken.
    pub fn arm_uses(&self, uuid: u64, token: Token, bytes: Lent, deadline: Instant, uses: u32) {
        self.insert(uuid, token, bytes, deadline, uses, None, None);
    }

    /// [`Self::arm_uses`] of bytes their lender may take back, armed with `sum`, if given: once
    /// `stop` is set, each stripe of them being sent stops mid-stripe, its stream closed, and
    /// lets go of `bytes`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn arm_stoppable(
        &self,
        uuid: u64,
        token: Token,
        bytes: Lent,
        deadline: Instant,
        uses: u32,
        stop: watch::Receiver<bool>,
        sum: Option<Sum>,
    ) {
        self.insert(uuid, token, bytes, deadline, uses, Some(stop), sum);
    }

    #[allow(clippy::too_many_arguments)]
    fn insert(
        &self,
        uuid: u64,
        token: Token,
        bytes: Lent,
        deadline: Instant,
        uses: u32,
        stop: Option<watch::Receiver<bool>>,
        sum: Option<Sum>,
    ) {
        let left = slice(&bytes).len() as u64 * u64::from(uses);
        let arm = Arm {
            token,
            bytes,
            deadline,
            left,
            in_flight: 0,
            whole: left,
            generation: 0,
            stop,
            sum,
        };
        let old = self.arms.table.lock().unwrap().insert(uuid, arm);
        // The replaced arm's bytes are let go outside the lock.
        drop(old);
        self.arms.armed.notify_waiters();
    }

    /// Takes one whole use of arm `uuid`, of `len` bytes, for `token` within this process, as a
    /// pull of all of it would: whether the arm served it.
    pub(crate) fn take_whole(&self, uuid: u64, token: &Token, len: u64) -> bool {
        match self.arms.take(uuid, token, 0, len) {
            Taken::Bytes(_, _, held) => {
                held.commit();
                true
            }
            taken => matches!(taken, Taken::Status(OK)),
        }
    }

    /// Whether `uuid` was armed and not yet consumed; a request for it is refused from now.
    pub fn disarm(&self, uuid: u64) -> bool {
        let arm = self.arms.table.lock().unwrap().remove(uuid);
        // A request waiting for the uuid is refused now, not when another uuid is armed.
        self.arms.armed.notify_waiters();
        arm.is_some()
    }

    /// Takes arm `uuid` back, if it is live, and lets go of its bytes. A request for it from now
    /// on waits for its next arm, as for one never made; unless a pull has taken some of its
    /// bytes, when it is refused, as after [`Self::disarm`], until it is armed again.
    pub(crate) fn withdraw(&self, uuid: u64) {
        let arm = {
            let mut table = self.arms.table.lock().unwrap();
            let arm = table.live.remove(&uuid);
            if arm
                .as_ref()
                .is_some_and(|a| a.left < a.whole || a.in_flight > 0)
            {
                table.mark_gone(uuid, Instant::now());
            }
            arm
        };
        drop(arm);
    }

    /// The live arms, once those past their deadline are dropped.
    pub fn armed(&self) -> usize {
        let mut table = self.arms.table.lock().unwrap();
        table.expire();
        table.live.len()
    }

    /// Bytes of stripes sent since the server started.
    pub fn sent_bytes(&self) -> u64 {
        self.arms.sent.get().values().sum()
    }

    /// [`Self::sent_bytes`] by the local address of the streams that sent them.
    pub fn sent_by_addr(&self) -> HashMap<IpAddr, u64> {
        self.arms.sent.get()
    }

    /// The token of the server's warm-up arm ([`ChunkClient::warm_up`]).
    pub fn warm_token(&self) -> Token {
        self.arms.warm
    }

    /// The streams open now.
    #[cfg(test)]
    fn open_streams(&self) -> usize {
        self.arms.conns.lock().unwrap().len()
    }

    /// Bytes of the warm-up arm sent since the server started, which are not counted in
    /// [`Self::sent_bytes`].
    pub fn warmed_bytes(&self) -> u64 {
        self.arms.warmed.load(Ordering::Relaxed)
    }
}

impl Drop for ChunkServer {
    fn drop(&mut self) {
        for accept in &self.accepts {
            accept.abort();
        }
    }
}

/// Closes `conn` once its peer has, draining what the peer sends meanwhile: a stream closed with
/// bytes unread is reset, which can discard an answer before the peer has read it.
pub(crate) async fn close_after_peer(mut conn: TcpStream) {
    if conn.shutdown().await.is_ok() {
        let _ = tokio::io::copy(&mut conn, &mut tokio::io::sink()).await;
    }
}

/// Answers `conn`'s hello with `answer`, then its requests in turn until it closes; refuses a
/// client of another wire version.
async fn serve(mut conn: TcpStream, arms: Arc<Arms>, answer: Arc<[u8]>) {
    let Ok(local) = conn.local_addr() else {
        return;
    };
    let mut hello = [0u8; HELLO_BYTES];
    if conn.read_exact(&mut hello).await.is_err() {
        return;
    }
    if hello != HELLO {
        let mut answer = [WIRE_MISMATCH; 5];
        answer[1..].copy_from_slice(&WIRE_VERSION.to_le_bytes());
        if conn.write_all(&answer).await.is_ok() {
            close_after_peer(conn).await;
        }
        return;
    }
    if conn.write_all(&answer).await.is_err() {
        return;
    }
    let open = arms.open_conn();
    let mut req = [0u8; REQUEST_BYTES];
    loop {
        open.idle();
        let read = tokio::select! {
            r = conn.read_exact(&mut req) => r.is_ok(),
            () = open.closed() => false,
        };
        if !read {
            return;
        }
        open.busy();
        let uuid = u64::from_le_bytes(req[0..8].try_into().unwrap());
        let token: Token = req[8..24].try_into().unwrap();
        let offset = u64::from_le_bytes(req[24..32].try_into().unwrap());
        let len = u64::from_le_bytes(req[32..40].try_into().unwrap());
        if offset == WATCH_ASK && len == 0 {
            if !answer_watch(&mut conn, &arms, uuid, &token).await {
                return;
            }
            continue;
        }
        if offset == PUSH_ASK && len == 0 {
            if !push::answer_push(&mut conn, &arms, uuid, &token).await {
                return;
            }
            continue;
        }
        if offset == warm::WARM_ASK && uuid == warm::WARM_UUID {
            if !warm::answer_warm(&mut conn, &arms, &token, len).await {
                return;
            }
            continue;
        }
        let taken = loop {
            // Registered before the look at the table, so that an arm made between the two
            // still wakes it.
            let armed = arms.armed.notified();
            tokio::pin!(armed);
            armed.as_mut().enable();
            match arms.take(uuid, &token, offset, len) {
                Taken::Unarmed => {}
                taken => break taken,
            }
            // A client sends nothing more until answered: a read ends only when the stream
            // closes (the client's deadline) or breaks the protocol.
            let mut probe = [0u8; 1];
            tokio::select! {
                _ = &mut armed => {}
                _ = conn.read(&mut probe) => return,
            }
        };
        let sent = match taken {
            Taken::Unarmed => unreachable!("waited for"),
            Taken::Bytes(bytes, stop, held) => {
                let part = &slice(&bytes)[offset as usize..(offset + len) as usize];
                let send = async {
                    conn.write_all(&[OK]).await?;
                    conn.write_all(part).await
                };
                let sent = tokio::select! {
                    // A stripe sent whole is answered, even once its lender takes it back: its
                    // stream is closed only mid-stripe, which fails the stripe at the client.
                    biased;
                    sent = send => sent,
                    // The lender has taken the bytes back: the stripe ends unsent, its stream
                    // closed.
                    () = stopped(stop) => return,
                };
                if sent.is_ok() {
                    arms.sent.add(local.ip(), len);
                    held.commit();
                }
                sent
            }
            Taken::Status(status) => conn.write_all(&[status]).await,
            Taken::Sum(sum) => {
                let mut answer = [0u8; 1 + SUM_BYTES];
                answer[1..].copy_from_slice(&sum_bytes(sum));
                conn.write_all(&answer).await
            }
        };
        if sent.is_err() {
            return;
        }
    }
}

/// Answers a watch of `n` uuids under `token` on `conn`, once one of them is armed or refused:
/// whether `conn` serves further requests.
async fn answer_watch(conn: &mut TcpStream, arms: &Arms, n: u64, token: &Token) -> bool {
    let Some(uuids) = push::read_uuids(conn, n).await else {
        return false;
    };
    let rows = loop {
        // Registered before the look at the table, so that an arm made between the two still
        // wakes it.
        let armed = arms.armed.notified();
        tokio::pin!(armed);
        armed.as_mut().enable();
        let rows = arms.watch(&uuids, token);
        if !rows.is_empty() {
            break rows;
        }
        // A client sends nothing more until answered, as for a wait for one arm.
        let mut probe = [0u8; 1];
        tokio::select! {
            _ = &mut armed => {}
            _ = conn.read(&mut probe) => return false,
        }
    };
    conn.write_all(&push::watch_frame(&rows)).await.is_ok()
}

/// Resolves once `stop`, if given, is set; never if its sender goes unset.
async fn stopped(stop: Option<watch::Receiver<bool>>) {
    if let Some(mut stop) = stop {
        if stop.wait_for(|&s| s).await.is_ok() {
            return;
        }
    }
    std::future::pending().await
}

/// A bound on the bytes of copies a server lends at once: a copy reserves its bytes before it is
/// made, and its [`Reservation`], lent with it, gives them back once its arm is consumed,
/// replaced, disarmed or expired.
pub struct Window {
    capacity: u64,
    state: Mutex<WindowState>,
    freed: Condvar,
}

#[derive(Default)]
struct WindowState {
    used: u64,
    peak: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum WindowError {
    #[error("a copy of {bytes} bytes is larger than the send window's {capacity}")]
    TooLarge { bytes: u64, capacity: u64 },
    #[error("the send window had no room for {bytes} bytes by the deadline")]
    Deadline { bytes: u64 },
}

/// Bytes held in a [`Window`] until dropped.
pub struct Reservation {
    window: Arc<Window>,
    bytes: u64,
}

impl Window {
    pub fn new(capacity: u64) -> Arc<Self> {
        Arc::new(Self {
            capacity,
            state: Mutex::default(),
            freed: Condvar::new(),
        })
    }

    /// Reserves `bytes`, waiting for room until `deadline`.
    pub fn reserve(
        self: &Arc<Self>,
        bytes: u64,
        deadline: std::time::Instant,
    ) -> Result<Reservation, WindowError> {
        if bytes > self.capacity {
            return Err(WindowError::TooLarge {
                bytes,
                capacity: self.capacity,
            });
        }
        let mut st = self.state.lock().unwrap();
        while st.used + bytes > self.capacity {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return Err(WindowError::Deadline { bytes });
            }
            st = self.freed.wait_timeout(st, left).unwrap().0;
        }
        st.used += bytes;
        st.peak = st.peak.max(st.used);
        Ok(Reservation {
            window: self.clone(),
            bytes,
        })
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// The bytes reserved now.
    pub fn used(&self) -> u64 {
        self.state.lock().unwrap().used
    }

    /// The most bytes reserved at once.
    pub fn peak(&self) -> u64 {
        self.state.lock().unwrap().peak
    }
}

impl Reservation {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.window.state.lock().unwrap().used -= self.bytes;
        self.window.freed.notify_all();
    }
}

/// The threads of a runtime, by Linux thread id, whose CPU time is summed: the transport's
/// receive and send threads, whose cost a busy host pays beside its own work.
#[derive(Default)]
pub struct ThreadCpu {
    tids: Mutex<Vec<libc::pid_t>>,
}

impl ThreadCpu {
    /// Counts the calling thread.
    pub fn record(&self) {
        // SAFETY: gettid has no preconditions. Through syscall, since glibc's wrapper (2.30) is
        // newer than the glibc the bundled binaries are built against (2.28).
        let tid = unsafe { libc::syscall(libc::SYS_gettid) } as libc::pid_t;
        self.tids.lock().unwrap().push(tid);
    }

    /// The user and system CPU seconds of the counted threads still running.
    pub fn seconds(&self) -> f64 {
        // SAFETY: sysconf has no preconditions.
        let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) } as f64;
        let tids = self.tids.lock().unwrap().clone();
        let mut total = 0u64;
        for tid in tids {
            let Ok(stat) = std::fs::read_to_string(format!("/proc/self/task/{tid}/stat")) else {
                continue;
            };
            // The fields after the command's closing parenthesis start at the third, the
            // state; utime and stime are the 14th and 15th.
            let rest = &stat[stat.rfind(')').expect("a stat line names its command") + 2..];
            let fields: Vec<&str> = rest.split(' ').collect();
            total += fields[11].parse::<u64>().unwrap() + fields[12].parse::<u64>().unwrap();
        }
        total as f64 / ticks
    }
}

/// A caller's buffer a pull writes, kept alive by the pull until it ends.
pub trait Dest: Send + 'static {
    fn bytes(&mut self) -> &mut [u8];

    /// The NUMA node of the buffer's memory, if known: by default, the node most of its resident
    /// pages are on, none if none is.
    fn node(&mut self) -> Option<u32> {
        let bytes = self.bytes();
        crate::topology::node_of(bytes.as_ptr() as usize, bytes.len() as u64)
    }
}

impl Dest for Vec<u8> {
    fn bytes(&mut self) -> &mut [u8] {
        self
    }
}

/// A path the stripes to a server take: from a local address to one of the server's, and its idle
/// streams, kept for the next stripe.
struct Route {
    /// The local address the route's streams leave from, if bound.
    from: Option<IpAddr>,
    to: String,
    /// The NUMA node of the local NIC the route leaves from, if known.
    node: Option<u32>,
    idle: Kept,
}

/// The streams to one server: at most `streams` at once carrying stripes, over its routes; and the
/// streams of the waits for arms, one a wait or subscription ([`push`]), from `bind` to `addr`,
/// idle ones kept for the next wait.
struct Peer {
    addr: String,
    bind: Option<IpAddr>,
    /// The client's data NICs ([`ChunkClient::with_nics`]).
    nics: Arc<[Nic]>,
    /// The stripes' routes, set by the server's answer to the first stream's hello: one per pair
    /// of the client's and the server's data NICs, or else one, from `bind` to `addr`.
    routes: OnceLock<Vec<Route>>,
    /// The route the next pull to a destination of no known node starts at, modulo the routes.
    turn: AtomicUsize,
    received: Arc<ByAddr>,
    crc_time: Arc<CrcTime>,
    permits: Arc<Semaphore>,
    idle_waits: Kept,
    /// The gaps at which the server's idle streams, of stripes and of waits, were used again.
    gaps: Reuse,
    /// The bound on the bytes pulled from the server and not landed, if the client has one.
    window: Option<PullWindow>,
    /// A moving average of the round trip to the server, in microseconds, from the streams opened
    /// to it: 0 before the first.
    rtt_us: AtomicU64,
    /// A moving average of the rate at which a stripe's bytes landed, in bytes a second: 0 before
    /// the first stripe landed.
    rate: AtomicU64,
    /// When the last probe of the server's arms ended, and whether it found the arm live: the
    /// stripes that failed before it share its answer. Held while a probe runs.
    recovery: tokio::sync::Mutex<Option<(Instant, bool)>>,
    /// The retries of all the client's stripes.
    retries: Arc<AtomicU64>,
}

/// A new stream to `addr`, from `bind` if given.
async fn open(addr: &str, bind: Option<IpAddr>) -> io::Result<TcpStream> {
    let c = match bind {
        None => TcpStream::connect(addr).await?,
        Some(ip) => {
            let to = (tokio::net::lookup_host(addr).await?)
                .find(|a| a.is_ipv4() == ip.is_ipv4())
                .ok_or_else(|| {
                    let e = format!("{addr} has no address of {ip}'s family");
                    io::Error::new(io::ErrorKind::AddrNotAvailable, e)
                })?;
            let socket = if ip.is_ipv4() {
                TcpSocket::new_v4()?
            } else {
                TcpSocket::new_v6()?
            };
            socket.bind(SocketAddr::new(ip, 0))?;
            socket.connect(to).await?
        }
    };
    c.set_nodelay(true)?;
    Ok(c)
}

/// Asks arm `uuid` for its sum on `conn`: once it is there, the sum it was armed with, if any;
/// `None` too of a server that keeps no sums.
async fn ask_sum(conn: &mut TcpStream, uuid: u64, token: &Token) -> Result<Option<Sum>, PullError> {
    match ask(conn, uuid, token, SUM_ASK, 0).await {
        Ok(()) => {
            let mut sum = [0u8; SUM_BYTES];
            conn.read_exact(&mut sum).await?;
            Ok(sum_of_bytes(&sum))
        }
        Err(PullError::OutOfRange { .. }) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Sends the request for stripe `offset`+`len` of arm `uuid` on `conn` and reads its status.
async fn ask(
    conn: &mut TcpStream,
    uuid: u64,
    token: &Token,
    offset: u64,
    len: u64,
) -> Result<(), PullError> {
    let mut req = [0u8; REQUEST_BYTES];
    req[0..8].copy_from_slice(&uuid.to_le_bytes());
    req[8..24].copy_from_slice(token);
    req[24..32].copy_from_slice(&offset.to_le_bytes());
    req[32..40].copy_from_slice(&len.to_le_bytes());
    conn.write_all(&req).await?;
    let mut status = [0u8; 1];
    conn.read_exact(&mut status).await?;
    match status[0] {
        OK => Ok(()),
        REFUSED => Err(PullError::Refused),
        _ => Err(PullError::OutOfRange { offset, len }),
    }
}

impl Peer {
    /// A new stream to the server's address `to`, from `from` if given, its hello sent and
    /// answered; the first answer sets the routes.
    async fn open(&self, from: Option<IpAddr>, to: &str) -> Result<TcpStream, PullError> {
        let t0 = Instant::now();
        let mut c = open(to, from).await?;
        c.write_all(&HELLO).await?;
        let listed = read_hello_answer(&mut c, to).await?;
        self.routes.get_or_init(|| self.routes_to(listed));
        // A connection and a hello with its answer are two round trips.
        average(&self.rtt_us, (t0.elapsed() / 2).as_micros() as u64);
        Ok(c)
    }

    /// The routes to a server that lists `listed` as its data addresses: from the address of
    /// the client's k-th data NIC to the k-th of `listed`, if each end has two or more; else
    /// the one from `bind` to `addr`.
    fn routes_to(&self, listed: Vec<SocketAddr>) -> Vec<Route> {
        let v4 = listed.first().is_none_or(SocketAddr::is_ipv4);
        let local = data_ips(&self.nics, v4);
        if local.is_empty() || listed.is_empty() {
            let route = Route {
                from: self.bind,
                to: self.addr.clone(),
                node: None,
                idle: Mutex::default(),
            };
            return vec![route];
        }
        (local.into_iter().zip(listed))
            .map(|((from, node), to)| Route {
                from: Some(from),
                to: to.to_string(),
                node,
                idle: Mutex::default(),
            })
            .collect()
    }

    /// The stripes' routes, set once a stream to the server opened.
    fn routes(&self) -> &[Route] {
        self.routes.get().expect("a stream to the server opened")
    }

    /// An idle stream of `route`, which the server may have closed since it was kept, or a new
    /// one; whether it was kept.
    async fn stripe_stream(&self, route: &Route) -> Result<(TcpStream, bool), PullError> {
        let kept = reuse(&route.idle, &self.gaps);
        match kept {
            Some(c) => Ok((c, true)),
            None => Ok((self.open(route.from, &route.to).await?, false)),
        }
    }

    /// Returns once arm `uuid` is there for `token`, over a stream outside the stripes' bound: a
    /// pull's stripes wait for nothing, so a pull before its arm never holds a stream that a pull
    /// of an arm already there needs. If `sum`, asks for the sum the arm was armed with
    /// (`SUM_ASK`) and returns it; else waits as a server or relay that knows no sums answers, and
    /// returns `None`. A stream that fails, or whose wait is dropped, is closed rather than kept.
    async fn armed(&self, uuid: u64, token: &Token, sum: bool) -> Result<Option<Sum>, PullError> {
        let (mut conn, pooled) = self.wait_stream().await?;
        let mut asked = Self::ask_armed(&mut conn, uuid, token, sum).await;
        if pooled && matches!(asked, Err(PullError::Io(_))) {
            conn = self.open(self.bind, &self.addr).await?;
            asked = Self::ask_armed(&mut conn, uuid, token, sum).await;
        }
        let got = asked?;
        keep(&self.idle_waits, conn);
        Ok(got)
    }

    async fn ask_armed(
        conn: &mut TcpStream,
        uuid: u64,
        token: &Token,
        sum: bool,
    ) -> Result<Option<Sum>, PullError> {
        if sum {
            return ask_sum(conn, uuid, token).await;
        }
        ask(conn, uuid, token, 0, 0).await?;
        Ok(None)
    }

    /// An idle stream for a wait, which the server may have closed since it was kept, or a new
    /// one.
    async fn wait_stream(&self) -> Result<(TcpStream, bool), PullError> {
        let kept = reuse(&self.idle_waits, &self.gaps);
        match kept {
            Some(c) => Ok((c, true)),
            None => Ok((self.open(self.bind, &self.addr).await?, false)),
        }
    }

    /// The arms of `uuids` under `token` as the server's answer to a watch of them gives them, once
    /// one is armed or refused, on a wait's stream.
    async fn watch(
        &self,
        uuids: &[u64],
        token: &Token,
    ) -> Result<Vec<(usize, Watched)>, PullError> {
        let (mut conn, pooled) = self.wait_stream().await?;
        let mut req = Vec::with_capacity(REQUEST_BYTES + 8 * uuids.len());
        req.extend_from_slice(&(uuids.len() as u64).to_le_bytes());
        req.extend_from_slice(token);
        req.extend_from_slice(&WATCH_ASK.to_le_bytes());
        req.extend_from_slice(&0u64.to_le_bytes());
        for u in uuids {
            req.extend_from_slice(&u.to_le_bytes());
        }
        let mut status = [0u8; 1];
        let mut first = send_and_read(&mut conn, &req, &mut status).await;
        if pooled && first.is_err() {
            conn = self.open(self.bind, &self.addr).await?;
            first = send_and_read(&mut conn, &req, &mut status).await;
        }
        first?;
        match status[0] {
            OK => {}
            REFUSED => return Err(PullError::Refused),
            _ => {
                let (offset, len) = (WATCH_ASK, 0);
                return Err(PullError::OutOfRange { offset, len });
            }
        }
        let mut count = [0u8; 4];
        conn.read_exact(&mut count).await?;
        let mut rows = vec![0u8; u32::from_le_bytes(count) as usize * WATCH_ROW_BYTES];
        conn.read_exact(&mut rows).await?;
        keep(&self.idle_waits, conn);
        let row = |r: &[u8; WATCH_ROW_BYTES]| {
            let (k, w) = push::watch_row(r);
            (k as usize, w)
        };
        let (whole, _) = rows.as_chunks::<WATCH_ROW_BYTES>();
        Ok(whole.iter().map(row).collect())
    }

    /// Fills `part` with the arm's bytes at `offset` over one stream of route `route`, held by
    /// `_permit`, and returns the stream's local address and, if `crc`, the bytes' CRC-32C, taken
    /// of each piece of `CRC_PIECE_BYTES` as it lands. A stream that fails, or whose stripe is
    /// dropped unfinished, is closed rather than kept.
    ///
    /// A stripe whose established stream fails is asked for again, up to `STRIPE_TRIES` attempts
    /// and while `deadline` leaves it time, once a probe has found its arm live at the server: the
    /// server counts a stripe's bytes sent only once its send has returned. A pooled stream that
    /// fails before its stripe's answer is replaced once without an attempt counted, as one the
    /// server closed while idle. An attempt answered `OUT_OF_RANGE` after one has failed, as the
    /// arm still holds the failed attempt's bytes, counts as that failure.
    #[allow(clippy::too_many_arguments)]
    async fn stripe(
        &self,
        route: usize,
        uuid: u64,
        token: &Token,
        offset: u64,
        part: &mut [u8],
        _permit: OwnedSemaphorePermit,
        crc: bool,
        deadline: Instant,
    ) -> Result<Landed, PullError> {
        let route = &self.routes()[route];
        let len = part.len() as u64;
        let (mut retries, mut wasted) = (0, 0);
        let (mut cut, mut replaced, mut probed) = (None, false, None);
        loop {
            let (mut conn, pooled) = match probed.take() {
                Some(conn) => (conn, false),
                None => self.stripe_stream(route).await?,
            };
            let t0 = Instant::now();
            let mut read = 0;
            let got = self
                .fetch(&mut conn, uuid, token, offset, part, crc, &mut read)
                .await;
            let (error, answered) = match got {
                Ok(crc) => {
                    average(&self.rate, (len as f64 / t0.elapsed().as_secs_f64()) as u64);
                    let local = conn.local_addr()?.ip();
                    self.received.add(local, len);
                    keep(&route.idle, conn);
                    return Ok(Landed {
                        local,
                        crc,
                        retries,
                        wasted,
                    });
                }
                Err(Failed { error, answered }) => (error, answered),
            };
            match error {
                PullError::Io(e) => cut = Some(e),
                // The arm may still hold the bytes of an earlier attempt at this stripe, whose
                // failure is then the stripe's.
                PullError::OutOfRange { .. } if cut.is_some() => {}
                error => return Err(error),
            }
            let failed_at = Instant::now();
            wasted += read as u64;
            if pooled && !answered && !replaced {
                replaced = true;
                probed = Some(self.open(route.from, &route.to).await?);
                continue;
            }
            retries += 1;
            let again = retries < STRIPE_TRIES && self.time_for_another(len, deadline, retries);
            let probe = if again {
                self.recover(route, uuid, token, failed_at).await
            } else {
                None
            };
            let Some(conn) = probe else {
                return Err(PullError::Io(cut.expect("an attempt failed on its stream")));
            };
            probed = Some(conn);
            self.retries.fetch_add(1, Ordering::Relaxed);
            if retries > 1 {
                tokio::time::sleep(self.backoff(retries, deadline)).await;
            }
        }
    }

    /// Asks for stripe `offset`+`len` of the arm on `conn`, and reads its bytes into `part`: their
    /// CRC-32C if `crc`. `read` counts the bytes landed.
    #[allow(clippy::too_many_arguments)]
    async fn fetch(
        &self,
        conn: &mut TcpStream,
        uuid: u64,
        token: &Token,
        offset: u64,
        part: &mut [u8],
        crc: bool,
        read: &mut usize,
    ) -> Result<Option<u32>, Failed> {
        let asked = ask(conn, uuid, token, offset, part.len() as u64).await;
        asked.map_err(|error| Failed {
            error,
            answered: false,
        })?;
        let body = async {
            if !crc {
                read_counting(conn, part, read).await?;
                return Ok(None);
            }
            let mut sum = 0;
            for piece in part.chunks_mut(CRC_PIECE_BYTES) {
                read_counting(conn, piece, read).await?;
                sum = self
                    .crc_time
                    .timed(|| crate::sums::crc32c_append(sum, piece));
            }
            Ok(Some(sum))
        };
        body.await.map_err(|e: io::Error| Failed {
            error: e.into(),
            answered: true,
        })
    }

    /// Whether a stripe of `len` bytes that has failed `failures` times may be asked for again by
    /// `deadline`: one retry with no rate of the server's to judge by, else if at least twice the
    /// time its bytes take at the rate the server's stripes have landed at is left.
    fn time_for_another(&self, len: u64, deadline: Instant, failures: u32) -> bool {
        let rate = self.rate.load(Ordering::Relaxed);
        if rate == 0 {
            return failures <= 1;
        }
        let expected = Duration::from_secs_f64(len as f64 / rate as f64);
        deadline.saturating_duration_since(Instant::now()) >= 2 * expected
    }

    /// How long the `failures`-th retry of a stripe waits: a random time up to twice the server's
    /// round trip for each retry before it, and up to an eighth of the time left.
    fn backoff(&self, failures: u32, deadline: Instant) -> Duration {
        let rtt = Duration::from_micros(self.rtt_us.load(Ordering::Relaxed))
            .max(Duration::from_millis(1));
        let most = (rtt * 2u32.pow(failures - 1))
            .min(deadline.saturating_duration_since(Instant::now()) / 8);
        let unit = crate::agent::random::<8>();
        most.mul_f64(u64::from_le_bytes(unit) as f64 / u64::MAX as f64)
    }

    /// A new stream of `route`, if arm `uuid` is live at the server after a stripe's stream failed
    /// at `failed_at`: the stream that carried the probe, if this call made one. `None` if the
    /// server refused the arm, did not answer within eight of its round trips, or could not be
    /// reached. The stripes that failed from a probe's bound before a probe ended until it ended
    /// share its answer, a live arm meaning a server that kept its arms, and an unreachable
    /// server meaning one for all of them; a refusal is of the arm probed alone.
    async fn recover(
        &self,
        route: &Route,
        uuid: u64,
        token: &Token,
        failed_at: Instant,
    ) -> Option<TcpStream> {
        let rtt = Duration::from_micros(self.rtt_us.load(Ordering::Relaxed));
        let bound = (8 * rtt).clamp(PROBE_MIN, PROBE_MAX);
        let mut last = self.recovery.lock().await;
        if let Some((at, live)) = *last {
            if at + bound >= failed_at {
                drop(last);
                return match live {
                    true => self.open(route.from, &route.to).await.ok(),
                    false => None,
                };
            }
        }
        let probe = async {
            let mut conn = self.open(route.from, &route.to).await?;
            ask(&mut conn, uuid, token, 0, 0).await?;
            Ok::<_, PullError>(conn)
        };
        match tokio::time::timeout(bound, probe).await {
            Ok(Ok(conn)) => {
                *last = Some((Instant::now(), true));
                Some(conn)
            }
            // The server answered, for this arm only.
            Ok(Err(PullError::Refused | PullError::OutOfRange { .. })) => None,
            _ => {
                *last = Some((Instant::now(), false));
                None
            }
        }
    }
}

/// How an attempt at a stripe failed: with `error`, before or after the server answered the
/// request with `OK`.
struct Failed {
    error: PullError,
    answered: bool,
}

/// What a stripe landed: the local address of its last stream, its CRC-32C if one was taken, the
/// attempts after the first that ended in failure, and the bytes those attempts landed.
struct Landed {
    local: IpAddr,
    crc: Option<u32>,
    retries: u32,
    wasted: u64,
}

/// Sends `req` on `conn` and reads the answer's first bytes into `head`.
async fn send_and_read(conn: &mut TcpStream, req: &[u8], head: &mut [u8]) -> io::Result<()> {
    conn.write_all(req).await?;
    conn.read_exact(head).await?;
    Ok(())
}

/// Fills `buf` from `conn`, adding the bytes of each read to `read`.
async fn read_counting(conn: &mut TcpStream, buf: &mut [u8], read: &mut usize) -> io::Result<()> {
    let mut at = 0;
    while at < buf.len() {
        let n = conn.read(&mut buf[at..]).await?;
        if n == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        at += n;
        *read += n;
    }
    Ok(())
}

/// Moves `average` a quarter of the way to `sample`; sets it to `sample` if it holds none.
fn average(average: &AtomicU64, sample: u64) {
    let old = average.load(Ordering::Relaxed);
    let new = if old == 0 {
        sample
    } else {
        old - old / 4 + sample / 4
    };
    average.store(new.max(1), Ordering::Relaxed);
}

impl Peer {
    fn holds_streams(&self) -> bool {
        let routes = self.routes.get().map_or(&[][..], Vec::as_slice);
        let idle = routes.iter().any(|r| !r.idle.lock().unwrap().is_empty());
        idle || !self.idle_waits.lock().unwrap().is_empty()
    }
}

/// Closes the streams of `peers` that have been idle for longer than the gaps they have been
/// used again at allow, at `now`, and forgets the peers that no pull holds and that hold no
/// stream; how many streams were closed.
fn reap_peers(peers: &Mutex<HashMap<String, Arc<Peer>>>, now: Instant) -> usize {
    let mut peers = peers.lock().unwrap();
    let mut closed = 0;
    for peer in peers.values() {
        let limit = peer.gaps.limit();
        closed += reap(&peer.idle_waits, now, limit);
        for route in peer.routes.get().map_or(&[][..], Vec::as_slice) {
            closed += reap(&route.idle, now, limit);
        }
    }
    // A pull holds its peer, and `ChunkClient::peer` clones under this lock.
    peers.retain(|_, p| Arc::strong_count(p) > 1 || p.holds_streams());
    closed
}

/// Pulls chunks from chunk servers, `streams` streams of stripes at most to each and one more for
/// each wait for an arm and each batch's subscription to its arms, every chunk cut in stripes of
/// at least `MIN_STRIPE_BYTES`, one per stream. Cheap to clone: the clones share their streams.
#[derive(Clone)]
pub struct ChunkClient {
    streams: usize,
    bind: Option<IpAddr>,
    nics: Arc<[Nic]>,
    received: Arc<ByAddr>,
    crc_time: Arc<CrcTime>,
    peers: Arc<Mutex<HashMap<String, Arc<Peer>>>>,
    window: Option<u64>,
    retries: Arc<AtomicU64>,
    /// The servers the client pulls stripes from at once, at most [`sources_for`] its streams.
    sources: Arc<Sources>,
    /// Set once the task that closes idle streams has been started.
    sweeper: Arc<OnceLock<()>>,
}

impl ChunkClient {
    pub fn new(streams: usize) -> Self {
        Self::bound(streams, None)
    }

    /// [`Self::new`] whose streams leave from local address `bind`, if given.
    pub fn bound(streams: usize, bind: Option<IpAddr>) -> Self {
        assert!(streams > 0, "a client needs a stream");
        Self {
            streams,
            bind,
            nics: Arc::new([]),
            received: Arc::default(),
            crc_time: Arc::default(),
            peers: Arc::default(),
            window: None,
            retries: Arc::default(),
            sources: Sources::new(sources_for(streams)),
            sweeper: Arc::default(),
        }
    }

    /// The client whose pulls from a server that lists two or more data addresses (its answer to
    /// a stream's hello, [`ChunkServer::start_on_nics`]) spread their stripes over the pairs of
    /// `nics`, this host's data NICs in their order ([`crate::topology::Topology::nics`], by
    /// name), and the server's: the address of the k-th NIC to the server's k-th address. A pull
    /// starts at the pair whose NIC is on its destination's NUMA node ([`Dest::node`]), where
    /// that is known, and else at each pair in turn; the streams to each server are spread over
    /// the pairs evenly. With fewer than two of `nics`, or to a server that lists fewer than two
    /// addresses, the stripes leave from the bind address for the address pulled from.
    pub fn with_nics(mut self, nics: Vec<Nic>) -> Self {
        self.nics = nics.into();
        self
    }

    /// The client that has at most `bytes` pulled from one server and not landed, over all its
    /// pulls: a pull asks the server for the bytes of a part of itself only once the window has
    /// room for them, and gives the room back once the part has landed. A pull longer than the
    /// window is pulled in parts of at most the window, one after the other. The window counts
    /// in whole KiB: `bytes` is at least 1 KiB, rounded down.
    pub fn with_window(mut self, bytes: u64) -> Self {
        self.window = Some(bytes);
        self
    }

    /// Bytes of stripes received since the client was made, by the local address of the streams
    /// that received them.
    pub fn received_by_addr(&self) -> HashMap<IpAddr, u64> {
        self.received.get()
    }

    /// Seconds spent taking the CRC-32Cs of stripes as they landed since the client was made,
    /// summed over the threads that took them.
    pub(crate) fn crc_seconds(&self) -> f64 {
        self.crc_time.seconds()
    }

    /// The stripes asked for again since the client was made, after their stream failed.
    pub(crate) fn retries(&self) -> u64 {
        self.retries.load(Ordering::Relaxed)
    }

    /// The most servers the client pulls stripes from at once.
    pub fn sources(&self) -> usize {
        self.sources.most()
    }

    /// Has the client pull stripes from at most `most` servers at once, in place of
    /// [`sources_for`] its streams.
    #[cfg(any(test, feature = "python"))]
    pub(crate) fn set_sources(&self, most: usize) {
        self.sources.set_most(most);
    }

    /// The most servers the client has pulled stripes from at once.
    #[cfg(test)]
    pub(crate) fn sources_peak(&self) -> usize {
        self.sources.peak()
    }

    fn peer(&self, addr: &str) -> Arc<Peer> {
        self.sweeper.get_or_init(|| {
            let peers = Arc::downgrade(&self.peers);
            tokio::spawn(async move {
                loop {
                    tokio::time::sleep(IDLE_SWEEP).await;
                    let Some(peers) = peers.upgrade() else {
                        return;
                    };
                    reap_peers(&peers, Instant::now());
                }
            });
        });
        self.peers
            .lock()
            .unwrap()
            .entry(addr.to_string())
            .or_insert_with(|| {
                Arc::new(Peer {
                    addr: addr.to_string(),
                    bind: self.bind,
                    nics: self.nics.clone(),
                    routes: OnceLock::new(),
                    turn: AtomicUsize::new(0),
                    received: self.received.clone(),
                    crc_time: self.crc_time.clone(),
                    permits: Arc::new(Semaphore::new(self.streams)),
                    idle_waits: Mutex::default(),
                    gaps: Reuse::default(),
                    window: self.window.map(PullWindow::new),
                    rtt_us: AtomicU64::new(0),
                    rate: AtomicU64::new(0),
                    recovery: tokio::sync::Mutex::new(None),
                    retries: self.retries.clone(),
                })
            })
            .clone()
    }

    /// Opens the streams to the server `addr` that are not idle yet and keeps them idle for the
    /// pulls to take: one for a pull's wait for its arm, first, whose hello's answer gives the
    /// routes, then all at once `streams` for stripes, spread over the routes evenly. A pull's
    /// first chunk from `addr` then pays for no connection's setup. Fails as the first open that
    /// fails, keeping the streams that opened.
    pub async fn connect(&self, addr: &str) -> Result<(), PullError> {
        let peer = self.peer(addr);
        if peer.idle_waits.lock().unwrap().is_empty() {
            let c = peer.open(peer.bind, &peer.addr).await?;
            keep(&peer.idle_waits, c);
        }
        let routes = peer.routes();
        let n = routes.len();
        let opens: Vec<usize> = (0..n)
            .flat_map(|k| {
                let share = self.streams / n + usize::from(k < self.streams % n);
                let missing = share.saturating_sub(routes[k].idle.lock().unwrap().len());
                std::iter::repeat_n(k, missing)
            })
            .collect();
        let opened = (opens.iter()).map(|&k| peer.open(routes[k].from, &routes[k].to));
        let opened = futures::future::join_all(opened).await;
        let mut failed = None;
        for (&k, c) in opens.iter().zip(opened) {
            match c {
                Ok(c) => keep(&routes[k].idle, c),
                Err(e) => {
                    failed.get_or_insert(e);
                }
            }
        }
        failed.map_or(Ok(()), Err)
    }

    /// Returns once arm `uuid` is at the server `addr` for `token`, taking none of its bytes;
    /// refused once it is gone or under another token. The wait holds a stream of its own,
    /// outside the stripes' bound, until it ends or is dropped.
    pub async fn armed(&self, addr: &str, uuid: u64, token: Token) -> Result<(), PullError> {
        self.peer(addr).armed(uuid, &token, false).await.map(drop)
    }

    /// Returns once one of the arms of `uuids` under `token` at the server `addr` is armed or
    /// refused, with each that is then, by its index in `uuids`, taking none of their bytes: the
    /// server's answer to a watch of them, which a server that does not advertise watches
    /// (`Peer::arm_watch`) is not asked. The watch holds a wait's stream until it ends or is
    /// dropped.
    pub(crate) async fn watch_arms(
        &self,
        addr: &str,
        token: Token,
        uuids: &[u64],
    ) -> Result<Vec<(usize, Watched)>, PullError> {
        self.peer(addr).watch(uuids, &token).await
    }

    /// The streams kept for waits for arms at `addr`: as many as were held at once.
    #[cfg(test)]
    pub(crate) fn wait_streams(&self, addr: &str) -> usize {
        self.peer(addr).idle_waits.lock().unwrap().len()
    }

    /// The most bytes held in the window of the pulls from `addr` at once.
    #[cfg(test)]
    pub(crate) fn window_peak(&self, addr: &str) -> u64 {
        self.peer(addr).window.as_ref().expect("a window").peak()
    }

    /// Subscribes to the arms of `uuids` under `token` at the server `addr`: `ready[k]` of the
    /// result answers `uuids[k]` once it is armed or refused, or fails if the subscription's
    /// stream does. The subscription ends, its stream closed, when the result is dropped.
    pub(crate) fn push_arms(&self, addr: &str, token: Token, uuids: &[u64]) -> ArmsPushed {
        self.peer(addr).push_arms(token, uuids)
    }

    /// [`Self::armed`], with the sum the arm was armed with, if any, asked of the server.
    pub(crate) async fn armed_sum(
        &self,
        addr: &str,
        uuid: u64,
        token: Token,
    ) -> Result<Option<Sum>, PullError> {
        self.peer(addr).armed(uuid, &token, true).await
    }

    /// Lands the whole of arm `uuid` at the server `addr` in `dest` by `deadline`, and gives
    /// `dest` back with the outcome: on success, how long the pull waited for the arm to be at
    /// the server. Each stripe runs as a task of its own, so that a chunk's
    /// stripes are received on as many of the runtime's threads at once. Every stripe has ended,
    /// landed or been dropped with its stream, by the time this returns: nothing writes `dest`
    /// afterwards.
    pub async fn pull_into<D: Dest>(
        &self,
        addr: &str,
        uuid: u64,
        token: Token,
        dest: D,
        deadline: Instant,
    ) -> (D, Result<Duration, PullError>) {
        let never = std::future::pending();
        self.pull_into_or(addr, uuid, token, 0, dest, deadline, never)
            .await
    }

    /// [`Self::pull_into`] of the arm's bytes from `at`, as many as `dest` holds, ended as
    /// [`PullError::Stopped`] once `stop` resolves first, with every stripe ended as at the
    /// deadline. An arm read in parts is consumed once its parts have taken its every byte.
    #[allow(clippy::too_many_arguments)]
    pub async fn pull_into_or<D: Dest>(
        &self,
        addr: &str,
        uuid: u64,
        token: Token,
        at: u64,
        dest: D,
        deadline: Instant,
        stop: impl std::future::Future<Output = ()>,
    ) -> (D, Result<Duration, PullError>) {
        let wait = Arming::Wait { sum: false };
        let pulled = self.pull(addr, uuid, token, at, dest, deadline, stop, wait, false);
        let (dest, got) = pulled.await;
        (dest, got.map(|p| p.waited))
    }

    /// [`Self::pull_into_or`] that learns of its arm as `arming` says, and if `crc`, takes the
    /// bytes' CRC-32C: each stripe's as it lands, and the stripes' joined in order.
    #[allow(clippy::too_many_arguments)]
    async fn pull<D: Dest>(
        &self,
        addr: &str,
        uuid: u64,
        token: Token,
        at: u64,
        mut dest: D,
        deadline: Instant,
        stop: impl std::future::Future<Output = ()>,
        arming: Arming,
        crc: bool,
    ) -> (D, Result<Pulled, PullError>) {
        let peer = self.peer(addr);
        let node = dest.node();
        let shared = Arc::new(Shared(UnsafeCell::new(dest)));
        // SAFETY: no stripe's task exists yet, so this is the only access to the destination.
        let (base, len) = {
            let bytes = unsafe { (*shared.0.get()).bytes() };
            (bytes.as_mut_ptr() as usize, bytes.len())
        };
        // The pull's parts: the whole of it, or with a window, as many bytes as the window holds
        // at most, one part at a time.
        let part = peer
            .window
            .as_ref()
            .map_or(len, |w| len.min(w.most() as usize));
        let mut tasks: Vec<JoinHandle<_>> = Vec::new();
        let mut sizes: Vec<usize> = Vec::new();
        let mut awaited = 0;
        // Held from the arm's being there until every stripe has ended, below.
        let mut source = None;
        let pull = async {
            let asked = Instant::now();
            let sum = match arming {
                Arming::Wait { sum } => peer.armed(uuid, &token, sum).await?,
                Arming::Known(sum) => sum,
            };
            let waited = asked.elapsed();
            source = Some(self.sources.hold(addr).await);
            let routes = peer.routes().len();
            let on_node = |n| peer.routes().iter().position(|r| r.node == Some(n));
            let first = (node.and_then(on_node))
                .unwrap_or_else(|| peer.turn.fetch_add(1, Ordering::Relaxed) % routes);
            let mut crcs = Vec::new();
            let mut received = Vec::new();
            let mut retried = Retried::default();
            for start in (0..len).step_by(part.max(1)) {
                let in_part = part.min(len - start);
                // Reserved before the server is asked for a byte of the part, and held until the
                // part has landed.
                let _held = match &peer.window {
                    Some(w) => Some(w.reserve(in_part as u64).await),
                    None => None,
                };
                let stripe = in_part.div_ceil(self.streams).max(MIN_STRIPE_BYTES);
                for (k, offset) in (0..in_part).step_by(stripe).enumerate() {
                    let route = (first + k) % routes;
                    // Taken here, in the chunk's order, so that a chunk's stripes take the
                    // streams together, as one chunk at a time, and each chunk lands as soon as it
                    // can.
                    let permit = peer
                        .permits
                        .clone()
                        .acquire_owned()
                        .await
                        .expect("never closed");
                    let (peer, shared) = (peer.clone(), shared.clone());
                    let n = stripe.min(in_part - offset);
                    let offset = start + offset;
                    sizes.push(n);
                    tasks.push(tokio::spawn(async move {
                        // SAFETY: the stripes' ranges are disjoint parts of the destination, which
                        // `shared` keeps alive while this task lives.
                        let part = unsafe {
                            std::slice::from_raw_parts_mut((base + offset) as *mut u8, n)
                        };
                        let from = at + offset as u64;
                        let got = peer
                            .stripe(route, uuid, &token, from, part, permit, crc, deadline)
                            .await;
                        drop(shared);
                        got
                    }));
                }
                for task in &mut tasks[awaited..] {
                    let got = task
                        .await
                        .expect("a stripe's task neither panics nor is aborted here");
                    let n = sizes[awaited];
                    awaited += 1;
                    let Landed {
                        local,
                        crc: c,
                        retries,
                        wasted,
                    } = got?;
                    crcs.push((n, c));
                    received.push((local, n as u64));
                    retried.stripes += u64::from(retries > 0);
                    retried.attempts += u64::from(retries);
                    retried.bytes += wasted;
                }
            }
            let crc = crc.then(|| {
                let parts = crcs.into_iter().map(|(n, c)| (n, c.expect("summed")));
                crate::sums::crc32c_concat(parts)
            });
            Ok::<Pulled, PullError>(Pulled {
                waited,
                armed: sum,
                crc,
                received,
                retried,
            })
        };
        let out = tokio::select! {
            r = tokio::time::timeout_at(deadline, pull) => r.unwrap_or(Err(PullError::Deadline)),
            () = stop => Err(PullError::Stopped),
        };
        // The stripes still running after a failure or the deadline are stopped, and each is
        // waited for until its future, and its part of the destination, is dropped.
        for task in &tasks[awaited..] {
            task.abort();
        }
        for task in tasks.drain(awaited..) {
            let _ = task.await;
        }
        drop(source);
        let Ok(Shared(cell)) = Arc::try_unwrap(shared) else {
            unreachable!("every stripe's task has ended and dropped its hold on the destination")
        };
        (cell.into_inner(), out)
    }
}

/// How a pull learns that its arm is at the server.
enum Arming {
    /// It waits for the arm on a stream of its own, and asks for the arm's sum if `sum`.
    Wait { sum: bool },
    /// The arm is there already, armed with this sum, as a subscription ([`push`]) learned.
    Known(Option<Sum>),
}

/// What a pull learned: how long it waited for its arm, the sum the arm was armed with, if it
/// learned one, and the CRC-32C of the bytes as they landed, of a pull that took it.
#[derive(Debug)]
pub(crate) struct Pulled {
    pub(crate) waited: Duration,
    pub(crate) armed: Option<Sum>,
    pub(crate) crc: Option<u32>,
    /// The bytes of each stripe, by the local address of the stream that carried it.
    pub(crate) received: Vec<(IpAddr, u64)>,
    /// The stripes of the pull that were asked for again.
    pub(crate) retried: Retried,
}

/// The stripes of a pull that were asked for again after their stream failed: how many, how many
/// times in all, and the bytes the failed attempts landed, which the stripe's last attempt then
/// overwrote.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Retried {
    pub stripes: u64,
    pub attempts: u64,
    pub bytes: u64,
}

/// A pull's destination, shared by the tasks of its stripes, each writing a disjoint range of it.
struct Shared<D>(UnsafeCell<D>);

// SAFETY: the tasks sharing a destination write disjoint ranges of it through a pointer taken
// before any of them starts, and nothing else touches it until every one has ended.
unsafe impl<D: Send> Sync for Shared<D> {}

/// Deadlines from now, for callers that count in seconds.
pub fn after(seconds: f64) -> Instant {
    Instant::now() + Duration::from_secs_f64(seconds.max(0.0))
}

/// A span of registered memory a pull lands in.
struct SpanDest(Span);

impl Dest for SpanDest {
    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the engine hands each destination span to one move, which alone writes it.
        unsafe { self.0.bytes_mut() }
    }

    fn node(&mut self) -> Option<u32> {
        self.0.mem.node()
    }
}

/// The `tcp` backend: reads of a peer's arms into this process's host memory, each move a pull
/// of one arm or a part of it, that reports the CRC-32C of the bytes it landed if `crc`. A batch's
/// moves are pulled as their arms are made, in whatever order they come: a batch learns of them
/// from one subscription to each server's arms, and no move waits holding a stream.
pub struct TcpBackend {
    client: ChunkClient,
    crc: bool,
    /// The stop of each batch running.
    stops: Arc<Mutex<HashMap<BatchId, watch::Sender<bool>>>>,
}

impl TcpBackend {
    pub fn new(client: ChunkClient, crc: bool) -> Self {
        Self {
            client,
            crc,
            stops: Arc::default(),
        }
    }
}

impl From<PullError> for Error {
    fn from(e: PullError) -> Self {
        match e {
            PullError::Deadline => Error::Deadline,
            PullError::Stopped => Error::Cancelled,
            PullError::Refused => Error::Revoked,
            PullError::OutOfRange { .. } => Error::Invalid(e.to_string()),
            PullError::Wire { server, theirs } => Error::Wire {
                ours: WIRE_VERSION,
                theirs,
                peer: server,
            },
            PullError::Io(e) => Error::PeerFailed(e.to_string()),
        }
    }
}

impl Backend for TcpBackend {
    fn name(&self) -> &str {
        "tcp"
    }

    fn pairs(&self) -> &[Pair] {
        &[
            Pair::Read(MemKind::Host, MemKind::Host),
            Pair::Read(MemKind::Host, MemKind::Pinned),
        ]
    }

    fn post(&self, batch: Batch, done: Completion) {
        let (stop, stopped) = watch::channel(false);
        self.stops.lock().unwrap().insert(batch.id, stop);
        let (client, stops, crc) = (self.client.clone(), self.stops.clone(), self.crc);
        // Posted on the task of the request whose batch it is, if any.
        let by_addr = REQUEST_BYTES_BY_ADDR.try_with(Arc::clone).ok();
        tokio::spawn(async move {
            let (id, deadline) = (batch.id, batch.deadline);
            let moves: Vec<_> = (batch.moves.into_iter())
                .map(|m| {
                    let Source::Remote {
                        addr,
                        uuid,
                        token,
                        at,
                        ..
                    } = m.src
                    else {
                        unreachable!("a tcp move reads a peer's arm")
                    };
                    (addr, uuid, token, at, SpanDest(m.dst))
                })
                .collect();
            // One subscription for each server and token learns of the arms of the batch's moves
            // on it as they are made, and each move is pulled once its arm is: no wait holds a
            // stream while its arm is not there, whatever order the arms come in.
            let mut ready: Vec<_> = moves.iter().map(|_| None).collect();
            let mut watches = Vec::new();
            let mut by_server: HashMap<(&str, Token), Vec<usize>> = HashMap::new();
            for (k, (addr, _, token, ..)) in moves.iter().enumerate() {
                by_server
                    .entry((addr.as_str(), *token))
                    .or_default()
                    .push(k);
            }
            for ((addr, token), ks) in by_server {
                let uuids: Vec<u64> = ks.iter().map(|&k| moves[k].1).collect();
                let mut pushed = client.push_arms(addr, token, &uuids);
                for (k, r) in ks.into_iter().zip(std::mem::take(&mut pushed.ready)) {
                    ready[k] = Some(r);
                }
                watches.push(pushed);
            }
            let pulls = moves
                .into_iter()
                .zip(ready)
                .enumerate()
                .map(|(k, (m, ready))| {
                    let mut stopped = stopped.clone();
                    let (client, done, by_addr) = (&client, &done, &by_addr);
                    async move {
                        let (addr, uuid, token, at, dest) = m;
                        let len = dest.0.len();
                        let ready = ready.expect("every move's arm is subscribed to");
                        let stop = async move {
                            let _ = stopped.wait_for(|s| *s).await;
                        };
                        tokio::pin!(stop);
                        let armed = tokio::select! {
                            r = tokio::time::timeout_at(deadline, ready) => match r {
                                Ok(got) => got.expect("a subscription answers each arm"),
                                Err(_) => Err(PullError::Deadline),
                            },
                            () = &mut stop => Err(PullError::Stopped),
                        };
                        let sum = match armed? {
                            Watched::Armed(sum) => sum,
                            Watched::Refused => return Err(PullError::Refused),
                        };
                        let arming = Arming::Known(sum);
                        let pulled = client
                            .pull(&addr, uuid, token, at, dest, deadline, stop, arming, crc)
                            .await;
                        let pulled = pulled.1?;
                        if let Some(sum) = pulled.armed {
                            done.armed_sum(k, sum);
                        }
                        if let Some(crc) = pulled.crc {
                            done.summed(k, crc);
                        }
                        if let Some(by_addr) = by_addr {
                            for (local, n) in pulled.received {
                                by_addr.add(local, n);
                            }
                        }
                        let Retried {
                            stripes,
                            attempts,
                            bytes,
                        } = pulled.retried;
                        done.retried(stripes, attempts, bytes);
                        done.landed(len);
                        Ok::<(), PullError>(())
                    }
                });
            let got = futures::future::join_all(pulls).await;
            drop(watches);
            let first_error = got.into_iter().find_map(Result::err);
            stops.lock().unwrap().remove(&id);
            done.done(first_error.map_or(Ok(()), |e| Err(e.into())));
        });
    }

    fn cancel(&self, batch: BatchId) {
        if let Some(stop) = self.stops.lock().unwrap().remove(&batch) {
            stop.send_replace(true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut rng = fastrand::Rng::with_seed(seed);
        (0..n).map(|_| rng.u8(..)).collect()
    }

    fn lent(v: Vec<u8>) -> Lent {
        Arc::new(v)
    }

    /// A pull of `uuid` that waits for its arm, asks for the arm's sum and takes the CRC-32C of
    /// the bytes.
    async fn pull_summed(
        client: &ChunkClient,
        addr: &str,
        uuid: u64,
        token: Token,
        dest: Vec<u8>,
    ) -> (Vec<u8>, Result<Pulled, PullError>) {
        let never = std::future::pending();
        let wait = Arming::Wait { sum: true };
        let deadline = after(30.0);
        let pulled = client.pull(addr, uuid, token, 0, dest, deadline, never, wait, true);
        pulled.await
    }

    /// Arms `bytes` under `uuid` with a fresh random token; returns it.
    fn arm(server: &ChunkServer, uuid: u64, bytes: Lent, deadline: Instant) -> Token {
        let token: Token = std::array::from_fn(|_| fastrand::u8(..));
        server.arm(uuid, token, bytes, deadline);
        token
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_chunk_lands_whole_over_its_stripes_and_its_arm_is_consumed() {
        let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
        let addr = server.addr.to_string();
        let client = ChunkClient::new(4);
        // Odd sizes: one stripe, a short last stripe, many stripes.
        for (uuid, n) in [
            (1u64, 7usize),
            (2, 3 * MIN_STRIPE_BYTES + 5),
            (3, 9 * MIN_STRIPE_BYTES + 1),
        ] {
            let want = bytes(n, uuid);
            let token = arm(&server, uuid, lent(want.clone()), after(30.0));
            let (got, r) = client
                .pull_into(&addr, uuid, token, vec![0u8; n], after(30.0))
                .await;
            r.unwrap();
            assert!(got == want, "chunk {uuid} of {n} bytes");
            // Consumed: a second pull of the same arm is refused.
            let (_, again) = client
                .pull_into(&addr, uuid, token, vec![0u8; n], after(30.0))
                .await;
            assert!(matches!(again, Err(PullError::Refused)), "{again:?}");
        }
        assert_eq!(server.armed(), 0);
        let total = 7 + 3 * MIN_STRIPE_BYTES + 5 + 9 * MIN_STRIPE_BYTES + 1;
        assert_eq!(server.sent_bytes(), total as u64);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_arm_read_in_parts_is_consumed_once_its_parts_took_every_byte() {
        let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
        let addr = server.addr.to_string();
        let client = ChunkClient::new(4);
        let n = 3 * MIN_STRIPE_BYTES + 5;
        let want = bytes(n, 9);
        let token = arm(&server, 1, lent(want.clone()), after(30.0));
        let cut = MIN_STRIPE_BYTES + 3;
        let part = |at: usize, len: usize| {
            let never = std::future::pending();
            let dest = vec![0u8; len];
            client.pull_into_or(&addr, 1, token, at as u64, dest, after(30.0), never)
        };
        let (tail, r) = part(cut, n - cut).await;
        r.unwrap();
        assert!(tail == want[cut..]);
        assert_eq!(server.armed(), 1, "a part of the arm is left");
        let (head, r) = part(0, cut).await;
        r.unwrap();
        assert!(head == want[..cut]);
        // The server consumes the arm once the write of its last stripe returns, which can be
        // after the client has read the stripe.
        retry_tests::until("the arm is consumed", || server.armed() == 0).await;
        let (_, again) = part(0, 1).await;
        assert!(matches!(again, Err(PullError::Refused)), "{again:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_bound_clients_streams_leave_from_its_address_and_both_ends_count_bytes_by_address() {
        let ip = |s: &str| -> IpAddr { s.parse().unwrap() };
        let one = ChunkServer::start("127.0.0.1:0").await.unwrap();
        let two = ChunkServer::start("127.0.0.2:0").await.unwrap();
        let client = ChunkClient::bound(4, Some(ip("127.0.0.2")));
        for (uuid, server, n) in [(1u64, &one, 3 * MIN_STRIPE_BYTES), (2, &two, 5)] {
            let token = arm(server, uuid, lent(bytes(n, uuid)), after(30.0));
            let addr = server.addr.to_string();
            let (got, r) = client
                .pull_into(&addr, uuid, token, vec![0u8; n], after(30.0))
                .await;
            r.unwrap();
            assert!(got == bytes(n, uuid));
        }
        let n = 3 * MIN_STRIPE_BYTES as u64;
        sent_eventually(&one, &HashMap::from([(ip("127.0.0.1"), n)])).await;
        sent_eventually(&two, &HashMap::from([(ip("127.0.0.2"), 5)])).await;
        let received = HashMap::from([(ip("127.0.0.2"), n + 5)]);
        assert_eq!(client.received_by_addr(), received);
    }

    #[test]
    fn the_streams_are_64_a_200_gbps_of_physical_link_32_at_least_and_at_least_one_a_queue() {
        let nic = |kind, gbps: u64, queues| Nic {
            kind,
            speed_mbps: Some(gbps * 1000),
            rx_queues: queues,
            tx_queues: queues,
            ..Nic::default()
        };
        use NicKind::{Physical, Veth};
        for (nics, want) in [
            // A v5p pod's eth0: a veth of one queue, nominally 10 Gb/s.
            (vec![nic(Veth, 10, 1)], 32),
            // A pod's eth0 of 64 queues.
            (vec![nic(Veth, 10, 64)], 64),
            // A v5p host's gVNIC, and a 7x host's two.
            (vec![nic(Physical, 200, 16)], 64),
            (vec![nic(Physical, 200, 16), nic(Physical, 200, 16)], 128),
            (vec![nic(Physical, 100, 4)], 64),
            (vec![nic(Physical, 400, 8)], 128),
            // More queues than the link's streams: one a queue.
            (vec![nic(Physical, 100, 96)], 96),
            (vec![nic(Physical, 3200, 8)], MAX_STREAMS),
            (Vec::new(), 32),
        ] {
            assert_eq!(streams_for(&nics), want, "{nics:?}");
        }
    }

    #[test]
    fn the_workers_are_16_or_the_cpus_or_a_links_worth_up_to_half_the_cpus() {
        let nic = |kind, gbps: u64| Nic {
            kind,
            speed_mbps: Some(gbps * 1000),
            ..Nic::default()
        };
        use NicKind::{Physical, Veth};
        let x7 = || vec![nic(Physical, 200), nic(Physical, 200)];
        for (nics, cpus, want) in [
            // A 7x host's two 200 Gb/s data NICs: 53, or half its CPUs where that is fewer.
            (x7(), 224, 53),
            (x7(), 64, 32),
            // A v5p host's one.
            (vec![nic(Physical, 200)], 224, 27),
            // A pod's veth, whose speed is nominal, not a link's; and no data NIC.
            (vec![nic(Veth, 10)], 224, 16),
            (Vec::new(), 224, 16),
            // A host of fewer CPUs than its link's worth keeps 16, or its CPUs where they are
            // fewer; one CPU, one worker.
            (vec![nic(Physical, 200)], 24, 16),
            (vec![nic(Physical, 200)], 8, 8),
            (vec![nic(Veth, 10)], 1, 1),
        ] {
            assert_eq!(workers_for(&nics, cpus), want, "{nics:?} on {cpus} CPUs");
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_connected_clients_first_chunk_opens_no_stream_of_its_own() {
        let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
        let addr = server.addr.to_string();
        let client = ChunkClient::new(4);
        client.connect(&addr).await.unwrap();
        let peer = client.peer(&addr);
        let idle = |p: &Peer| {
            let stripes: usize = (p.routes().iter())
                .map(|r| r.idle.lock().unwrap().len())
                .sum();
            (stripes, p.idle_waits.lock().unwrap().len())
        };
        assert_eq!(idle(&peer), (4, 1));
        // A second connect opens nothing more.
        client.connect(&addr).await.unwrap();
        assert_eq!(idle(&peer), (4, 1));
        let want = bytes(4 * MIN_STRIPE_BYTES, 7);
        let token = arm(&server, 1, lent(want.clone()), after(30.0));
        let (got, r) = client
            .pull_into(&addr, 1, token, vec![0u8; want.len()], after(30.0))
            .await;
        r.unwrap();
        assert!(got == want);
        // The chunk's wait and its 4 stripes took the idle streams and gave them back.
        assert_eq!(idle(&peer), (4, 1));
    }

    /// `r` is a refusal that came well before the pull's 30 s deadline, since `t0`.
    fn refused_at_once(r: &Result<Duration, PullError>, t0: Instant) {
        assert!(matches!(r, Err(PullError::Refused)), "{r:?}");
        assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_wrong_token_and_a_consumed_disarmed_or_expired_arm_are_refused_at_once() {
        let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
        let addr = server.addr.to_string();
        let client = ChunkClient::new(2);
        let token = arm(&server, 5, lent(bytes(1000, 5)), after(30.0));
        let mut other = token;
        other[15] ^= 1;
        let t0 = Instant::now();
        let (_, r) = client
            .pull_into(&addr, 5, other, vec![0u8; 1000], after(30.0))
            .await;
        refused_at_once(&r, t0);
        // A refused pull consumes nothing: the arm still serves its own token, once.
        let (got, r) = client
            .pull_into(&addr, 5, token, vec![0u8; 1000], after(30.0))
            .await;
        r.unwrap();
        assert!(got == bytes(1000, 5));
        let t0 = Instant::now();
        let (_, r) = client
            .pull_into(&addr, 5, token, vec![0u8; 1000], after(30.0))
            .await;
        refused_at_once(&r, t0);
        let swept = arm(&server, 6, lent(bytes(10, 6)), after(30.0));
        assert!(server.disarm(6));
        let t0 = Instant::now();
        let (_, r) = client
            .pull_into(&addr, 6, swept, vec![0u8; 10], after(30.0))
            .await;
        refused_at_once(&r, t0);
        let late = arm(&server, 7, lent(bytes(10, 7)), after(0.05));
        tokio::time::sleep(Duration::from_millis(100)).await;
        let t0 = Instant::now();
        let (_, r) = client
            .pull_into(&addr, 7, late, vec![0u8; 10], after(30.0))
            .await;
        refused_at_once(&r, t0);
        assert_eq!(server.armed(), 0, "an expired arm is dropped");
        // Once dropped, it is still refused.
        let t0 = Instant::now();
        let (_, r) = client
            .pull_into(&addr, 7, late, vec![0u8; 10], after(30.0))
            .await;
        refused_at_once(&r, t0);
        // A pull larger than the arm asks past its end.
        let token = arm(&server, 8, lent(bytes(10, 8)), after(30.0));
        let (_, r) = client
            .pull_into(&addr, 8, token, vec![0u8; 11], after(30.0))
            .await;
        assert!(matches!(r, Err(PullError::OutOfRange { .. })), "{r:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn each_arm_expires_at_its_own_deadline_and_a_gone_uuid_is_forgotten_gone_kept_later() {
        let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
        let token = [9u8; 16];
        let make = |uuid, s| server.arm(uuid, token, lent(vec![1; 10]), after(s));
        let seen = |uuid| server.arms.watch(&[uuid], &token);
        let (armed, refused) = (vec![(0, Watched::Armed(None))], vec![(0, Watched::Refused)]);
        let none: Vec<(u32, Watched)> = Vec::new();
        let advance = |s| tokio::time::advance(Duration::from_secs(s));
        // Many live arms; one due first; one replaced by a later arm; one withdrawn untaken and
        // armed again later.
        for uuid in 0..2_000 {
            make(uuid, 20.0);
        }
        make(2_000, 1.0);
        make(2_001, 1.0);
        make(2_001, 10_000.0);
        make(2_002, 1.0);
        server.withdraw(2_002);
        make(2_002, 10_000.0);
        assert_eq!(server.armed(), 2_003);
        advance(1).await;
        assert_eq!(
            server.armed(),
            2_002,
            "the arm due first is dropped at its deadline"
        );
        assert_eq!(seen(2_000), refused);
        assert_eq!(
            seen(2_001),
            armed,
            "a replaced arm's deadline does not expire its uuid"
        );
        assert_eq!(seen(2_002), armed, "nor does a withdrawn one's");
        // Making an arm drops those past their deadline too.
        advance(19).await;
        make(3_000, 10_000.0);
        assert_eq!(server.arms.table.lock().unwrap().live.len(), 3);
        assert_eq!(seen(1_999), refused);
        // A uuid gone at 20 s and again at 120 s is remembered from 120 s.
        assert!(server.disarm(2_001));
        advance(100).await;
        make(2_001, 10_000.0);
        assert!(server.disarm(2_001));
        // A uuid is forgotten `GONE_KEPT` after it went, and not before.
        advance(481).await;
        assert_eq!(server.armed(), 2);
        assert_eq!(seen(2_000), none);
        assert_eq!(seen(0), refused);
        advance(19).await;
        assert_eq!(server.armed(), 2);
        assert_eq!(seen(0), none);
        assert_eq!(seen(2_001), refused);
        advance(100).await;
        assert_eq!(server.armed(), 2);
        assert_eq!(seen(2_001), none);
        // Arms made and consumed well before their deadline leave the live arms' expiry as it was.
        for uuid in 10_000..20_000 {
            make(uuid, 10_000.0);
            assert!(server.disarm(uuid));
        }
        assert_eq!(server.armed(), 2);
        advance(10_000).await;
        assert_eq!(server.armed(), 0);
        assert_eq!(seen(2_002), refused);
        assert_eq!(seen(3_000), refused);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pull_before_its_arm_waits_for_it_and_one_never_armed_ends_at_its_deadline() {
        let server = Arc::new(ChunkServer::start("127.0.0.1:0").await.unwrap());
        let addr = server.addr.to_string();
        let client = ChunkClient::new(4);
        // Several stripes, each asked for before the arm exists.
        let n = 3 * MIN_STRIPE_BYTES + 9;
        let token: Token = std::array::from_fn(|i| i as u8);
        let pull = {
            let (client, addr) = (client.clone(), addr.clone());
            tokio::spawn(async move {
                client
                    .pull_into(&addr, 11, token, vec![0u8; n], after(30.0))
                    .await
            })
        };
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!pull.is_finished(), "the pull waits for its arm");
        server.arm(11, token, lent(bytes(n, 11)), after(30.0));
        let (got, r) = pull.await.unwrap();
        // The pull reports its wait for the arm.
        let waited = r.unwrap();
        assert!(waited >= Duration::from_millis(200), "{waited:?}");
        assert!(got == bytes(n, 11));
        assert_eq!(server.armed(), 0, "consumed");
        // A uuid never armed: the pull ends at its own deadline, and the server's wait with its
        // stream, leaving the next pull of the server's streams unhindered.
        let t0 = Instant::now();
        let (_, r) = client
            .pull_into(&addr, 12, token, vec![0u8; 10], after(0.3))
            .await;
        assert!(matches!(r, Err(PullError::Deadline)), "{r:?}");
        assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
        let token = arm(&server, 13, lent(bytes(100, 13)), after(30.0));
        let (got, r) = client
            .pull_into(&addr, 13, token, vec![0u8; 100], after(30.0))
            .await;
        r.unwrap();
        assert!(got == bytes(100, 13));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pull_waiting_for_its_arm_leaves_the_streams_to_a_pull_of_an_arm_that_is_there() {
        let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
        let addr = server.addr.to_string();
        // As many stripes a chunk as the client has streams.
        let client = ChunkClient::new(2);
        let n = 2 * MIN_STRIPE_BYTES;
        let token: Token = std::array::from_fn(|i| i as u8);
        let waiting = {
            let (client, addr) = (client.clone(), addr.clone());
            tokio::spawn(async move {
                client
                    .pull_into(&addr, 1, token, vec![0u8; n], after(30.0))
                    .await
            })
        };
        tokio::time::sleep(Duration::from_millis(200)).await;
        let there = arm(&server, 2, lent(bytes(n, 2)), after(30.0));
        let (got, r) = client
            .pull_into(&addr, 2, there, vec![0u8; n], after(5.0))
            .await;
        r.unwrap();
        assert!(got == bytes(n, 2));
        assert!(
            !waiting.is_finished(),
            "the first pull still waits for its arm"
        );
        server.arm(1, token, lent(bytes(n, 1)), after(30.0));
        let (got, r) = waiting.await.unwrap();
        r.unwrap();
        assert!(got == bytes(n, 1));
    }

    #[test]
    fn a_client_pulls_from_4_servers_at_once_or_as_many_as_carry_32_streams() {
        for (streams, most) in [(128, 4), (32, 4), (8, 4), (4, 8), (2, 16), (1, 32)] {
            assert_eq!(sources_for(streams), most, "{streams} streams");
            assert_eq!(
                ChunkClient::new(streams).sources(),
                most,
                "{streams} streams"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pulls_at_once_share_a_servers_streams() {
        let server = Arc::new(ChunkServer::start("127.0.0.1:0").await.unwrap());
        let addr = server.addr.to_string();
        let client = ChunkClient::new(3);
        let n = 2 * MIN_STRIPE_BYTES + 3;
        let pulls = (0..8u64).map(|uuid| {
            let token = arm(&server, uuid, lent(bytes(n, uuid)), after(30.0));
            let (client, addr) = (client.clone(), addr.clone());
            tokio::spawn(async move {
                let (got, r) = client
                    .pull_into(&addr, uuid, token, vec![0u8; n], after(30.0))
                    .await;
                r.unwrap();
                assert!(got == bytes(n, uuid), "pull {uuid}");
            })
        });
        for p in pulls.collect::<Vec<_>>() {
            p.await.unwrap();
        }
        let peer = client.peer(&addr);
        assert!(
            peer.routes()[0].idle.lock().unwrap().len() <= 3,
            "at most 3 streams to the server"
        );
    }

    fn soon(seconds: f64) -> std::time::Instant {
        std::time::Instant::now() + Duration::from_secs_f64(seconds)
    }

    #[test]
    fn a_window_never_holds_more_than_its_capacity_and_a_reserve_waits_for_room() {
        let w = Window::new(10);
        assert!(matches!(
            w.reserve(11, soon(1.0)),
            Err(WindowError::TooLarge { .. })
        ));
        let held = w.reserve(6, soon(1.0)).unwrap();
        let t0 = std::time::Instant::now();
        assert!(matches!(
            w.reserve(5, soon(0.05)),
            Err(WindowError::Deadline { .. })
        ));
        assert!(t0.elapsed() >= Duration::from_millis(50));
        // A reserve that waits gets its room once a reservation is dropped.
        let waiting = {
            let w = w.clone();
            std::thread::spawn(move || w.reserve(5, soon(30.0)).map(|r| r.bytes))
        };
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(w.used(), 6, "the waiting reserve holds nothing yet");
        drop(held);
        assert_eq!(waiting.join().unwrap().unwrap(), 5);
        // Threads reserving at once never hold more than the capacity together.
        let threads: Vec<_> = (0..8u64)
            .map(|t| {
                let w = w.clone();
                std::thread::spawn(move || {
                    let mut rng = fastrand::Rng::with_seed(t);
                    for _ in 0..200 {
                        let r = w.reserve(rng.u64(1..=10), soon(30.0)).unwrap();
                        assert!(w.used() <= 10);
                        std::thread::sleep(Duration::from_micros(rng.u64(0..200)));
                        drop(r);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(w.used(), 0);
        assert_eq!(w.peak(), 10);
    }

    /// Bytes lent with their reservation in a window, as a copy off a device is.
    struct Reserved(Vec<u8>, #[allow(dead_code)] Reservation);

    impl AsRef<[u8]> for Reserved {
        fn as_ref(&self) -> &[u8] {
            &self.0
        }
    }

    async fn drained(w: &Window) {
        let t0 = Instant::now();
        while w.used() != 0 {
            assert!(
                t0.elapsed() < Duration::from_secs(5),
                "{} bytes held",
                w.used()
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_arms_reservation_is_given_back_once_the_arm_is_consumed_replaced_disarmed_or_expired(
    ) {
        let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
        let addr = server.addr.to_string();
        let client = ChunkClient::new(2);
        let n = 3 * MIN_STRIPE_BYTES;
        let w = Window::new(2 * n as u64);
        let lend = |seed| -> Lent {
            let r = w.reserve(n as u64, soon(1.0)).unwrap();
            Arc::new(Reserved(bytes(n, seed), r))
        };
        let token = arm(&server, 1, lend(1), after(30.0));
        assert_eq!(w.used(), n as u64);
        let (got, r) = client
            .pull_into(&addr, 1, token, vec![0u8; n], after(30.0))
            .await;
        r.unwrap();
        assert!(got == bytes(n, 1));
        drained(&w).await;
        // Replaced by a retry's arm of the same uuid, then disarmed.
        arm(&server, 2, lend(2), after(30.0));
        arm(&server, 2, lend(2), after(30.0));
        assert_eq!(w.used(), n as u64);
        assert!(server.disarm(2));
        assert_eq!(w.used(), 0);
        // Expired, and dropped by the next look at the arms.
        arm(&server, 3, lend(3), after(0.05));
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(server.armed(), 0);
        assert_eq!(w.used(), 0);
    }

    #[test]
    fn a_threads_cpu_time_is_counted_once_recorded() {
        let cpu = Arc::new(ThreadCpu::default());
        let (spun_tx, spun) = std::sync::mpsc::channel::<()>();
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let spin = {
            let cpu = cpu.clone();
            std::thread::spawn(move || {
                cpu.record();
                // Spins to 0.3 s of the thread's own CPU time, not of wall time: on a loaded
                // host, 0.3 s of wall time can be far less CPU time.
                let own = || {
                    let mut t = libc::timespec {
                        tv_sec: 0,
                        tv_nsec: 0,
                    };
                    // SAFETY: t is a valid timespec to write.
                    assert_eq!(
                        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) },
                        0
                    );
                    t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
                };
                let mut x = 0u64;
                while own() < 0.3 {
                    x = std::hint::black_box(x.wrapping_add(1));
                }
                spun_tx.send(()).unwrap();
                // Held alive until its time is read.
                let _ = rx.recv();
            })
        };
        spun.recv().unwrap();
        let seconds = cpu.seconds();
        assert!(seconds >= 0.2, "{seconds}");
        tx.send(()).unwrap();
        spin.join().unwrap();
    }

    #[tokio::test]
    async fn a_wait_for_an_arm_answers_the_arms_sum_only_when_asked_for_it() {
        let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
        let token = [3u8; 16];
        let (_keep, stop) = watch::channel(false);
        let arm = |uuid, sum| {
            let bytes = lent(vec![7; 10]);
            server.arm_stoppable(uuid, token, bytes, after(30.0), 1, stop.clone(), sum);
        };
        arm(1, Some(Sum::Crc32c(9)));
        arm(2, Some(Sum::Device([4, 5])));
        server.arm_uses(3, token, lent(vec![7; 10]), after(30.0), 1);
        let addr = server.addr.to_string();
        let mut conn = open(&addr, None).await.unwrap();
        conn.write_all(&HELLO).await.unwrap();
        let listed = read_hello_answer(&mut conn, &addr).await.unwrap();
        assert!(listed.is_empty(), "{listed:?}");
        // A wait that asks for no sum is answered its status alone, as before sums.
        ask(&mut conn, 1, &token, 0, 0).await.unwrap();
        for (uuid, sum) in [
            (1, Some(Sum::Crc32c(9))),
            (2, Some(Sum::Device([4, 5]))),
            (3, None),
        ] {
            assert_eq!(ask_sum(&mut conn, uuid, &token).await.unwrap(), sum);
        }
        ask(&mut conn, 3, &token, 0, 0).await.unwrap();
        // Nothing was taken, and a pull learns the arm's sum.
        let client = ChunkClient::new(2);
        let (got, r) = pull_summed(&client, &addr, 1, token, vec![0u8; 10]).await;
        assert_eq!((got, r.unwrap().armed), (vec![7; 10], Some(Sum::Crc32c(9))));
        // A server that keeps no sums answers out of range once the arm is there: no sum.
        let old = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let old_addr = old.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut c, _) = old.accept().await.unwrap();
            let mut req = [0u8; REQUEST_BYTES];
            c.read_exact(&mut req).await.unwrap();
            c.write_all(&[OUT_OF_RANGE]).await.unwrap();
        });
        let mut conn = TcpStream::connect(old_addr).await.unwrap();
        assert_eq!(ask_sum(&mut conn, 1, &token).await.unwrap(), None);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_watch_answers_which_of_its_uuids_are_armed_once_one_is_and_those_gone_refused() {
        let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
        let addr = server.addr.to_string();
        let client = ChunkClient::new(2);
        let token = [4u8; 16];
        let (_keep, stop) = watch::channel(false);
        let watched = client.watch_arms(&addr, token, &[11, 12, 13]);
        tokio::pin!(watched);
        // Nothing armed: the watch waits.
        let early = tokio::time::timeout(Duration::from_millis(200), &mut watched).await;
        assert!(early.is_err(), "{early:?}");
        let sum = Some(Sum::Device([6, 7]));
        let bytes = lent(vec![1; 10]);
        server.arm_stoppable(13, token, bytes, after(30.0), 1, stop.clone(), sum);
        assert_eq!(watched.await.unwrap(), vec![(2, Watched::Armed(sum))]);
        // Every one armed at the answer is in it; one gone or under another token is refused.
        server.arm_uses(11, token, lent(vec![2; 10]), after(30.0), 1);
        server.arm_uses(14, [5u8; 16], lent(vec![3; 10]), after(30.0), 1);
        server.arm_uses(15, token, lent(vec![4; 10]), after(30.0), 1);
        assert!(server.disarm(15));
        let got = client.watch_arms(&addr, token, &[12, 11, 13, 14, 15]).await;
        let want = vec![
            (1, Watched::Armed(None)),
            (2, Watched::Armed(sum)),
            (3, Watched::Refused),
            (4, Watched::Refused),
        ];
        assert_eq!(got.unwrap(), want);
        // The stream is the client's for a pull again, which the watch took nothing of.
        let (got, r) = client
            .pull_into(&addr, 11, token, vec![0u8; 10], after(30.0))
            .await;
        r.unwrap();
        assert_eq!(got, vec![2; 10]);
        assert_eq!(client.wait_streams(&addr), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_summed_pulls_stripe_crcs_joined_are_the_crc_of_the_whole_chunk() {
        let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
        let addr = server.addr.to_string();
        let mib = MIN_STRIPE_BYTES;
        let lens = [
            0,
            1,
            CRC_PIECE_BYTES + 1,
            mib - 1,
            mib + 3,
            3 * mib + 12_345,
            5 * mib + 7,
        ];
        for streams in [1, 2, 3, 5] {
            let client = ChunkClient::new(streams);
            for (k, &n) in lens.iter().enumerate() {
                let want = bytes(n, (10 * streams + k) as u64);
                let uuid = (100 * streams + k) as u64;
                let token = arm(&server, uuid, lent(want.clone()), after(30.0));
                let (got, r) = pull_summed(&client, &addr, uuid, token, vec![0u8; n]).await;
                let what = format!("{streams} streams, {n} bytes");
                assert!(got == want, "{what}");
                assert_eq!(r.unwrap().crc, Some(crc32c::crc32c(&want)), "{what}");
            }
        }
    }

    /// Forwards a stream's hello from `down` to `up`, and the answer of a server of no data
    /// addresses back; whether both went.
    async fn forward_hello(down: &mut TcpStream, up: &mut TcpStream) -> bool {
        let mut hello = [0u8; HELLO_BYTES];
        let mut answer = [0u8; 2];
        down.read_exact(&mut hello).await.is_ok()
            && up.write_all(&hello).await.is_ok()
            && up.read_exact(&mut answer).await.is_ok()
            && down.write_all(&answer).await.is_ok()
    }

    /// A relay between clients and `server` that knows the protocol as it was before sums: of
    /// each request it forwards the status, and of an `OK` the bytes asked for, nothing more.
    async fn relay_without_sums(server: SocketAddr) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((mut down, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut up = TcpStream::connect(server).await.unwrap();
                    if !forward_hello(&mut down, &mut up).await {
                        return;
                    }
                    let mut req = [0u8; REQUEST_BYTES];
                    while down.read_exact(&mut req).await.is_ok() {
                        let len = u64::from_le_bytes(req[32..40].try_into().unwrap());
                        let mut status = [0u8; 1];
                        if up.write_all(&req).await.is_err()
                            || up.read_exact(&mut status).await.is_err()
                            || down.write_all(&status).await.is_err()
                        {
                            return;
                        }
                        if status[0] == OK {
                            let mut part = (&mut up).take(len);
                            if tokio::io::copy(&mut part, &mut down).await.is_err() {
                                return;
                            }
                        }
                    }
                });
            }
        });
        addr
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_pull_and_a_wait_for_an_arm_ask_for_no_sum_through_a_relay_that_knows_none() {
        let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
        let relay = relay_without_sums(server.addr).await.to_string();
        let client = ChunkClient::new(2);
        let want = bytes(3 << 20, 9);
        let token = arm(&server, 1, lent(want.clone()), after(30.0));
        client.armed(&relay, 1, token).await.unwrap();
        let (got, r) =
            (client.pull_into(&relay, 1, token, vec![0u8; want.len()], after(10.0))).await;
        r.unwrap();
        assert!(got == want);
    }

    /// A link between a client and a server that forwards a pull's waits for its arm whole and,
    /// of a stripe's stream, the first `cut_after` bytes the server sends, then (`stall`) holds
    /// the rest or (else) closes both ends.
    async fn fake_link(server: SocketAddr, cut_after: usize, stall: bool) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((mut down, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut up = TcpStream::connect(server).await.unwrap();
                    if !forward_hello(&mut down, &mut up).await {
                        return;
                    }
                    let mut req = [0u8; REQUEST_BYTES];
                    loop {
                        if down.read_exact(&mut req).await.is_err() {
                            return;
                        }
                        up.write_all(&req).await.unwrap();
                        if req[32..40] != [0u8; 8] {
                            break;
                        }
                        let mut status = [0u8; 1];
                        if up.read_exact(&mut status).await.is_err() {
                            return;
                        }
                        let _ = down.write_all(&status).await;
                    }
                    // The server's answer: its status, and of `OK` the stripe's bytes, cut short.
                    let mut status = [0u8; 1];
                    if up.read_exact(&mut status).await.is_err()
                        || down.write_all(&status).await.is_err()
                        || status[0] != OK
                    {
                        return;
                    }
                    let mut buf = vec![0u8; cut_after - 1];
                    if up.read_exact(&mut buf).await.is_err() {
                        return;
                    }
                    let _ = down.write_all(&buf).await;
                    if stall {
                        tokio::time::sleep(Duration::from_secs(3600)).await;
                    }
                });
            }
        });
        addr
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_stalled_link_fails_the_pull_at_its_deadline_and_a_retry_lands() {
        let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
        let n = 4 * MIN_STRIPE_BYTES;
        let link = fake_link(server.addr, 1 + 1000, true).await;
        let client = ChunkClient::new(4);
        let token = arm(&server, 1, lent(bytes(n, 1)), after(30.0));
        let t0 = Instant::now();
        let (_, r) = client
            .pull_into(&link.to_string(), 1, token, vec![0u8; n], after(0.5))
            .await;
        assert!(matches!(r, Err(PullError::Deadline)), "{r:?}");
        let took = t0.elapsed();
        assert!(
            took >= Duration::from_millis(450) && took < Duration::from_secs(5),
            "{took:?}"
        );
        // The consumer's retry: the chunk armed again, pulled over a working link.
        let token = arm(&server, 1, lent(bytes(n, 1)), after(30.0));
        let addr = server.addr.to_string();
        let (got, r) = client
            .pull_into(&addr, 1, token, vec![0u8; n], after(30.0))
            .await;
        r.unwrap();
        assert!(got == bytes(n, 1));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_link_cut_mid_chunk_fails_the_pull_before_its_deadline() {
        let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
        // Stripes larger than the streams' buffers: the server counts a stripe sent once its send
        // returns, and a stripe the buffers take whole would consume the arm whatever its client
        // got.
        let n = 2 * retry_tests::BIG;
        let link = fake_link(server.addr, 1 + 4096, false).await;
        let client = ChunkClient::new(2);
        let token = arm(&server, 2, lent(bytes(n, 2)), after(30.0));
        let t0 = Instant::now();
        let (_, r) = client
            .pull_into(&link.to_string(), 2, token, vec![0u8; n], after(30.0))
            .await;
        assert!(matches!(r, Err(PullError::Io(_))), "{r:?}");
        assert!(t0.elapsed() < Duration::from_secs(5));
    }

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    /// Two loopback NICs, `lo-a` on 127.0.0.2 and `lo-b` on 127.0.0.3, of no known node.
    fn two_nics() -> Vec<Nic> {
        [("lo-a", "127.0.0.2"), ("lo-b", "127.0.0.3")]
            .map(|(name, addr)| Nic {
                name: name.into(),
                addrs: vec![ip(addr)],
                ..Nic::default()
            })
            .to_vec()
    }

    /// Waits until `server` has counted `want` sent, by local address: a server counts a stripe
    /// once its write returns, which may be after its client has the stripe.
    async fn sent_eventually(server: &ChunkServer, want: &HashMap<IpAddr, u64>) {
        let t0 = Instant::now();
        loop {
            let got = server.sent_by_addr();
            if got == *want {
                return;
            }
            assert!(t0.elapsed() < Duration::from_secs(5), "{got:?}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pull_between_ends_of_two_nics_each_spreads_its_stripes_over_the_nic_pairs() {
        let server = ChunkServer::start_on_nics("127.0.0.2:0", &two_nics())
            .await
            .unwrap();
        let client = ChunkClient::new(4).with_nics(two_nics());
        let n = 4 * MIN_STRIPE_BYTES;
        let token = arm(&server, 1, lent(bytes(n, 1)), after(30.0));
        let addr = server.addr.to_string();
        let (got, r) = client
            .pull_into(&addr, 1, token, vec![0u8; n], after(30.0))
            .await;
        r.unwrap();
        assert!(got == bytes(n, 1));
        let half = (n / 2) as u64;
        let split = HashMap::from([(ip("127.0.0.2"), half), (ip("127.0.0.3"), half)]);
        assert_eq!(client.received_by_addr(), split);
        sent_eventually(&server, &split).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pull_with_one_nic_at_either_end_leaves_from_the_clients_address_to_the_servers() {
        let one_nic = || two_nics()[1..].to_vec();
        let n = 3 * MIN_STRIPE_BYTES;
        // A server of one NIC to a client of two, and a server of two to a client of one.
        for (server_nics, client_nics) in [(one_nic(), two_nics()), (two_nics(), one_nic())] {
            let server = ChunkServer::start_on_nics("127.0.0.2:0", &server_nics)
                .await
                .unwrap();
            let client = ChunkClient::bound(4, Some(ip("127.0.0.3"))).with_nics(client_nics);
            let token = arm(&server, 1, lent(bytes(n, 2)), after(30.0));
            let addr = server.addr.to_string();
            let (got, r) = client
                .pull_into(&addr, 1, token, vec![0u8; n], after(30.0))
                .await;
            r.unwrap();
            assert!(got == bytes(n, 2));
            let n = n as u64;
            assert_eq!(
                client.received_by_addr(),
                HashMap::from([(ip("127.0.0.3"), n)])
            );
            sent_eventually(&server, &HashMap::from([(ip("127.0.0.2"), n)])).await;
        }
    }

    /// A pull's destination, of the NUMA node given, if any.
    struct OnNode(Vec<u8>, Option<u32>);

    impl Dest for OnNode {
        fn bytes(&mut self) -> &mut [u8] {
            &mut self.0
        }

        fn node(&mut self) -> Option<u32> {
            self.1
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pulls_stripes_start_at_the_nic_on_its_buffers_node_and_else_take_turns() {
        let sys = tempfile::tempdir().unwrap();
        crate::topology::fake::x7_network(sys.path(), true);
        let addrs = [
            ("eth1".to_string(), ip("127.0.0.2")),
            ("eth2".to_string(), ip("127.0.0.3")),
        ];
        let topology = crate::topology::Topology::read_from(sys.path(), &[0]).with_addrs(&addrs);
        let nics: Vec<Nic> = topology.nics().cloned().collect();
        let nodes: Vec<(&str, Option<u32>)> =
            nics.iter().map(|n| (n.name.as_str(), n.node)).collect();
        assert_eq!(nodes, [("eth1", Some(0)), ("eth2", Some(1))]);
        let server = ChunkServer::start_on_nics("127.0.0.2:0", &nics)
            .await
            .unwrap();
        let client = ChunkClient::new(4).with_nics(nics);
        let addr = server.addr.to_string();
        // A chunk of one stripe goes over one NIC pair: that of the NIC on its buffer's node,
        // and of a buffer of no known node, each pair in turn.
        let n = MIN_STRIPE_BYTES;
        let mut want: HashMap<IpAddr, u64> = HashMap::new();
        let mut turns = Vec::new();
        let nodes = [Some(1), Some(0), Some(1), None, None];
        for (uuid, node) in (1u64..).zip(nodes) {
            let token = arm(&server, uuid, lent(bytes(n, uuid)), after(30.0));
            let before = client.received_by_addr();
            let dest = OnNode(vec![0u8; n], node);
            let (got, r) = client
                .pull_into(&addr, uuid, token, dest, after(30.0))
                .await;
            r.unwrap();
            assert!(got.0 == bytes(n, uuid));
            let now = client.received_by_addr();
            let over: Vec<IpAddr> = (now.iter())
                .filter(|&(a, b)| before.get(a) != Some(b))
                .map(|(a, _)| *a)
                .collect();
            assert_eq!(over.len(), 1, "{now:?}");
            *want.entry(over[0]).or_default() += n as u64;
            match node {
                Some(0) => assert_eq!(over[0], ip("127.0.0.2")),
                Some(_) => assert_eq!(over[0], ip("127.0.0.3")),
                None => turns.push(over[0]),
            }
        }
        assert_ne!(turns[0], turns[1]);
        assert_eq!(client.received_by_addr(), want);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_hello_of_this_version_is_answered_with_the_servers_address_on_each_nic() {
        let one = ChunkServer::start("127.0.0.2:0").await.unwrap();
        let two = ChunkServer::start_on_nics("127.0.0.2:0", &two_nics())
            .await
            .unwrap();
        let ips: Vec<IpAddr> = two.data_addrs.iter().map(SocketAddr::ip).collect();
        assert_eq!(ips, [ip("127.0.0.2"), ip("127.0.0.3")]);
        assert_eq!(two.data_addrs[0], two.addr);
        assert!(one.data_addrs.is_empty());
        let mut want = vec![OK, 2];
        for a in &two.data_addrs {
            want.push(4);
            let IpAddr::V4(v4) = a.ip() else {
                unreachable!("a loopback address of IPv4")
            };
            want.extend(v4.octets());
            want.extend(a.port().to_le_bytes());
        }
        for (server, want) in [(&one, vec![OK, 0]), (&two, want)] {
            let mut conn = TcpStream::connect(server.addr).await.unwrap();
            conn.write_all(&hello_of(WIRE_VERSION)).await.unwrap();
            let mut answer = vec![0u8; want.len()];
            let read = tokio::time::timeout(Duration::from_secs(5), conn.read_exact(&mut answer));
            read.await.unwrap().unwrap();
            assert_eq!(answer, want);
        }
    }

    /// The hello a stream of wire version `wire` opens with: the magic `TXFR`, then the version
    /// as a little-endian u32.
    fn hello_of(wire: u32) -> [u8; 8] {
        let mut hello = [0u8; 8];
        hello[..4].copy_from_slice(b"TXFR");
        hello[4..].copy_from_slice(&wire.to_le_bytes());
        hello
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stream_of_another_wire_version_is_answered_the_servers_version_and_closed() {
        let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
        let token = arm(&server, 1, lent(bytes(4096, 1)), after(30.0));
        let mut req = Vec::new();
        req.extend(1u64.to_le_bytes());
        req.extend(token);
        req.extend(0u64.to_le_bytes());
        req.extend(4096u64.to_le_bytes());
        let mut other_magic = hello_of(WIRE_VERSION);
        other_magic[..4].copy_from_slice(b"ABCD");
        // A peer of the next version, one of this version under another magic, and one from
        // before versions, which sends no hello.
        for hello in [hello_of(WIRE_VERSION + 1), other_magic, *b"NOTHELLO"] {
            let mut conn = TcpStream::connect(server.addr).await.unwrap();
            conn.write_all(&hello).await.unwrap();
            conn.write_all(&req).await.unwrap();
            let mut answer = Vec::new();
            let read = tokio::time::timeout(Duration::from_secs(5), conn.read_to_end(&mut answer));
            read.await.unwrap().unwrap();
            let mut want = vec![3u8];
            want.extend(WIRE_VERSION.to_le_bytes());
            assert_eq!(answer, want);
        }
        assert_eq!(server.armed(), 1);
    }

    /// A server of wire version `wire`, which answers each stream's hello as one of another
    /// version, then closes the stream once its client has.
    async fn server_of_wire(wire: u32) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((mut conn, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut hello = [0u8; 8];
                    if conn.read_exact(&mut hello).await.is_err() {
                        return;
                    }
                    let mut answer = vec![3u8];
                    answer.extend(wire.to_le_bytes());
                    if conn.write_all(&answer).await.is_ok() {
                        let _ = tokio::io::copy(&mut conn, &mut tokio::io::sink()).await;
                    }
                });
            }
        });
        addr
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_wait_and_a_pull_from_a_server_of_another_wire_version_fail_naming_both_versions() {
        let theirs = WIRE_VERSION + 1;
        let addr = server_of_wire(theirs).await.to_string();
        let client = ChunkClient::new(2);
        let wait = client.armed(&addr, 1, [0; 16]);
        let r = tokio::time::timeout(Duration::from_secs(5), wait)
            .await
            .unwrap();
        let Err(PullError::Wire { server, theirs: t }) = &r else {
            panic!("{r:?}")
        };
        assert_eq!((server.as_str(), *t), (addr.as_str(), theirs));
        let pull = client.pull_into(&addr, 1, [0; 16], vec![0u8; 4096], after(30.0));
        let (_, r) = tokio::time::timeout(Duration::from_secs(5), pull)
            .await
            .unwrap();
        let e = Error::from(r.err().unwrap());
        assert!(
            matches!(e, Error::Wire { ours: WIRE_VERSION, theirs: t, .. } if t == theirs),
            "{e:?}"
        );
        let want =
            format!("wire version mismatch with {addr}: ours {WIRE_VERSION}, theirs {theirs}");
        assert_eq!(e.to_string(), want);
    }
}
