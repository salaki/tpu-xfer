//! The agent: one per process (or per engine). It registers memory regions, which give
//! descriptor lists; exposes descriptor lists to peers as grants; and moves bytes between them in
//! requests, each planned once and posted any number of times, with completion, cancel and a
//! deadline. A request reads a peer's grant into local memory, writes local memory into a
//! peer's grant, or moves bytes within this process.
//!
//! A write is the peer's read: the writer exposes its source as a one-use grant and asks the peer,
//! over the peer's control address, to read it into the grant the peer gave. A receiver therefore
//! lands bytes only in memory it registered, and at its own pace.
//!
//! Peers find each other by the bytes of [`Agent::local_meta`], which the caller carries between
//! them, as it carries grants.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::OpenOptions;
use std::net::{IpAddr, SocketAddr};
use std::ops::Range;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Duration;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::runtime::Handle;
use tokio::sync::{oneshot, watch, Notify};
use tokio::task::JoinHandle;
use tokio::time::Instant;

use crate::backend::{
    Backend, Backing, Batch, BatchId, Completion, FileMem, MemKind, Move, Pair, Progress,
    RegionMem, Source, Span,
};
use crate::disk::DiskBackend;
use crate::memcpy::{MemcpyBackend, PartTimes};
use crate::pool::{self, Pool};
use crate::sums::CrcTime;
use crate::tcp::{
    close_after_peer, default_streams, ByAddr, ChunkClient, ChunkServer, Lent, PullError,
    TcpBackend, Token, Warmed, REQUEST_BYTES_BY_ADDR,
};
use crate::topology::{Nic, Topology};
use crate::transform::Transform;
use crate::workers::{Job, Workers};
use crate::{check_wire, Error, WIRE_VERSION};

#[cfg(test)]
mod add_source_tests;
mod copies;
#[cfg(test)]
mod deferred_tests;
#[cfg(test)]
mod relay_tests;
mod strided;
#[cfg(test)]
mod tcp_reads;
#[cfg(test)]
mod test_util;
mod xform;

pub(crate) use copies::STALL;
pub use copies::{
    copies_armed, copies_in_flight, CopiesState, CopiesWatch, Corrupt, SourceReport,
    COPIES_IN_FLIGHT, COPIES_IN_FLIGHT_BYTES,
};

type Result<T> = std::result::Result<T, Error>;

/// A sum of a descriptor's bytes, which the destination checks them against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Sum {
    Crc32c(u32),
    /// The two-lane device checksum `tpu_xfer.checksum.v1` ([`crate::sums`]), checked where the
    /// bytes land in device memory.
    Device([u32; 2]),
}

/// Whether a request checks each destination descriptor against its sum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Verify {
    /// For raw baselines in benchmarks only.
    None,
    /// Each descriptor's sum is checked as its bytes land, and a mismatch fails the request.
    #[default]
    Sums,
    /// No sum is checked: the request completes once its bytes have landed, and its report holds
    /// the sum each destination descriptor landed with, beside the sum it was expected to have
    /// ([`Report::sums`]), for the caller to compare later ([`Report::mismatches`]). A transform's
    /// source sums are still checked before the transform. Not for writes into a peer's grant or
    /// reads of copies, which are refused.
    Deferred,
}

/// What can DMA a host region.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostKind {
    Pageable,
    /// Memory a device's DMA engines reach, in pieces of `piece` bytes from the region's start,
    /// each mapped for DMA on its own: no descriptor crosses one. A foreign buffer, such as a
    /// PJRT `pinned_host` array, is one piece.
    Pinned {
        piece: u64,
    },
}

/// How [`Agent::register_file`] opens a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FileMode {
    /// Direct I/O (`O_DIRECT`), past the page cache: each descriptor of the file, and the memory
    /// each moves from or into, is then aligned as the file's filesystem says (statx).
    pub direct: bool,
    pub write: bool,
}

/// The alignment of direct I/O of the file at `path`, from statx: of its offsets, lengths and
/// memory, the larger.
fn dio_align(path: &Path) -> Result<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes())
        .map_err(|_| Error::Invalid(format!("{} holds a NUL", path.display())))?;
    // SAFETY: a zeroed statx is a valid one, which statx fills.
    let mut st: libc::statx = unsafe { std::mem::zeroed() };
    // SAFETY: a NUL-terminated path and a statx to fill.
    let rc = unsafe { libc::statx(libc::AT_FDCWD, c.as_ptr(), 0, libc::STATX_DIOALIGN, &mut st) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    if st.stx_mask & libc::STATX_DIOALIGN == 0 || st.stx_dio_offset_align == 0 {
        return Err(Error::Invalid(format!(
            "{}'s filesystem does no direct I/O",
            path.display()
        )));
    }
    Ok(u64::from(st.stx_dio_mem_align.max(st.stx_dio_offset_align)))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegionId(pub u64);

/// `count` blocks of `len` bytes at `offset + i * stride` of region `region`, `i < count`, and the
/// sum of the bytes of a plain descriptor if the source knows it. A plain descriptor is one block
/// (`count` 1, whose `stride` is 0 and not read); a strided one has `count` of 2 or more, a
/// `stride` of at least `len`, and no sum. The blocks' bytes are the descriptor's, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Desc {
    pub region: RegionId,
    pub offset: u64,
    pub len: u64,
    pub sum: Option<Sum>,
    pub count: u64,
    pub stride: u64,
}

/// Descriptors of one kind of memory, in order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DescList(pub Vec<Desc>);

/// A registered region. Its memory lives until this handle, its clones and every request and
/// grant on it are dropped; once the handles are, requests on it are refused and its grants
/// revoked.
#[derive(Clone)]
pub struct Region(Arc<RegionHandle>);

struct RegionHandle {
    mem: Arc<RegionMem>,
    agent: Weak<Inner>,
}

impl Drop for RegionHandle {
    fn drop(&mut self) {
        if let Some(agent) = self.agent.upgrade() {
            agent.forget_region(self.mem.id);
        }
    }
}

impl Region {
    #[cfg(feature = "python")]
    pub(crate) fn mem(&self) -> &Arc<RegionMem> {
        &self.0.mem
    }

    pub fn id(&self) -> RegionId {
        RegionId(self.0.mem.id)
    }

    pub fn len(&self) -> u64 {
        self.0.mem.len
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn kind(&self) -> MemKind {
        self.0.mem.kind
    }

    /// The node most of the region's resident pages are on, read back now, `None` if none is; of
    /// device memory, its device's node, if known ([`Agent::register_device`]).
    pub fn numa_node(&self) -> Option<u32> {
        if self.kind() == MemKind::Device {
            return self.0.mem.node.get().copied();
        }
        crate::topology::node_of(self.0.mem.addr, self.0.mem.len)
    }

    /// `len` bytes at `offset`, without a sum.
    pub fn desc(&self, offset: u64, len: u64) -> Desc {
        Desc {
            region: self.id(),
            offset,
            len,
            sum: None,
            count: 1,
            stride: 0,
        }
    }

    /// `count` blocks of `len` bytes at `offset + i * stride`, without a sum: the plain
    /// descriptor [`Self::desc`] gives for one block.
    pub fn desc_strided(&self, offset: u64, len: u64, stride: u64, count: u64) -> Desc {
        if count == 1 {
            return self.desc(offset, len);
        }
        Desc {
            stride,
            count,
            ..self.desc(offset, len)
        }
    }

    /// The whole region as one descriptor.
    pub fn descs(&self) -> DescList {
        DescList(vec![self.desc(0, self.len())])
    }

    /// `len` bytes at `offset` of a host region, lent as [`Bytes`] without a copy: they read the
    /// region's memory in place, and keep it alive while any clone of them lives.
    ///
    /// # Safety
    /// Nothing writes those bytes of the region while any clone of the returned `Bytes` lives.
    pub unsafe fn lend(&self, offset: u64, len: u64) -> Result<Bytes> {
        let mem = &self.0.mem;
        if !mem.kind.is_host() {
            return Err(Error::Invalid(format!(
                "{} memory is not lent as bytes",
                mem.kind.name()
            )));
        }
        if offset.checked_add(len).is_none_or(|end| end > mem.len) {
            return Err(Error::Invalid(format!(
                "{offset}+{len} of a region of {} bytes",
                mem.len
            )));
        }
        let span = Span {
            mem: mem.clone(),
            offset,
            len,
        };
        Ok(Bytes::from_owner(SpanLent(span)))
    }
}

/// Another agent, by its [`Agent::local_meta`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Peer {
    name: String,
    data: Option<String>,
    ctl: Option<String>,
    /// The peer's process ([`process`]) and its id in it: a peer of this process is read and
    /// written by memcpy, not over its addresses.
    process: u64,
    uid: u64,
    /// The addresses of the peer's data NICs, each with its NIC.
    #[serde(default)]
    addrs: Vec<LocalAddr>,
    /// The peer's wire version: 0 of metadata that carries none.
    #[serde(default)]
    wire: u32,
    /// Whether the peer's data server answers watches of arms (`tcp`'s `WATCH_ASK`): false of a
    /// peer whose metadata says nothing of them, which a read of copies then waits for one arm at
    /// a time.
    #[serde(default)]
    pub(crate) arm_watch: bool,
    /// The token that [`Agent::warm_up`] asks the peer's data server for its warm-up arm
    /// with; none of a peer that serves no reads.
    #[serde(default)]
    warm: Option<Token>,
    /// The address of each of the peer's backends that lends ([`Backend::address`]), by name:
    /// none of a peer whose backends lend nothing, whose metadata then carries no such field.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    backends: BTreeMap<String, String>,
}

impl Peer {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether a read of copies from the peer learns of its arms by watching them, every
    /// descriptor pending at once, rather than by waiting for each of the descriptors it reads
    /// next: a source then arms any of a reader's descriptors, up to [`copies_armed`] at once.
    pub fn arm_watch(&self) -> bool {
        self.arm_watch
    }

    pub fn addrs(&self) -> &[LocalAddr] {
        &self.addrs
    }
}

/// An address of an agent's host, and the data NIC that holds it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalAddr {
    pub addr: IpAddr,
    pub nic: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GrantDesc {
    uuid: u64,
    len: u64,
    sum: Option<Sum>,
}

/// Leave for one peer to read (or write) a descriptor list of the agent that gave it, a number of
/// times or until a deadline. The caller carries it to the peer, in any serde format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Grant {
    pub(crate) agent: String,
    id: u64,
    token: Token,
    write: bool,
    descs: Vec<GrantDesc>,
    /// The wire version of the agent that gave the grant: 0 of a grant that carries none.
    #[serde(default)]
    pub(crate) wire: u32,
    /// The backend that lends the grant's descriptors ([`ExposeOpts::via`]), whose namesake in
    /// the reader's agent reads them; none of a grant read over tcp or in process, which then
    /// carries no such field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) via: Option<String>,
}

impl Grant {
    /// The bytes of the grant's descriptors.
    pub fn bytes(&self) -> u64 {
        self.descs.iter().map(|d| d.len).sum()
    }
}

/// How [`Agent::expose`] grants a descriptor list.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ExposeOpts {
    /// The grant's life from its exposure.
    pub timeout: Duration,
    /// The whole reads (or writes) of the list the grant allows.
    pub uses: u32,
    /// Whether the grant is for the peer to write the list rather than read it.
    pub write: bool,
    /// Whether the list's bytes are still landing: each descriptor of the grant is readable only
    /// once [`Agent::landed`] marks it (arms it), and a read waits for each until its own
    /// deadline. For a read grant of host memory only; implied by [`Agent::expose_pending`].
    pub pending: bool,
    /// The backend of this agent's that lends each descriptor as it is armed ([`Backend::lend`]),
    /// for the reader's backend of the same name to read: of a grant of one read exposed by
    /// [`Agent::expose_pending`] only, whose descriptors are armed by [`Agent::land`] in regions
    /// bound to that backend ([`Agent::register_device_for`]). `None`: read over tcp, or in
    /// process.
    pub via: Option<String>,
}

impl ExposeOpts {
    /// For one read, within `timeout`.
    pub fn read(timeout: Duration) -> Self {
        Self {
            timeout,
            uses: 1,
            write: false,
            pending: false,
            via: None,
        }
    }

    /// These options with each descriptor lent through `backend` ([`Self::via`]).
    pub fn via(self, backend: &str) -> Self {
        Self {
            via: Some(backend.to_string()),
            ..self
        }
    }

    /// For one write, within `timeout`.
    pub fn write(timeout: Duration) -> Self {
        Self {
            write: true,
            ..Self::read(timeout)
        }
    }
}

/// One side of a request: local descriptors, or a peer's grant.
// A side is made for a request and moved into its plan, never held in bulk: its size is not
// worth an allocation of the peer's.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum Side {
    Local(DescList),
    Remote(Peer, Grant),
    /// The grants of several peers of other processes, read at once, their descriptors in order
    /// one source list: a request striped across the peers that each hold a part.
    Remotes(Vec<(Peer, Grant)>),
    /// One or more copies (sources) of one descriptor list, read into host memory cut as the
    /// copies are. Each copy is a list of parts, the grants of peers, whose descriptors in order
    /// are the copy's; every copy's are the same count, lengths and sums. A copy of one part is
    /// one peer's grant over the whole list. A part of another process is read over tcp; one of
    /// this process in process, as [`Side::Remote`] reads it, its agent needing no data server.
    /// Each descriptor is read whole from the part that holds it within one copy, one whose arm
    /// of it is there, the copies sharing the descriptors as each serves (from each copy, across
    /// its parts, [`copies::COPIES_IN_FLIGHT_BYTES`] of descriptors in flight at most past its
    /// first [`copies::COPIES_IN_FLIGHT`]); a descriptor is read again from another copy once its
    /// copy fails, which any of its parts failing does, or it lands corrupt. Progress: [`Posted::copies`], per copy, named by its
    /// first part's peer. A descriptor read from one copy leaves its arms at the others, which
    /// their grants' deadlines end unless the caller revokes them or, of pending grants,
    /// withdraws them ([`Agent::withdraw`]).
    Copies(Vec<Vec<(Peer, Grant)>>),
}

/// How a request runs.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ReqOpts {
    /// Each post's deadline, from the post.
    pub timeout: Duration,
    pub verify: Verify,
    /// Sent to the peer once a read of its grant, or a write into it, has landed and checked.
    pub notify: Option<Vec<u8>>,
    /// The most bytes of a chunk of a request that moves through a ring: the request's bytes are
    /// cut into chunks of this many bytes, each one range of a region on each side, none crossing
    /// a descriptor with a sum. Default [`CHUNK_BYTES`]; a multiple of 4 KiB.
    pub chunk_bytes: Option<u64>,
    /// The pinned region whose slots of `chunk_bytes` a request that moves through a ring lands
    /// its chunks in between its hops; default: the agent's own rings ([`RING_SLOTS_PER_DEVICE`]).
    /// A region named here is the ring of every request that names it, one slot to a chunk at a
    /// time.
    pub ring: Option<RegionId>,
    /// Of a read of copies ([`Side::Copies`]): the descriptors, by their index in the copies'
    /// list, that the destination already holds, which are not read. Default none.
    pub have: Vec<usize>,
    /// Of a read of copies: a source whose part has descriptors in flight and lands none of them
    /// for this long is failed, while another source is live. The bound grows as sources fail,
    /// by the request's sources over those live, and is at least twice the source's slowest
    /// landing. A wait for a source's arm is not a stall. Default `None`: a source fails only by
    /// a read's error or a corrupt descriptor.
    pub source_stall: Option<Duration>,
    /// Passes each source descriptor's bytes through the transform into the destination
    /// descriptor of the same index ([`crate::transform`]); default none.
    pub transform: Option<Arc<dyn Transform>>,
}

impl ReqOpts {
    pub fn new(timeout: Duration) -> Self {
        Self {
            timeout,
            verify: Verify::Sums,
            notify: None,
            chunk_bytes: None,
            ring: None,
            have: Vec::new(),
            source_stall: None,
            transform: None,
        }
    }
}

/// The message of a post that admission refuses, here or at a peer.
const TOO_MANY_POSTED: &str = "too many requests in flight";

/// The bytes of a chunk of a request that moves through a ring, unless its options say.
// TODO(v5p chunk and in-flight sweep): jax.experimental.transfer moves 256 MiB chunks. Set this
// from the sweep of chunk bytes and copies in flight that the next v5p cell runs (the xfer_pairs
// bench's `--chunk_mib` and `--in_flight`), not before: on CPU no rate depends on it.
pub const CHUNK_BYTES: u64 = 64 << 20;
/// The most bytes of a group of moves that share a slot of a ring, when each is shorter than this:
/// a request into device memory of many small moves lands in as few chunks and programs as these
/// bytes allow, not one for each move. A group of 64 KiB blocks is 16 moves, and of 16 KiB 64.
const GATHER_BYTES: u64 = 1 << 20;
/// The slots of a ring of an agent's own per device it serves, unless its config says
/// ([`AgentConfig::ring_slots_per_device`]): a chunk for each of the puts an HBM backend keeps in
/// flight per device (`tpu_xfer_jax`'s 2).
pub const RING_SLOTS_PER_DEVICE: u64 = 2;
/// The fewest slots of a ring of an agent's own beyond its devices': chunks whose first hop runs
/// while the devices' second hops are in flight. A ring holds more where a node's memcpy
/// workers need more chunks for a part each ([`AgentConfig::memcpy_part_bytes`]).
pub const RING_LOOKAHEAD: u64 = 4;

/// Pinned slots, `slot` bytes each, that the chunks of requests moving through a ring land in
/// between hops: each slot within one piece of the ring's memory, taken by one chunk at a time
/// and given back once the chunk's last hop has landed.
struct Ring {
    mem: Arc<RegionMem>,
    slot: u64,
    free: Mutex<Vec<u64>>,
    permits: Arc<tokio::sync::Semaphore>,
}

impl Ring {
    /// The ring of the slots of `slot` bytes of `mem`, pinned memory, none crossing a piece.
    fn new(mem: Arc<RegionMem>, slot: u64) -> Result<Arc<Ring>> {
        let piece = match (mem.kind, mem.piece) {
            (MemKind::Pinned, Some(p)) => p,
            _ => return Err(Error::Invalid(format!("region {} is not pinned", mem.id))),
        };
        let mut free = Vec::new();
        let mut at = 0;
        while at + slot <= mem.len {
            if at / piece == (at + slot - 1) / piece {
                free.push(at);
                at += slot;
            } else {
                at = (at / piece + 1) * piece;
            }
        }
        if free.is_empty() {
            return Err(Error::Invalid(format!(
                "region {} holds no slot of {slot} bytes within a piece",
                mem.id
            )));
        }
        // Taken from the end: the lowest offset first.
        free.reverse();
        Ok(Arc::new(Ring {
            permits: Arc::new(tokio::sync::Semaphore::new(free.len())),
            free: Mutex::new(free),
            mem,
            slot,
        }))
    }

    /// A free slot, once there is one.
    async fn take(self: &Arc<Self>) -> Slot {
        let permit = (self.permits.clone().acquire_owned().await).expect("never closed");
        let offset = self
            .free
            .lock()
            .unwrap()
            .pop()
            .expect("a permit's slot is free");
        Slot {
            ring: self.clone(),
            offset,
            _permit: permit,
        }
    }
}

/// A slot of a ring, given back when dropped.
struct Slot {
    ring: Arc<Ring>,
    offset: u64,
    _permit: tokio::sync::OwnedSemaphorePermit,
}

impl Slot {
    /// The slot's first `len` bytes.
    fn span(&self, len: u64) -> Span {
        assert!(
            len <= self.ring.slot,
            "{len} bytes in a slot of {}",
            self.ring.slot
        );
        Span {
            mem: self.ring.mem.clone(),
            offset: self.offset,
            len,
        }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // Before the permit goes, so that the permit's next holder finds the slot free.
        self.ring.free.lock().unwrap().push(self.offset);
    }
}

/// A ring slot lent to the data server for a grant's arm: the slot goes back to its ring once
/// the arm is consumed, revoked or expired.
struct SlotLent {
    span: Span,
    _slot: Slot,
}

impl AsRef<[u8]> for SlotLent {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: a slot the arm alone holds, landed before it was armed.
        unsafe { self.span.bytes() }
    }
}

/// What a request did.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// The bytes the request landed in its destination.
    pub bytes: u64,
    /// The bytes the request read from its source: the destination's but for a request with a
    /// transform, whose source descriptors differ in length from their destinations'.
    pub source_bytes: u64,
    pub seconds: f64,
    /// The bytes the request received over tcp, by local interface ([`Stats::nics`]'s entries),
    /// and their rate over the request's seconds. A write receives none: its peer's read does.
    pub nics: Vec<NicBytes>,
    /// Of a read of copies ([`Side::Copies`]): what it read from each source, in the request's
    /// order, and each descriptor that landed corrupt. Empty for other requests.
    pub sources: Vec<SourceReport>,
    pub corrupt: Vec<Corrupt>,
    /// Each backend the request's batches ran on in this process, in the order of its first
    /// batch: a request through a ring has two, a chunk's first hop and its second, unless one
    /// backend runs both hops (a file into a file). A write's batches are its peer's read, and are
    /// in the peer's agent.
    pub hops: Vec<HopReport>,
    /// The seconds the request's chunks waited for a slot of their ring, summed over its chunks.
    pub ring_wait_s: f64,
    /// Of a read of peers' grants over tcp ([`Side::Remote`], [`Side::Remotes`]): per source
    /// descriptor in the grants' order, the sum its arm was made with
    /// ([`Agent::landed_summed`]), of a descriptor whose grant has no sum of its own and whose
    /// arm carried one; else `None`. Empty for other requests. A CRC-32C of one is checked where
    /// its bytes are in host memory (in a ring's slot, before they move on), unless the agent
    /// takes no CRC at land ([`AgentConfig::chunk_crc`]); a device checksum is the caller's to
    /// check where the bytes landed.
    pub armed_sums: Vec<Option<Sum>>,
    /// Of a request with [`Verify::Deferred`]: the sum each destination descriptor of bytes
    /// landed with, in the destination's order; empty for other requests.
    pub sums: Vec<LandedSum>,
    /// Of a read of peers' grants over tcp: the times a stripe was asked for again after its
    /// stream failed, how many stripes were, and the bytes of the failed attempts, which the
    /// stripes' last attempts overwrote. A stream that the server had closed while it was idle is
    /// replaced without counting. A write's are its peer's read's, in the peer's agent, and a
    /// read of copies' are in [`Stats::tcp_retries`] only.
    pub retries: u64,
    pub retried_stripes: u64,
    pub retried_bytes: u64,
}

impl Report {
    /// The entries of [`Self::sums`] whose descriptor landed with a sum other than the one it was
    /// expected to have: those that have an expected sum.
    pub fn mismatches(&self) -> Vec<LandedSum> {
        (self.sums.iter())
            .filter(|s| s.expected.is_some_and(|e| e != s.got))
            .copied()
            .collect()
    }
}

/// The sum destination descriptor `desc` of a request with [`Verify::Deferred`] landed with
/// (`got`: a CRC-32C where its bytes are in host memory, a file or an object, a device checksum in
/// device memory), and the sum it was expected to have, if its list or its source's had one over
/// the same bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LandedSum {
    pub desc: usize,
    pub got: Sum,
    pub expected: Option<Sum>,
}

/// What one backend's batches of a request did: how many ran, their destinations' bytes, and
/// their seconds, each batch's from its post to its end with its sums checked, summed over the
/// batches (which a ring runs several at once).
#[derive(Debug, Clone, PartialEq)]
pub struct HopReport {
    pub backend: String,
    pub batches: u64,
    pub bytes: u64,
    pub seconds: f64,
}

/// The hops and ring waits of the request running on the task ([`REQUEST_HOPS`]).
#[derive(Default)]
struct HopClock {
    hops: Mutex<Vec<HopReport>>,
    ring_wait_s: Mutex<f64>,
    /// The bytes a transform's source descriptors held, once read.
    source_bytes: AtomicU64,
    /// The sums of a request with [`Verify::Deferred`], in the order they were taken.
    sums: Mutex<Vec<LandedSum>>,
}

impl HopClock {
    fn batch(&self, backend: &str, bytes: u64, seconds: f64) {
        let mut hops = self.hops.lock().unwrap();
        let at = match hops.iter().position(|h| h.backend == backend) {
            Some(at) => at,
            None => {
                hops.push(HopReport {
                    backend: backend.to_string(),
                    batches: 0,
                    bytes: 0,
                    seconds: 0.0,
                });
                hops.len() - 1
            }
        };
        let hop = &mut hops[at];
        hop.batches += 1;
        hop.bytes += bytes;
        hop.seconds += seconds;
    }
}

tokio::task_local! {
    /// The hops of the request whose task this is: set on the task that runs a posted request,
    /// unset on the tasks that serve peers.
    static REQUEST_HOPS: Arc<HopClock>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct NicBytes {
    pub nic: String,
    pub bytes: u64,
    /// GB/s.
    pub rate: f64,
}

/// What the agent has done since it was made.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Stats {
    pub seconds: f64,
    /// The streams to each peer the tcp backend pulls over.
    pub tcp_streams: usize,
    /// The most peers the tcp backend pulls from at once ([`crate::tcp::sources_for`] its
    /// streams): a read from more pulls from each further peer as an earlier one's pulls end.
    pub tcp_sources: usize,
    /// The bytes received and sent over tcp, by local interface: each data NIC of the agent's,
    /// in order, then each local address that no data NIC holds (such as loopback's), by
    /// itself.
    pub nics: Vec<NicStats>,
    /// What the `memcpy` backend's parts copied by workers took, by the node of the workers
    /// that copied them, in node order.
    pub memcpy_parts: Vec<(Option<u32>, PartTimes)>,
    /// The seconds the agent has spent taking the CRC-32Cs of bytes as they landed over tcp or
    /// by a read of copies, summed over the threads that took them: 0 when
    /// [`AgentConfig::chunk_crc`] is false. Disk and object reads' CRC-32Cs are not counted.
    pub crc_s: f64,
    /// The stripes read over tcp that were asked for again after their stream failed, counting
    /// each time ([`Report::retries`]).
    pub tcp_retries: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NicStats {
    pub nic: String,
    pub received: u64,
    pub sent: u64,
    /// GB/s over the agent's seconds.
    pub received_rate: f64,
    pub sent_rate: f64,
}

#[derive(Debug, Clone)]
pub enum Status {
    InProgress { descs_done: usize, bytes_done: u64 },
    Done(Report),
    Failed(Error),
}

/// Bytes a peer sent with a request that landed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Notif {
    pub peer: String,
    pub bytes: Vec<u8>,
    /// Of a write into one of this agent's write grants: the indices of the grant's descriptors
    /// whose landed bytes matched the descriptor's sum. A write whose bytes land with another sum
    /// fails and notifies nothing, so a descriptor of no sum, or of a CRC-32C that the agent does
    /// not take as bytes land over tcp ([`AgentConfig::chunk_crc`]), is not in it. Empty of any
    /// other notification.
    pub verified: Vec<usize>,
}

#[derive(Default)]
struct NotifQueue {
    queue: Mutex<VecDeque<Notif>>,
    pushed: Notify,
}

/// The agent's notifications, in arrival order; every handle takes from the one queue.
#[derive(Clone)]
pub struct Notifications(Arc<NotifQueue>);

impl Notifications {
    pub async fn recv(&self) -> Notif {
        loop {
            let pushed = self.0.pushed.notified();
            if let Some(n) = self.try_recv() {
                return n;
            }
            pushed.await;
        }
    }

    pub fn try_recv(&self) -> Option<Notif> {
        self.0.queue.lock().unwrap().pop_front()
    }
}

#[derive(Debug, Clone)]
pub struct AgentConfig {
    /// The `ip:port` the agent serves its grants and control messages on, which peers must reach;
    /// port 0 picks one. `None`: the agent exposes nothing and takes no writes.
    pub listen: Option<String>,
    /// Requests posted and not ended at once, at most: a post past it is `Busy`.
    pub max_posted: usize,
    /// Worker threads per NUMA node, for the CPU work of moves.
    pub threads_per_node: usize,
    /// The smallest part the `memcpy` backend cuts a batch into for its workers: a node's parts
    /// are its bytes of the batch over its workers, of at least this many. A positive multiple of
    /// 4 KiB; default [`crate::memcpy::PART_BYTES`].
    pub memcpy_part_bytes: u64,
    /// The streams to each peer the tcp backend pulls over. `None`: [`default_streams`] of the
    /// data NICs and the host's TPU functions.
    pub tcp_streams: Option<usize>,
    /// The host's data NICs, in place of those read from sysfs ([`Topology::nics`]): the NICs
    /// the agent's metadata and stats name, and its tcp streams are counted for.
    pub nics: Option<Vec<Nic>>,
    /// Whether the agent takes the CRC-32C of bytes as they land over tcp, of each stripe, and
    /// of each descriptor a read of copies lands ([`CopiesState::landed_crcs`]), and checks them
    /// against their descriptors' CRC-32Cs. Default true. When false, neither is done: the
    /// CRC-32C of a descriptor landed over tcp or by a read of copies, whether the request's,
    /// the grant's or the one its source armed it with, is not checked, and `landed_crcs` holds
    /// none. A device checksum is still checked where the bytes land in device memory, and disk
    /// and object reads and the other moves within the process keep their CRC-32Cs.
    pub chunk_crc: bool,
    /// The slots of a ring of the agent's own per device it serves, beside its lookahead
    /// ([`RING_LOOKAHEAD`]): a ring that a backend allocated for a device serves that device
    /// alone, and a ring of the agent's own memory every TPU function on its node. At least the
    /// moves an HBM backend keeps in flight per device; at least 1; default
    /// [`RING_SLOTS_PER_DEVICE`].
    pub ring_slots_per_device: u64,
    /// The most bytes the agent has pulled over tcp from one peer and not landed, over all its
    /// reads: a pull asks a peer for the bytes of a part of itself only once the window has room
    /// for them, in the order the peer's arms are made, and a descriptor longer than the window
    /// is pulled in parts of at most the window. At least 1 KiB; default `None`, no bound.
    pub tcp_window_bytes: Option<u64>,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            listen: None,
            max_posted: 1024,
            // A ring's first hop is copied by the workers of its source's node alone: on a v5p host,
            // 16 of them were busy 91% of a ring from pageable memory into HBM, which they held to
            // 78 GB/s against the pool into HBM's 100 to 106. 24 would be busy about 61% at
            // that rate.
            threads_per_node: 24,
            memcpy_part_bytes: crate::memcpy::PART_BYTES,
            tcp_streams: None,
            nics: None,
            chunk_crc: true,
            ring_slots_per_device: RING_SLOTS_PER_DEVICE,
            tcp_window_bytes: None,
        }
    }
}

/// What the agent remembers of a grant it gave, for its revoke and for writes into it.
struct GrantRec {
    token: Token,
    regions: Vec<u64>,
    /// A read grant's arms at the data server, one per descriptor (of a pending grant, armed only
    /// once marked landed), and their spans (none of a grant whose memory is bound at land).
    uuids: Vec<u64>,
    spans: Vec<Span>,
    /// The reads left and the deadline of a read grant of an agent that listens on nothing,
    /// which only agents of its process read; at the data server, the arms count them.
    unarmed: Option<(u32, Instant)>,
    /// A write grant's destination and its writes left.
    write: Option<WriteRec>,
    /// A grant of device memory: stops the task that lands its spans in host memory and lends
    /// them, which holds the receiver while it runs.
    lending: Option<watch::Sender<bool>>,
    /// A pending read grant's ([`ExposeOpts::pending`]) descriptors armed so far.
    pending: Option<Pending>,
    /// The backend that lends a grant's descriptors as each is armed ([`ExposeOpts::via`]), under
    /// its arm's uuid of `uuids`, rather than the data server.
    via: Option<Arc<dyn Backend>>,
}

/// Which descriptors of a pending read grant are armed (marked landed, or bound by a land, and
/// not withdrawn since), what each armed one lends, and what each one's arm at the data server
/// is made with. Readers in this process wait on `landed`, which is dropped with the grant.
struct Pending {
    landed: watch::Sender<Vec<bool>>,
    armed: Vec<Option<Armed>>,
    lens: Vec<u64>,
    /// The grant's sums, given at the exposure; a descriptor without one may be armed with one.
    sums: Vec<Option<Sum>>,
    /// Whether each descriptor's memory is bound as [`Agent::land`] arms it, rather than given at
    /// the exposure.
    unbound: bool,
    deadline: Instant,
    uses: u32,
}

impl Pending {
    fn new(descs: &[GrantDesc], unbound: bool, deadline: Instant, uses: u32) -> Self {
        Self {
            landed: watch::Sender::new(vec![false; descs.len()]),
            armed: descs.iter().map(|_| None).collect(),
            lens: descs.iter().map(|d| d.len).collect(),
            sums: descs.iter().map(|d| d.sum).collect(),
            unbound,
            deadline,
            uses,
        }
    }

    /// Tells the readers in this process which descriptors are armed now.
    fn publish(&self) {
        let now: Vec<bool> = self.armed.iter().map(Option::is_some).collect();
        self.landed.send_if_modified(|l| {
            let changed = *l != now;
            *l = now;
            changed
        });
    }
}

/// An armed descriptor of a pending read grant: what it lends.
struct Armed {
    lending: Arc<Lending>,
    /// Resolves once every clone of `lending` has been dropped.
    gone: oneshot::Receiver<()>,
    /// Set once the descriptor is taken back or the grant ends: the data server's stripes of it
    /// being sent stop.
    stop: watch::Sender<bool>,
}

/// The span an armed descriptor of a pending read grant lends, to the grant, to its arm at the
/// data server and to each read in this process that takes it, and the descriptor's sum: the
/// grant's, else the one it was armed with, if any. Dropped once all of them have let go of it,
/// which resolves [`Armed::gone`].
struct Lending {
    span: Span,
    sum: Option<Sum>,
    _dropped: oneshot::Sender<()>,
}

impl AsRef<[u8]> for Lending {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: an armed descriptor's memory, which its caller writes no more while it is armed
        // and reads take it.
        unsafe { self.span.bytes() }
    }
}

/// A pending read grant's descriptors armed, as a reader in this process watches them.
type Landed = watch::Receiver<Vec<bool>>;

/// A read of one of an agent's read grants by a reader in this process ([`Inner::claim_read`]).
enum Claimed {
    /// Of a grant not pending: its source spans, read at once.
    Whole(Vec<Span>),
    /// Of a pending grant: its descriptors' lengths, and which are armed as that changes.
    Pending(Vec<u64>, Landed),
}

struct WriteRec {
    spans: Vec<Span>,
    /// The sum each destination descriptor's bytes must land with, as the grant was exposed.
    sums: Vec<Option<Sum>>,
    uses: u32,
    deadline: Instant,
}

/// A NUMA node, if any, slot bytes, and the backend that allocated the ring's memory and the
/// device it allocated it for, if one did: the key of a ring of the agent's own.
type NodeSlot = (Option<u32>, u64, Option<(String, u32)>);

/// Slot bytes and a NUMA node, if any: the key of a transform's ring of source bytes.
type ScratchSlot = (u64, Option<u32>);

/// A device's NUMA node and id, each if known: what a request's ring of the agent's own is for.
type NodeDevice = (Option<u32>, Option<u32>);

struct Inner {
    name: String,
    uid: u64,
    rt: Handle,
    max_posted: usize,
    next_id: AtomicU64,
    regions: Mutex<HashMap<u64, Weak<RegionMem>>>,
    grants: Mutex<HashMap<u64, GrantRec>>,
    /// Picked per pair, the last added first.
    backends: Mutex<Vec<Arc<dyn Backend>>>,
    client: ChunkClient,
    data: Option<ChunkServer>,
    ctl: Option<(SocketAddr, JoinHandle<()>)>,
    notifs: Arc<NotifQueue>,
    posted: AtomicUsize,
    topology: Topology,
    nics: Vec<Nic>,
    tcp_streams: usize,
    /// [`AgentConfig::chunk_crc`], and the time spent taking the CRC-32Cs of the copies a read of
    /// copies makes in process; the tcp stripes' is the client's.
    chunk_crc: bool,
    crc_time: Arc<CrcTime>,
    /// The agent's relays ([`crate::dist::relay`]) by broadcast id, while they are open.
    relays: Mutex<BTreeMap<String, Weak<crate::dist::relay::Shared>>>,
    made: std::time::Instant,
    workers: Arc<Workers>,
    memcpy: Arc<MemcpyBackend>,
    #[cfg(feature = "gcs")]
    stores: crate::object::Stores,
    ring_slots_per_device: u64,
    /// The agent's own rings, by node, slot bytes and the backend and device they were allocated
    /// for, and the rings of regions requests named, by region and slot bytes, while a request
    /// holds them.
    own_rings: Mutex<HashMap<NodeSlot, Arc<Ring>>>,
    named_rings: Mutex<HashMap<(u64, u64), Weak<Ring>>>,
    /// The rings a transform's source bytes land in, by slot bytes and node.
    xform_scratch: Mutex<HashMap<ScratchSlot, Arc<Ring>>>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        if let Some((_, task)) = &self.ctl {
            task.abort();
        }
        agents().lock().unwrap().remove(&self.uid);
    }
}

/// This process's id among the agents' processes, random.
fn process() -> u64 {
    static PROCESS: OnceLock<u64> = OnceLock::new();
    *PROCESS.get_or_init(|| u64::from_le_bytes(random()))
}

/// The agents of this process, by uid.
fn agents() -> &'static Mutex<HashMap<u64, Weak<Inner>>> {
    static AGENTS: OnceLock<Mutex<HashMap<u64, Weak<Inner>>>> = OnceLock::new();
    AGENTS.get_or_init(Mutex::default)
}

/// The agent of this process that `peer` is.
fn local_agent(peer: &Peer) -> Result<Arc<Inner>> {
    let agent = agents()
        .lock()
        .unwrap()
        .get(&peer.uid)
        .and_then(Weak::upgrade);
    agent.ok_or_else(|| Error::PeerFailed(format!("{} is gone", peer.name)))
}

/// A process's or an engine's agent. Cheap to clone: the clones are the one agent.
#[derive(Clone)]
pub struct Agent(Arc<Inner>);

/// The error of a failed connect or warm-up to the data server at `addr`.
fn tcp_failed(addr: &str) -> impl Fn(PullError) -> Error + '_ {
    move |e| match e {
        PullError::Io(e) => Error::PeerFailed(format!("{addr}: {e}")),
        e => e.into(),
    }
}

/// Random bytes from the kernel.
pub(crate) fn random<const N: usize>() -> [u8; N] {
    let mut out = [0u8; N];
    let mut at = 0;
    while at < N {
        // SAFETY: writes at most `N - at` bytes into `out` past `at`.
        let n = unsafe { libc::getrandom(out[at..].as_mut_ptr().cast(), N - at, 0) };
        assert!(n > 0, "getrandom: {}", std::io::Error::last_os_error());
        at += n as usize;
    }
    out
}

/// A span lent out to be read: to the data server for a read grant, to an upload, or as bytes
/// ([`Region::lend`]).
pub(crate) struct SpanLent(pub(crate) Span);

impl AsRef<[u8]> for SpanLent {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: a lent span is a read grant's, which the server alone reads while armed, or a
        // request's source; the caller keeps writes off memory it exposes or moves from.
        unsafe { self.0.bytes() }
    }
}

impl Agent {
    /// An agent named `name`, made within a tokio runtime, whose tasks it runs on.
    pub fn new(name: &str, cfg: AgentConfig) -> Result<Agent> {
        Self::with_topology(name, cfg, Topology::read())
    }

    /// [`Self::new`] on a host of `topology`.
    pub(crate) fn with_topology(name: &str, cfg: AgentConfig, topology: Topology) -> Result<Agent> {
        let rt = Handle::try_current()
            .map_err(|_| Error::Invalid("an agent is made within a tokio runtime".into()))?;
        let _in = rt.enter();
        let part = cfg.memcpy_part_bytes;
        if part == 0 || !part.is_multiple_of(pool::PAGE as u64) {
            return Err(Error::Invalid(format!(
                "a memcpy part of {part} bytes: a positive multiple of {} bytes",
                pool::PAGE
            )));
        }
        if cfg.ring_slots_per_device == 0 {
            return Err(Error::Invalid(
                "ring_slots_per_device of 0: a ring holds a slot a device at least".into(),
            ));
        }
        if let Some(w) = cfg.tcp_window_bytes.filter(|&w| w < 1024) {
            return Err(Error::Invalid(format!(
                "tcp_window_bytes of {w}: a window holds 1 KiB at least"
            )));
        }
        let nics = cfg
            .nics
            .unwrap_or_else(|| topology.nics().cloned().collect());
        let (data, ctl) = match &cfg.listen {
            Some(listen) => {
                let addr: SocketAddr = listen
                    .parse()
                    .map_err(|e| Error::Invalid(format!("listen address {listen:?}: {e}")))?;
                let data = std::net::TcpListener::bind(addr)?;
                let data = ChunkServer::from_std(data, &nics)?;
                let ctl = std::net::TcpListener::bind(SocketAddr::new(addr.ip(), 0))?;
                ctl.set_nonblocking(true)?;
                (Some(data), Some(TcpListener::from_std(ctl)?))
            }
            None => (None, None),
        };
        let accelerators = topology.devices().len();
        let tcp_streams = (cfg.tcp_streams).unwrap_or_else(|| default_streams(&nics, accelerators));
        // An agent's streams leave from the address it listens on, if it names one, so that its
        // traffic both ways is over that address's NIC; but to a peer that lists data addresses
        // on two or more NICs, from an agent of two or more, the stripes are spread over the
        // pairs of the two ends' NICs.
        let bind = (cfg.listen.as_deref())
            .and_then(|l| l.parse::<SocketAddr>().ok())
            .map(|a| a.ip())
            .filter(|ip| !ip.is_unspecified());
        let client = ChunkClient::bound(tcp_streams, bind).with_nics(nics.clone());
        let client = match cfg.tcp_window_bytes {
            Some(bytes) => client.with_window(bytes),
            None => client,
        };
        let tcp: Arc<dyn Backend> = Arc::new(TcpBackend::new(client.clone(), cfg.chunk_crc));
        if !cfg.chunk_crc {
            eprintln!(
                "tpu-xfer: {name}: chunk_crc is off: no CRC-32C is taken of bytes landed over \
                 tcp or by a read of copies, and their descriptors' CRC-32Cs are not checked; \
                 device checksums still are"
            );
        }
        let workers = Arc::new(Workers::new(&topology, cfg.threads_per_node));
        let memcpy = Arc::new(MemcpyBackend::new(workers.clone(), part));
        let disk: Arc<dyn Backend> = Arc::new(DiskBackend::new(workers.clone()));
        let backends: Vec<Arc<dyn Backend>> = vec![
            tcp,
            memcpy.clone(),
            disk,
            #[cfg(feature = "gcs")]
            Arc::new(crate::object::ObjectBackend::new(rt.clone())),
        ];
        let uid = u64::from_le_bytes(random());
        let inner = Arc::new_cyclic(|me: &Weak<Inner>| {
            let ctl = ctl.map(|l| {
                let addr = l.local_addr().expect("a bound listener has an address");
                (addr, tokio::spawn(serve_ctl(l, me.clone())))
            });
            Inner {
                name: name.to_string(),
                uid,
                rt: rt.clone(),
                max_posted: cfg.max_posted,
                next_id: AtomicU64::new(1),
                regions: Mutex::default(),
                grants: Mutex::default(),
                backends: Mutex::new(backends),
                client,
                data,
                ctl,
                notifs: Arc::default(),
                posted: AtomicUsize::new(0),
                topology,
                nics,
                tcp_streams,
                chunk_crc: cfg.chunk_crc,
                crc_time: Arc::default(),
                relays: Mutex::default(),
                made: std::time::Instant::now(),
                workers,
                memcpy,
                #[cfg(feature = "gcs")]
                stores: crate::object::Stores::default(),
                ring_slots_per_device: cfg.ring_slots_per_device,
                own_rings: Mutex::default(),
                named_rings: Mutex::default(),
                xform_scratch: Mutex::default(),
            }
        });
        agents().lock().unwrap().insert(uid, Arc::downgrade(&inner));
        Ok(Agent(inner))
    }

    pub fn name(&self) -> &str {
        &self.0.name
    }

    pub fn topology(&self) -> &Topology {
        &self.0.topology
    }

    /// Has the tcp backend pull from at most `most` peers at once, or with `None`, from
    /// [`crate::tcp::sources_for`] its streams.
    #[cfg(feature = "python")]
    pub(crate) fn force_tcp_sources(&self, most: Option<usize>) {
        let most = most.unwrap_or_else(|| crate::tcp::sources_for(self.0.tcp_streams));
        self.0.client.set_sources(most);
    }

    /// The grants this agent holds that have not ended.
    #[cfg(test)]
    pub(crate) fn grant_count(&self) -> usize {
        self.0.grants.lock().unwrap().len()
    }

    pub fn stats(&self) -> Stats {
        let seconds = self.0.made.elapsed().as_secs_f64();
        let sent = self.0.data.as_ref().map(|d| d.sent_by_addr());
        let by_nic = self
            .0
            .by_nic([self.0.client.received_by_addr(), sent.unwrap_or_default()]);
        let rate = |bytes: u64| bytes as f64 / seconds / 1e9;
        let nics = (by_nic.into_iter())
            .map(|(nic, [received, sent])| NicStats {
                nic,
                received,
                sent,
                received_rate: rate(received),
                sent_rate: rate(sent),
            })
            .collect();
        Stats {
            seconds,
            tcp_streams: self.0.tcp_streams,
            tcp_sources: self.0.client.sources(),
            nics,
            memcpy_parts: self.0.memcpy.part_times(),
            crc_s: self.crc_seconds(),
            tcp_retries: self.0.client.retries(),
        }
    }

    /// `bytes` of pinned host memory in pieces of `piece` bytes, bound to NUMA node `numa`
    /// (default: the node of the TPU functions, if they report one; Invalid, naming their nodes,
    /// if they are on more than one) and faulted in by that node's workers before this returns.
    /// Where the backend that moves pinned memory into device memory allocates pinned memory
    /// ([`Backend::allocates`]) and `device` is given, the memory is that backend's for `device`
    /// ([`RegionInfo::device`]), placed on the node and in huge pages as the agent's own pools
    /// are, as far as the kernel moves and collapses the pages the backend faulted in, and its
    /// node is read back from its pages: it moves to and from `device` in one hop, and to and
    /// from other devices through a ring. Otherwise it is the agent's own, which moves to and from
    /// devices through a ring where the backend allocates pinned memory. `piece` is a positive
    /// multiple of 4 KiB that divides `bytes`.
    pub fn alloc_pinned(
        &self,
        bytes: u64,
        piece: u64,
        numa: Option<u32>,
        device: Option<u32>,
    ) -> Result<Region> {
        let node = match numa {
            Some(n) => Some(n),
            None => self.0.topology.device_node()?,
        };
        self.pinned_on(bytes, piece, node, device)
    }

    /// [`Self::alloc_pinned`] for `device`, bound to `node` or to none.
    fn pinned_on(
        &self,
        bytes: u64,
        piece: u64,
        node: Option<u32>,
        device: Option<u32>,
    ) -> Result<Region> {
        type Owner = Box<dyn std::any::Any + Send + Sync>;
        let by = self.0.allocator().zip(device);
        let (base, owner): (usize, Owner) = match &by {
            Some((b, device)) => {
                pool::check_pieces(bytes as usize, piece as usize)?;
                let (addr, owner) = b.alloc_pinned(bytes, node, *device)?;
                if !addr.is_multiple_of(pool::PAGE) {
                    return Err(Error::Backend {
                        name: b.name().to_string(),
                        msg: format!("it allocated pinned memory at {addr:#x}, not at a page"),
                    });
                }
                // Placed as a pool of the agent's own is, advised for huge pages and preferring
                // the node, before the node's workers fault in the pages not yet faulted. The
                // backend may have faulted pages in already, wherever and in whatever size its
                // allocator did (on v5p, libtpu's pinned_host arrays land on either node whatever
                // the node of the thread that puts them, mostly in base pages): the workers move
                // those to the node and collapse them into huge pages.
                if let Some(n) = node {
                    pool::advise_huge(addr, bytes as usize)?;
                    pool::prefer_node(addr, bytes as usize, n)?;
                }
                (addr, owner)
            }
            None => {
                let mapped = Arc::new(Pool::new(bytes as usize, piece as usize, node)?);
                (mapped.addr(), Box::new(mapped) as Owner)
            }
        };
        // The node the backend's pages already there are moved to, and collapsed on.
        let placing = node.filter(|_| by.is_some());
        let threads = self.0.workers.threads() as u64;
        let part = (bytes / piece).div_ceil(threads) * piece;
        let jobs = (0..bytes)
            .step_by(part as usize)
            .map(|at| {
                let len = part.min(bytes - at) as usize;
                let at = base + at as usize;
                Box::new(move || {
                    if let Some(n) = placing {
                        pool::move_to_node(at, len, n);
                    }
                    for page in (0..len).step_by(pool::PAGE) {
                        // SAFETY: a page of the pool's memory, which nothing else touches
                        // before the region is handed out.
                        unsafe { ((at + page) as *mut u8).write_volatile(0) };
                    }
                    if placing.is_some() {
                        pool::collapse(at, len);
                    }
                }) as Job
            })
            .collect();
        // Pages the allocation left unfaulted are faulted on the node. The pages of the
        // backend's memory that the kernel would not move (pinned for DMA) stay where they are,
        // so its node is read back from its pages.
        self.0.workers.run_all(node, jobs);
        let (kind, memory) = (MemKind::Pinned, Backing::Memory);
        let bound = node.filter(|_| by.is_none());
        let (by, device) = by.map(|(b, d)| (b.name().to_string(), d)).unzip();
        let piece = Some(piece);
        let region = self.register_mem(kind, base, bytes, piece, memory, None, by, device, owner);
        if let Some(n) = bound {
            region
                .0
                .mem
                .node
                .set(n)
                .expect("a new region's node is unset");
        }
        Ok(region)
    }

    /// Adds `backend`, which moves its pairs from now in place of any added before it, and tells
    /// it of every region registered so far of a kind it moves.
    pub fn add_backend(&self, backend: Arc<dyn Backend>) {
        let live: Vec<Arc<RegionMem>> = {
            let regions = self.0.regions.lock().unwrap();
            regions.values().filter_map(Weak::upgrade).collect()
        };
        for mem in live {
            if moves_region(&*backend, &mem) {
                register_with(&backend, &mem);
            }
        }
        self.0.backends.lock().unwrap().push(backend);
    }

    /// Registers `bytes` of the memory of device `device`, which `owner` holds and only an added
    /// backend moves, through the region's owner ([`Span::owner`]): kept registered until the
    /// region's handles and every request on it are dropped. `device` is the backend's id of the
    /// device ([`RegionInfo::device`]). The device is on NUMA node `node`, if known; else on the
    /// node of the TPU functions, if they are all on one; else on none known.
    pub fn register_device(
        &self,
        bytes: u64,
        device: u32,
        node: Option<u32>,
        owner: Box<dyn std::any::Any + Send + Sync>,
    ) -> Region {
        self.device_region(None, bytes, device, node, owner)
    }

    /// [`Self::register_device`] of memory that only `backend` moves: no other backend is told of
    /// the region, and a request that would move it through another is refused. Its owner is what
    /// that backend moves, of whatever shape the backend takes.
    pub fn register_device_for(
        &self,
        backend: &str,
        bytes: u64,
        device: u32,
        node: Option<u32>,
        owner: Box<dyn std::any::Any + Send + Sync>,
    ) -> Region {
        self.device_region(Some(backend.to_string()), bytes, device, node, owner)
    }

    fn device_region(
        &self,
        bound: Option<String>,
        bytes: u64,
        device: u32,
        node: Option<u32>,
        owner: Box<dyn std::any::Any + Send + Sync>,
    ) -> Region {
        let (kind, memory, device) = (MemKind::Device, Backing::Device, Some(device));
        let region = self.register_mem(kind, 0, bytes, None, memory, bound, None, device, owner);
        let one = || self.0.topology.device_node().ok().flatten();
        if let Some(n) = node.or_else(one) {
            region
                .0
                .mem
                .node
                .set(n)
                .expect("a new region's node is unset");
        }
        region
    }

    /// Registers `bytes` of host memory at `ptr`, kept registered with `owner` until the region's
    /// handles and every request and grant on it are dropped.
    ///
    /// # Safety
    /// `ptr` is valid for reads and writes of `bytes` bytes until `owner` is dropped, and nothing
    /// else writes the bytes a request reads or reads the bytes it writes while it runs.
    pub unsafe fn register_host(
        &self,
        ptr: *mut u8,
        bytes: u64,
        kind: HostKind,
        owner: Box<dyn std::any::Any + Send + Sync>,
    ) -> Result<Region> {
        let (kind, piece) = match kind {
            HostKind::Pageable => (MemKind::Host, None),
            HostKind::Pinned { piece: 0 } => {
                return Err(Error::Invalid("pinned memory in pieces of no bytes".into()))
            }
            HostKind::Pinned { piece } => (MemKind::Pinned, Some(piece)),
        };
        let (memory, addr) = (Backing::Memory, ptr as usize);
        Ok(self.register_mem(kind, addr, bytes, piece, memory, None, None, None, owner))
    }

    /// Registers `bytes` of pageable host memory at `ptr` that requests only read, kept
    /// registered with `owner` as [`Self::register_host`] keeps memory: refused as a
    /// destination and in a grant of writes.
    ///
    /// # Safety
    /// `ptr` is valid for reads of `bytes` bytes until `owner` is dropped, and nothing writes
    /// the bytes while a request reads them.
    pub unsafe fn register_host_readonly(
        &self,
        ptr: *const u8,
        bytes: u64,
        owner: Box<dyn std::any::Any + Send + Sync>,
    ) -> Region {
        let addr = ptr as usize;
        let (kind, read_only) = (MemKind::Host, Backing::ReadOnly);
        self.register_mem(kind, addr, bytes, None, read_only, None, None, None, owner)
    }

    #[allow(clippy::too_many_arguments)]
    fn register_mem(
        &self,
        kind: MemKind,
        addr: usize,
        len: u64,
        piece: Option<u64>,
        backing: Backing,
        bound: Option<String>,
        allocated_by: Option<String>,
        device: Option<u32>,
        owner: Box<dyn std::any::Any + Send + Sync>,
    ) -> Region {
        let id = self.0.next_id();
        let mem = Arc::new(RegionMem {
            id,
            kind,
            addr,
            len,
            piece,
            device,
            node: OnceLock::new(),
            backing,
            bound,
            allocated_by,
            registered: Mutex::default(),
            owner,
        });
        let backends = self.0.backends.lock().unwrap().clone();
        for b in backends.iter().filter(|b| moves_region(&***b, &mem)) {
            register_with(b, &mem);
        }
        let weak = Arc::downgrade(&mem);
        self.0.regions.lock().unwrap().insert(id, weak);
        Region(Arc::new(RegionHandle {
            mem,
            agent: Arc::downgrade(&self.0),
        }))
    }

    /// Registers `bytes` of the file at `path`, opened as `mode` says: for a write, created and
    /// grown to `bytes` if need be. A file read must hold `bytes`.
    pub fn register_file(&self, path: &Path, bytes: u64, mode: FileMode) -> Result<Region> {
        let named = |e: std::io::Error| -> Error {
            std::io::Error::new(e.kind(), format!("{}: {e}", path.display())).into()
        };
        let mut open = OpenOptions::new();
        open.read(true).write(mode.write).create(mode.write);
        let file = open.open(path).map_err(named)?;
        let size = file.metadata().map_err(named)?.len();
        if size < bytes {
            if !mode.write {
                return Err(Error::Invalid(format!(
                    "{} holds {size} bytes, not the {bytes} registered",
                    path.display()
                )));
            }
            file.set_len(bytes).map_err(named)?;
        }
        let (file, align) = if mode.direct {
            let align = dio_align(path)?;
            let mut open = OpenOptions::new();
            open.read(true)
                .write(mode.write)
                .custom_flags(libc::O_DIRECT);
            (open.open(path).map_err(named)?, align)
        } else {
            (file, 1)
        };
        let (kind, file) = (MemKind::File, Backing::File(FileMem { file, align }));
        Ok(self.register_mem(kind, 0, bytes, None, file, None, None, None, Box::new(())))
    }

    /// Registers the object at `url`: `gs://bucket/key` in GCS, or a path's file in its local
    /// directory's store. With `bytes`, an object of that many bytes, to write or to read, which
    /// is not looked up; without, the object as it is, its size, and the CRC-32C and generation
    /// its store reports for it (GCS does), looked up here: a read of it whole is checked against
    /// that CRC, and a read of it is of that generation, which fails as not found once the object
    /// is replaced.
    #[cfg(feature = "gcs")]
    pub async fn register_object(&self, url: &str, bytes: Option<u64>) -> Result<Region> {
        let (objects, key) = self.0.stores.object(url)?;
        let (len, crc32c, generation) = match bytes {
            Some(n) => (n, None, None),
            None => {
                let info = objects.head(&key).await?.ok_or_else(|| {
                    let missing = format!("{url}: no such object");
                    Error::from(std::io::Error::new(std::io::ErrorKind::NotFound, missing))
                })?;
                (info.bytes, info.crc32c, info.generation)
            }
        };
        let object = Backing::Object(crate::object::ObjectMem {
            objects,
            key,
            crc32c,
            generation,
        });
        let kind = MemKind::Object;
        Ok(self.register_mem(kind, 0, len, None, object, None, None, None, Box::new(())))
    }

    /// [`Self::register_object`] of each of `objects`, a url and its `bytes`, in order, with
    /// their lookups run at once, up to 64: for the many keys of many servers that one request
    /// reads.
    #[cfg(feature = "gcs")]
    pub async fn register_objects(&self, objects: &[(&str, Option<u64>)]) -> Result<Vec<Region>> {
        use futures::{StreamExt, TryStreamExt};
        let registering = futures::stream::iter(objects);
        let registered = registering.map(|&(url, bytes)| self.register_object(url, bytes));
        registered.buffered(64).try_collect().await
    }

    /// Registers `bytes`, owned by the region.
    pub fn register_vec(&self, mut bytes: Vec<u8>) -> Region {
        let (ptr, len) = (bytes.as_mut_ptr(), bytes.len() as u64);
        // SAFETY: the vector's buffer, kept by its owner, the region; requests are the only
        // writers of a registered vector, which nothing else can reach.
        unsafe { self.register_host(ptr, len, HostKind::Pageable, Box::new(bytes)) }
            .expect("host memory registers")
    }

    /// The bytes a peer's [`Self::load_remote`] takes: the agent's name and addresses.
    pub fn local_meta(&self) -> Vec<u8> {
        serde_json::to_vec(&self.0.peer()).expect("a peer encodes")
    }

    /// The peer whose [`Self::local_meta`] is `meta`; opens the streams to it in the background.
    /// Refuses metadata of another wire version.
    pub fn load_remote(&self, meta: &[u8]) -> Result<Peer> {
        let peer: Peer = serde_json::from_slice(meta)
            .map_err(|e| Error::Invalid(format!("a peer's metadata: {e}")))?;
        check_wire(peer.wire, &peer.name)?;
        if let Some(addr) = peer.data.clone() {
            let client = self.0.client.clone();
            self.0.rt.spawn(async move {
                // A failed warm-up is the first request's failure to report.
                let _ = client.connect(&addr).await;
            });
        }
        Ok(peer)
    }

    /// Opens the streams to `peer` that are not open yet, and returns once they are: the pair's
    /// first traffic is paid here rather than in a request. A peer of this process needs none.
    /// Refuses a peer of another wire version.
    pub async fn connect(&self, peer: &Peer) -> Result<()> {
        check_wire(peer.wire, &peer.name)?;
        if peer.process == process() {
            return Ok(());
        }
        let addr = peer
            .data
            .as_ref()
            .ok_or_else(|| Error::Invalid(format!("{} serves no reads", peer.name)))?;
        self.0.client.connect(addr).await.map_err(tcp_failed(addr))
    }

    /// Brings the streams to `peer` up to speed before the first request that uses them: opens
    /// them as [`Self::connect`] does, then carries traffic over each, taking the peer's warm-up
    /// arm and discarding the bytes, until the stream has carried `bytes_per_stream` bytes or
    /// `seconds` have passed, whichever is first, checked after each request of
    /// [`crate::tcp::WARM_REQUEST_BYTES`]: so a stream carries at least one request, and the
    /// call ends within about a request of its bound. Returns the bytes carried over all the
    /// streams and the seconds it took. The warm-up arm takes none of the peer's grants, and
    /// its bytes are counted in no [`Stats`]. A peer of this process needs none.
    pub async fn warm_up(
        &self,
        peer: &Peer,
        bytes_per_stream: u64,
        seconds: f64,
    ) -> Result<Warmed> {
        check_wire(peer.wire, &peer.name)?;
        if peer.process == process() {
            return Ok(Warmed::default());
        }
        let no_reads = || Error::Invalid(format!("{} serves no reads", peer.name));
        let addr = peer.data.as_ref().ok_or_else(no_reads)?;
        let warm = peer.warm.ok_or_else(no_reads)?;
        let warmed = self.0.client.warm_up(addr, warm, bytes_per_stream, seconds);
        warmed.await.map_err(tcp_failed(addr))
    }

    /// Grants a peer reads (or writes) of `descs`; with [`ExposeOpts::pending`], reads of each
    /// descriptor only once [`Self::landed`] marks it.
    pub fn expose(&self, descs: &DescList, opts: ExposeOpts) -> Result<Grant> {
        if let Some(via) = &opts.via {
            return Err(Error::Invalid(format!(
                "a grant lent through {via} is exposed pending, its descriptors landed one by one"
            )));
        }
        let spans = if opts.write {
            self.0.resolve_writable(descs)?
        } else {
            self.0.resolve(descs)?
        };
        let sums = sums_of(&descs.0);
        let deadline = Instant::now() + opts.timeout;
        self.0.grant(
            &descs.0,
            spans,
            sums,
            deadline,
            opts.uses,
            opts.write,
            opts.pending,
        )
    }

    /// Makes descriptors `descs` (indices into its descriptor list) of `grant`, one of this
    /// agent's pending read grants, readable (arms them): the caller has landed their bytes and
    /// writes them no more. A reader waiting for one gets it now. Marking a descriptor armed
    /// already does nothing. `Invalid` unless `grant` is a pending read grant of this agent's,
    /// not one of [`Self::expose_pending`]'s, and each index is in it; `Revoked` once the grant
    /// has ended (revoked or expired).
    pub fn landed(&self, grant: &Grant, descs: &[usize]) -> Result<()> {
        self.own(grant)?;
        let descs: Vec<(usize, Option<Sum>)> = descs.iter().map(|&k| (k, None)).collect();
        self.0.landed(grant, &descs)
    }

    /// [`Self::landed`] of descriptors `descs`, each with the sum its bytes are known by now, for
    /// a grant exposed without it. A reader learns the sum as it learns of the arm (over tcp,
    /// from the data server) and checks the descriptor against it where neither it nor the grant
    /// has a sum of its own and the sum is of the memory the bytes land in: a CRC-32C in host
    /// memory, a device checksum in device memory. A read over tcp into device memory, which
    /// moves through a ring of pinned memory, does not check it; a read of copies reports it
    /// ([`CopiesState::armed_sums`]). A sum given for a descriptor whose grant has one, or that
    /// is armed already with one, must be that one, else `Invalid`, and none is armed.
    pub fn landed_summed(&self, grant: &Grant, descs: &[(usize, Sum)]) -> Result<()> {
        self.own(grant)?;
        let descs: Vec<(usize, Option<Sum>)> = descs.iter().map(|&(k, s)| (k, Some(s))).collect();
        self.0.landed(grant, &descs)
    }

    /// Grants a peer reads of descriptors of the lengths and sums of `descs` with no memory
    /// behind them yet: a pending read grant ([`ExposeOpts::pending`]) each of whose descriptors
    /// is bound to memory as [`Self::land`] arms it. At its deadline the grant ends as a revoke
    /// ends it, letting go of the memory its descriptors are bound to. `opts` are of a read.
    pub fn expose_pending(&self, descs: &[(u64, Option<Sum>)], opts: ExposeOpts) -> Result<Grant> {
        if opts.write {
            return Err(Error::Invalid(
                "a pending grant is a read grant of host memory".into(),
            ));
        }
        let via = match &opts.via {
            Some(name) => Some(self.0.lender(name, opts.uses)?),
            None => None,
        };
        let deadline = Instant::now() + opts.timeout;
        self.0.expose_pending(descs, deadline, opts.uses, via)
    }

    /// Binds descriptor `desc` (an index into its descriptor list) of `grant`, one of this
    /// agent's grants of [`Self::expose_pending`], to `at` and arms it, as [`Self::landed`] arms
    /// a descriptor: `at`, host memory (pageable or pinned) of the descriptor's length, holds its
    /// bytes, which the caller writes no more while it is armed. Of a grant lent through a
    /// backend ([`ExposeOpts::via`]), `at` is in a region bound to that backend
    /// ([`Self::register_device_for`]), which lends it. The grant's sum of the
    /// descriptor is its sum; `at`'s is not read. `at`'s region is kept while the descriptor is
    /// armed. `Invalid` for `at` of another length or not of host memory, a descriptor armed
    /// already, an index out of range, or a grant not this agent's or not of `expose_pending`;
    /// `Revoked` once the grant has ended.
    pub fn land(&self, grant: &Grant, desc: usize, at: &Desc) -> Result<()> {
        self.own(grant)?;
        self.0.land(grant, desc, at, None)
    }

    /// [`Self::land`] with `sum`, the sum the descriptor's bytes are known by now, for a grant
    /// exposed without it, as [`Self::landed_summed`] arms one; `Invalid` if the grant's sum of
    /// the descriptor is another.
    pub fn land_summed(&self, grant: &Grant, desc: usize, at: &Desc, sum: Sum) -> Result<()> {
        self.own(grant)?;
        self.0.land(grant, desc, at, Some(sum))
    }

    /// Takes descriptors `descs` of `grant`, one of this agent's pending read grants of either
    /// kind, back: each armed one is unarmed again, for a later [`Self::landed`] or
    /// [`Self::land`] (at the same memory or other) to arm again. Once this resolves, no read of
    /// the grant reads the memory a descriptor was armed with and the agent keeps nothing of it:
    /// the caller may write it again, or land another descriptor there.
    ///
    /// A read sees a withdrawn descriptor as one not armed yet and waits for its next arm. Over
    /// tcp, though, once a read has taken some of a descriptor's bytes since it was armed, reads
    /// of it are refused until it is armed again: a read that has begun it is cut off, each
    /// stripe of it the data server is sending stopping there, its stream closed, so that the
    /// read fails (a read of copies fails that source). A read in this process copies a run of
    /// armed descriptors whole once it has taken them. This resolves once the stripes being sent
    /// have stopped and the copies in this process have ended. A consumed descriptor (every use
    /// of it taken) is withdrawn the same way; indices not armed are left as they are. `Invalid`
    /// and `Revoked` as for [`Self::landed`].
    pub async fn withdraw(&self, grant: &Grant, descs: &[usize]) -> Result<()> {
        self.own(grant)?;
        self.0.withdraw(grant, descs).await
    }

    /// `Invalid` unless `grant` is this agent's.
    fn own(&self, grant: &Grant) -> Result<()> {
        if grant.agent != self.0.name {
            return Err(Error::Invalid(format!(
                "a grant of {}, not of {}",
                grant.agent, self.0.name
            )));
        }
        Ok(())
    }

    /// Ends `grant`, one of this agent's: later reads and writes of it are refused. False if it
    /// had ended: consumed, expired or revoked.
    pub fn revoke(&self, grant: &Grant) -> bool {
        if grant.agent != self.0.name {
            return false;
        }
        let (rec, lending) = {
            let mut grants = self.0.grants.lock().unwrap();
            let rec = grants.remove(&grant.id);
            // Told under the table's lock, which a lending task looks for the grant under before
            // it arms a span: a task that has ended by then has armed each span it lends, and
            // end_grant disarms them. Told after the lock, the task could have found the grant
            // gone, armed nothing and ended, and the live grant would be taken for ended.
            let lending = (rec.as_ref().and_then(|r| r.lending.as_ref()))
                .is_some_and(|l| l.send(true).is_ok());
            (rec, lending)
        };
        let ended = rec.is_some_and(|rec| self.0.end_grant(rec));
        ended || lending
    }

    /// Plans a request from `src` to `dst`, at most one side a peer's: the destination's
    /// descriptors take the source's bytes in order, the two lists of the same bytes in all,
    /// however each is cut. Each sum is checked against the bytes of its own descriptor.
    pub fn request(&self, src: Side, dst: Side, opts: ReqOpts) -> Result<Req> {
        let plan = self.0.plan(src, dst, &opts)?;
        Ok(Req(Arc::new(ReqInner {
            agent: self.0.clone(),
            id: self.0.next_id(),
            plan,
            opts,
            in_flight: AtomicBool::new(false),
        })))
    }

    pub fn notifications(&self) -> Notifications {
        Notifications(self.0.notifs.clone())
    }

    /// Runs `task` on the agent's runtime.
    pub(crate) fn spawn(
        &self,
        task: impl std::future::Future<Output = ()> + Send + 'static,
    ) -> JoinHandle<()> {
        self.0.rt.spawn(task)
    }

    /// The seconds spent taking CRC-32Cs so far, summed over threads ([`Stats::crc_s`]).
    pub(crate) fn crc_seconds(&self) -> f64 {
        self.0.client.crc_seconds() + self.0.crc_time.seconds()
    }

    /// Whether the agent takes the CRC-32C of bytes as they land ([`AgentConfig::chunk_crc`]).
    pub(crate) fn takes_crcs(&self) -> bool {
        self.0.chunk_crc
    }

    pub(crate) fn relay_registry(
        &self,
    ) -> &Mutex<BTreeMap<String, Weak<crate::dist::relay::Shared>>> {
        &self.0.relays
    }

    /// The lengths of `dest`, a list of descriptors of host memory the agent may write.
    pub(crate) fn host_lens(&self, dest: &DescList) -> Result<Vec<u64>> {
        let spans = self.0.resolve_writable(dest)?;
        if !kind_of(&spans).is_host() {
            return Err(Error::Invalid(format!(
                "{} is not host memory",
                kind_of(&spans).name()
            )));
        }
        Ok(lens(&spans))
    }

    /// The CRC-32C of the bytes of `d`, a descriptor of host memory that nothing writes meanwhile.
    pub(crate) fn crc_of(&self, d: &Desc) -> Result<u32> {
        let span = self.0.resolve(&DescList(vec![*d]))?.remove(0);
        Ok(copies::crc_of(&span, &self.0.crc_time))
    }

    /// The CRC-32Cs of `descs`, plain descriptors of host memory that nothing writes meanwhile,
    /// taken by the workers of each one's node, several at once: each is sent as `(index in
    /// descs, crc)` once taken, so in the order the sums end. No sum is taken once the receiver
    /// is dropped.
    pub(crate) fn crcs_of(
        &self,
        descs: &[Desc],
    ) -> Result<tokio::sync::mpsc::UnboundedReceiver<(usize, u32)>> {
        let spans = self.0.resolve(&DescList(descs.to_vec()))?;
        assert_eq!(spans.len(), descs.len(), "plain descriptors");
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        for (k, span) in spans.into_iter().enumerate() {
            let (tx, time) = (tx.clone(), self.0.crc_time.clone());
            let node = span.mem.node();
            let job: Job = Box::new(move || {
                if !tx.is_closed() {
                    // The receiver may be dropped between the check and the send.
                    let _ = tx.send((k, copies::crc_of(&span, &time)));
                }
            });
            self.0.workers.spawn(node, job);
        }
        Ok(rx)
    }
}

impl Inner {
    fn next_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    fn peer(&self) -> Peer {
        Peer {
            name: self.name.clone(),
            data: self.data.as_ref().map(|d| d.addr.to_string()),
            ctl: self.ctl.as_ref().map(|(a, _)| a.to_string()),
            process: process(),
            uid: self.uid,
            addrs: (self.nics.iter())
                .flat_map(|n| {
                    let nic = &n.name;
                    (n.addrs.iter()).map(|&addr| LocalAddr {
                        addr,
                        nic: nic.clone(),
                    })
                })
                .collect(),
            wire: WIRE_VERSION,
            arm_watch: true,
            warm: self.data.as_ref().map(ChunkServer::warm_token),
            backends: (self.backends.lock().unwrap().iter())
                .filter_map(|b| b.address().map(|a| (b.name().to_string(), a)))
                .collect(),
        }
    }

    /// The bytes of each of `by_addr`, by local address, summed by local interface: each data
    /// NIC, in order, with the bytes of its addresses (0 for none), then each address no data
    /// NIC holds, by itself, in order.
    fn by_nic<const N: usize>(
        &self,
        by_addr: [HashMap<IpAddr, u64>; N],
    ) -> Vec<(String, [u64; N])> {
        let mut out: Vec<(String, [u64; N])> = (self.nics.iter())
            .map(|n| (n.name.clone(), [0; N]))
            .collect();
        let held = out.len();
        for (k, map) in by_addr.iter().enumerate() {
            for (ip, &bytes) in map {
                let name = match self.nics.iter().find(|n| n.addrs.contains(ip)) {
                    Some(n) => n.name.clone(),
                    None => ip.to_string(),
                };
                let at = match out.iter().position(|(o, _)| *o == name) {
                    Some(at) => at,
                    None => {
                        out.push((name, [0; N]));
                        out.len() - 1
                    }
                };
                out[at].1[k] += bytes;
            }
        }
        out[held..].sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// The spans of the blocks of `descs`, each inside a live region, all of one kind.
    fn resolve(&self, descs: &DescList) -> Result<Vec<Span>> {
        let regions = self.regions.lock().unwrap();
        let mut spans = Vec::new();
        for d in &descs.0 {
            let mem = regions
                .get(&d.region.0)
                .and_then(Weak::upgrade)
                .ok_or_else(|| Error::Invalid(format!("unknown region {}", d.region.0)))?;
            // Before any block is made: the entry's blocks are bounded by its region.
            d.check_shape(mem.len)?;
            spans.reserve(d.count as usize);
            for block in d.blocks() {
                if let Some(p) = mem.piece.filter(|_| block.len > 0) {
                    if block.offset / p != (block.offset + block.len - 1) / p {
                        return Err(Error::Invalid(format!(
                            "{}+{} crosses a {p}-byte piece of region {}",
                            block.offset, block.len, d.region.0
                        )));
                    }
                }
                let span = Span {
                    mem: mem.clone(),
                    offset: block.offset,
                    len: block.len,
                };
                direct_aligned(&span)?;
                spans.push(span);
            }
        }
        if spans.windows(2).any(|w| w[0].kind() != w[1].kind()) {
            return Err(Error::Invalid(
                "a descriptor list of two kinds of memory".into(),
            ));
        }
        Ok(spans)
    }

    /// The spans of `descs`, as [`Self::resolve`] gives them, each of a region requests may write.
    fn resolve_writable(&self, descs: &DescList) -> Result<Vec<Span>> {
        let spans = self.resolve(descs)?;
        if let Some(s) = spans.iter().find(|s| !s.mem.writable()) {
            return Err(Error::Invalid(format!(
                "region {} is read-only, not a destination",
                s.mem.id
            )));
        }
        Ok(spans)
    }

    #[allow(clippy::too_many_arguments)]
    fn grant(
        self: &Arc<Self>,
        descs: &[Desc],
        spans: Vec<Span>,
        sums: Vec<Option<Sum>>,
        deadline: Instant,
        uses: u32,
        write: bool,
        pending: bool,
    ) -> Result<Grant> {
        if uses == 0 {
            return Err(Error::Invalid("a grant of no uses".into()));
        }
        if (spans.iter()).any(|s| matches!(s.kind(), MemKind::File | MemKind::Object)) {
            return Err(Error::Invalid(
                "a grant of a file or an object, not of memory".into(),
            ));
        }
        if pending && (write || kind_of(&spans) == MemKind::Device) {
            return Err(Error::Invalid(
                "a pending grant is a read grant of host memory".into(),
            ));
        }
        let id = self.next_id();
        let token: Token = random();
        let regions = descs.iter().map(|d| d.region.0).collect();
        if kind_of(&spans) == MemKind::Device {
            return self.lend_device(id, token, regions, spans, sums, deadline, uses, write);
        }
        let mut gd = Vec::with_capacity(spans.len());
        let mut uuids = Vec::new();
        let mut read_spans = Vec::new();
        let mut unarmed = None;
        let write_rec = if write {
            if self.ctl.is_none() {
                return Err(Error::Invalid(
                    "an agent that listens on nothing takes no writes".into(),
                ));
            }
            gd.extend(spans.iter().zip(&sums).map(|(s, &sum)| GrantDesc {
                uuid: 0,
                len: s.len(),
                sum,
            }));
            Some(WriteRec {
                spans,
                sums,
                uses,
                deadline,
            })
        } else {
            read_spans.clone_from(&spans);
            for (span, sum) in spans.into_iter().zip(sums) {
                let uuid = u64::from_le_bytes(random());
                gd.push(GrantDesc {
                    uuid,
                    len: span.len(),
                    sum,
                });
                match &self.data {
                    Some(data) => {
                        if !pending {
                            let lent: Lent = Arc::new(SpanLent(span));
                            data.arm_uses(uuid, token, lent, deadline, uses);
                        }
                        uuids.push(uuid);
                    }
                    None => unarmed = Some((uses, deadline)),
                }
            }
            None
        };
        let pending = pending.then(|| Pending::new(&gd, false, deadline, uses));
        let rec = GrantRec {
            token,
            regions,
            uuids,
            spans: read_spans,
            unarmed,
            write: write_rec,
            lending: None,
            pending,
            via: None,
        };
        self.grants.lock().unwrap().insert(id, rec);
        Ok(Grant {
            agent: self.name.clone(),
            id,
            token,
            write,
            descs: gd,
            wire: WIRE_VERSION,
            via: None,
        })
    }

    /// A grant of one read of device memory `spans` over tcp: a task lands each span in a slot
    /// of a ring of the agent's own for the span's device, on its node, the spans taking the
    /// slots in order, as many at once as are free, and lends each slot to the data server under
    /// its span's uuid once the span has landed; the slot goes back once its arm is consumed. A
    /// peer's read of an arm waits for its lending. The task ends with the grant's deadline or
    /// revoke, or a move's failure, which leaves the peer's read of the arms not lent to end at
    /// its own deadline.
    #[allow(clippy::too_many_arguments)]
    fn lend_device(
        self: &Arc<Self>,
        id: u64,
        token: Token,
        regions: Vec<u64>,
        spans: Vec<Span>,
        sums: Vec<Option<Sum>>,
        deadline: Instant,
        uses: u32,
        write: bool,
    ) -> Result<Grant> {
        if write || uses != 1 || self.data.is_none() {
            return Err(Error::Invalid(
                "device memory is granted for one read over tcp, by an agent that listens".into(),
            ));
        }
        let slot = ring_slot(spans.iter().map(Span::len).max().unwrap_or(0));
        let backend = self.backend(Pair::Local(MemKind::Device, MemKind::Pinned))?;
        // Each span through the ring for its device, on its node.
        let mut rings: Vec<(NodeDevice, Arc<Ring>)> = Vec::new();
        let mut parts: Vec<(Span, u64, Arc<Ring>)> = Vec::with_capacity(spans.len());
        for s in spans {
            let at = (s.mem.node(), s.mem.device);
            let ring = match rings.iter().find(|(k, _)| *k == at) {
                Some((_, r)) => r.clone(),
                None => {
                    let r = self.ring(None, slot, at.0, at.1)?;
                    rings.push((at, r.clone()));
                    r
                }
            };
            parts.push((s, u64::from_le_bytes(random()), ring));
        }
        let descs = (parts.iter().zip(sums))
            .map(|((s, uuid, _), sum)| GrantDesc {
                uuid: *uuid,
                len: s.len(),
                sum,
            })
            .collect();
        let (lending, mut revoked) = watch::channel(false);
        let rec = GrantRec {
            token,
            regions,
            uuids: parts.iter().map(|(_, u, _)| *u).collect(),
            spans: Vec::new(),
            unarmed: None,
            write: None,
            lending: Some(lending),
            pending: None,
            via: None,
        };
        self.grants.lock().unwrap().insert(id, rec);
        let agent = self.clone();
        self.rt.spawn(async move {
            // Set once the grant is revoked or a span's move fails: the spans not lent stay so.
            let (stop, stopped) = watch::channel(false);
            let lends = parts.into_iter().map(|(span, uuid, ring)| {
                let (agent, backend, stop) = (&agent, &backend, &stop);
                let mut stopped = stopped.clone();
                async move {
                    let slot = tokio::select! {
                        s = ring.take() => s,
                        () = tokio::time::sleep_until(deadline) => return,
                        () = cancelled(&mut stopped) => return,
                    };
                    let mid = slot.span(span.len());
                    let down = Moves {
                        backend: backend.clone(),
                        moves: vec![Move {
                            src: Source::Local(span),
                            dst: mid.clone(),
                        }],
                        checks: Vec::new(),
                        verify: Verify::None,
                        arm_checks: Vec::new(),
                    };
                    let moved = agent.run_batch(&down, deadline, Arc::default(), &mut stopped);
                    if moved.await.is_err() {
                        stop.send_replace(true);
                        return;
                    }
                    // Lent only while the grant is live, under the table's lock, which a revoke
                    // takes the grant out under before it disarms the grant's arms.
                    let grants = agent.grants.lock().unwrap();
                    if !grants.contains_key(&id) {
                        return;
                    }
                    let lent: Lent = Arc::new(SlotLent {
                        span: mid,
                        _slot: slot,
                    });
                    let data = agent.data.as_ref().expect("checked when granted");
                    data.arm_uses(uuid, token, lent, deadline, 1);
                }
            });
            // The spans take their slots in order, as many moving at once as the rings have.
            let all = futures::future::join_all(lends);
            tokio::pin!(all);
            tokio::select! {
                _ = &mut all => {}
                () = cancelled(&mut revoked) => {
                    stop.send_replace(true);
                    (&mut all).await;
                }
            }
        });
        Ok(Grant {
            agent: self.name.clone(),
            id,
            token,
            write: false,
            descs,
            wire: WIRE_VERSION,
            via: None,
        })
    }

    /// Ends a grant taken out of the table: whether it was live.
    fn end_grant(&self, rec: GrantRec) -> bool {
        if let Some(via) = &rec.via {
            let p = rec
                .pending
                .as_ref()
                .expect("a grant lent through a backend is pending");
            for (k, a) in p.armed.iter().enumerate() {
                if let Some(a) = a {
                    a.stop.send_replace(true);
                    via.unlend(rec.uuids[k]);
                }
            }
            return p.deadline > Instant::now();
        }
        let data = self.data.as_ref();
        let mut live = false;
        for uuid in rec.uuids {
            live |= data.is_some_and(|d| d.disarm(uuid));
        }
        if let Some(w) = rec.write {
            live |= w.uses > 0 && w.deadline > Instant::now();
        }
        if let Some((uses, deadline)) = rec.unarmed {
            live |= uses > 0 && deadline > Instant::now();
        }
        if let Some(lending) = rec.lending {
            // Refused once the task has ended: then every arm it lent is counted above.
            live |= lending.send(true).is_ok();
        }
        if let Some(p) = rec.pending {
            // A descriptor not armed holds no arm counted above. Readers in this process waiting
            // for one are refused as `p` goes; the data server's stripes of an armed one stop.
            for a in p.armed.iter().flatten() {
                a.stop.send_replace(true);
            }
            live |= p.deadline > Instant::now() && p.armed.iter().any(Option::is_none);
        }
        live
    }

    /// A pending read grant of descriptors of the lengths and sums of `descs`, whose memory is
    /// bound as each is landed ([`Agent::expose_pending`]), ended at `deadline`.
    fn expose_pending(
        self: &Arc<Self>,
        descs: &[(u64, Option<Sum>)],
        deadline: Instant,
        uses: u32,
        via: Option<Arc<dyn Backend>>,
    ) -> Result<Grant> {
        if uses == 0 {
            return Err(Error::Invalid("a grant of no uses".into()));
        }
        let (id, token): (u64, Token) = (self.next_id(), random());
        let gd: Vec<GrantDesc> = (descs.iter())
            .map(|&(len, sum)| GrantDesc {
                uuid: u64::from_le_bytes(random()),
                len,
                sum,
            })
            .collect();
        let (uuids, unarmed) = match &self.data {
            _ if via.is_some() => (gd.iter().map(|d| d.uuid).collect(), None),
            Some(_) => (gd.iter().map(|d| d.uuid).collect(), None),
            None => (Vec::new(), Some((uses, deadline))),
        };
        let lent_by = via.as_ref().map(|b| b.name().to_string());
        let rec = GrantRec {
            token,
            regions: Vec::new(),
            uuids,
            spans: Vec::new(),
            unarmed,
            write: None,
            lending: None,
            pending: Some(Pending::new(&gd, true, deadline, uses)),
            via,
        };
        self.grants.lock().unwrap().insert(id, rec);
        let agent = Arc::downgrade(self);
        self.rt.spawn(async move {
            tokio::time::sleep_until(deadline).await;
            if let Some(agent) = agent.upgrade() {
                let rec = agent.grants.lock().unwrap().remove(&id);
                if let Some(rec) = rec {
                    agent.end_grant(rec);
                }
            }
        });
        Ok(Grant {
            agent: self.name.clone(),
            id,
            token,
            write: false,
            descs: gd,
            wire: WIRE_VERSION,
            via: lent_by,
        })
    }

    /// This agent's backend named `name` that lends ([`Backend::address`]), for a grant of `uses`
    /// reads lent through it.
    fn lender(&self, name: &str, uses: u32) -> Result<Arc<dyn Backend>> {
        let backends = self.backends.lock().unwrap();
        let b = backends.iter().rev().find(|b| b.name() == name);
        let b = b.filter(|b| b.address().is_some()).ok_or_else(|| {
            Error::Invalid(format!("no backend {name} of this agent lends memory"))
        })?;
        if uses != 1 {
            return Err(Error::Invalid(format!(
                "a grant lent through {name} is of one read, not {uses}"
            )));
        }
        Ok(b.clone())
    }

    /// Marks descriptors `descs` of `grant`, a pending read grant of this agent's, landed, each
    /// with the sum it is armed with if given: arms each one not armed, at the data server if the
    /// agent has one, and wakes the readers in this process waiting for it. Arms none unless each
    /// sum given agrees with the descriptor's ([`armed_sum`]).
    fn landed(&self, grant: &Grant, descs: &[(usize, Option<Sum>)]) -> Result<()> {
        let mut grants = self.grants.lock().unwrap();
        let ks: Vec<usize> = descs.iter().map(|&(k, _)| k).collect();
        let rec = pending_rec(&mut grants, grant, &ks)?;
        let p = rec.pending.as_mut().expect("a pending grant");
        if p.unbound {
            return Err(Error::Invalid(
                "a grant whose memory each land binds has none to mark landed".into(),
            ));
        }
        let held: &Pending = p;
        let sums = (descs.iter())
            .map(|&(k, sum)| armed_sum(held, k, sum))
            .collect::<Result<Vec<_>>>()?;
        for (&(k, _), sum) in descs.iter().zip(sums) {
            if p.armed[k].is_none() {
                let span = rec.spans[k].clone();
                self.arm_pending(p, k, &rec.uuids, rec.token, span, sum, false);
            }
        }
        p.publish();
        Ok(())
    }

    /// Binds descriptor `desc` of `grant`, a grant of this agent's [`Self::expose_pending`], to
    /// `at` and arms it with `sum`, if given, as [`Self::landed`] arms one.
    fn land(&self, grant: &Grant, desc: usize, at: &Desc, sum: Option<Sum>) -> Result<()> {
        if at.count != 1 {
            return Err(Error::Invalid(
                "a strided descriptor binds no one descriptor".into(),
            ));
        }
        let span = self.resolve(&DescList(vec![*at]))?.remove(0);
        let mut grants = self.grants.lock().unwrap();
        let rec = pending_rec(&mut grants, grant, &[desc])?;
        let p = rec.pending.as_mut().expect("a pending grant");
        if !p.unbound {
            return Err(Error::Invalid(
                "not a grant whose memory each land binds".into(),
            ));
        }
        let lender = rec.via.as_ref().map(|b| b.name().to_string());
        match (&lender, span.mem.bound.as_deref()) {
            (Some(via), bound) if bound != Some(via.as_str()) => {
                return Err(Error::Invalid(format!(
                    "a descriptor lent through {via} lands in a region bound to it"
                )));
            }
            (None, _) if !span.kind().is_host() => {
                return Err(Error::Invalid(format!(
                    "a descriptor lands in host memory, not {}",
                    span.kind().name()
                )));
            }
            _ => {}
        }
        if span.len() != p.lens[desc] {
            return Err(Error::Invalid(format!(
                "{} bytes landed for descriptor {desc} of {}",
                span.len(),
                p.lens[desc]
            )));
        }
        if p.armed[desc].is_some() {
            return Err(Error::Invalid(format!("descriptor {desc} is armed")));
        }
        let sum = armed_sum(p, desc, sum)?;
        let Some(via) = rec.via.clone() else {
            self.arm_pending(p, desc, &rec.uuids, rec.token, span, sum, false);
            p.publish();
            return Ok(());
        };
        // Lent outside the grants' lock: a backend in Python takes the interpreter's lock to
        // lend, which a caller holding it may hold while it waits for the grants' lock.
        let (uuid, deadline) = (rec.uuids[desc], p.deadline);
        drop(grants);
        via.lend(uuid, &span, deadline)?;
        let mut grants = self.grants.lock().unwrap();
        let Ok(rec) = pending_rec(&mut grants, grant, &[desc]) else {
            // Ended meanwhile: its lends are taken back as it ends, this one here.
            via.unlend(uuid);
            return Err(Error::Revoked);
        };
        let p = rec.pending.as_mut().expect("a pending grant");
        if p.armed[desc].is_some() {
            via.unlend(uuid);
            return Err(Error::Invalid(format!("descriptor {desc} is armed")));
        }
        self.arm_pending(p, desc, &rec.uuids, rec.token, span, sum, true);
        p.publish();
        Ok(())
    }

    /// Arms descriptor `k` of `p`, a pending read grant whose arms are `uuids` under `token`,
    /// lending `span` with `sum`; under the grants table's lock, which a revoke takes the grant
    /// out under before it disarms the grant's arms.
    #[allow(clippy::too_many_arguments)]
    fn arm_pending(
        &self,
        p: &mut Pending,
        k: usize,
        uuids: &[u64],
        token: Token,
        span: Span,
        sum: Option<Sum>,
        lent_by_backend: bool,
    ) {
        let (dropped, gone) = oneshot::channel();
        let lending = Arc::new(Lending {
            span,
            sum,
            _dropped: dropped,
        });
        let stop = watch::Sender::new(false);
        if let Some(data) = self.data.as_ref().filter(|_| !lent_by_backend) {
            let lent: Lent = lending.clone();
            let (deadline, uses) = (p.deadline, p.uses);
            data.arm_stoppable(uuids[k], token, lent, deadline, uses, stop.subscribe(), sum);
        }
        p.armed[k] = Some(Armed {
            lending,
            gone,
            stop,
        });
    }

    /// Unarms descriptors `descs` of `grant`, a pending read grant of this agent's
    /// ([`Agent::withdraw`]), and resolves once nothing lends or reads what they were armed with.
    async fn withdraw(&self, grant: &Grant, descs: &[usize]) -> Result<()> {
        let (taken, unlent) = {
            let mut grants = self.grants.lock().unwrap();
            let rec = pending_rec(&mut grants, grant, descs)?;
            let p = rec.pending.as_mut().expect("a pending grant");
            let (mut taken, mut unlent) = (Vec::new(), Vec::new());
            for &k in descs {
                let Some(a) = p.armed[k].take() else {
                    continue;
                };
                match (&rec.via, &self.data) {
                    (Some(via), _) => unlent.push((via.clone(), rec.uuids[k])),
                    (None, Some(data)) => data.withdraw(rec.uuids[k]),
                    (None, None) => {}
                }
                a.stop.send_replace(true);
                taken.push(a);
            }
            p.publish();
            (taken, unlent)
        };
        // Taken back outside the grants' lock, as a lend is made.
        for (via, uuid) in unlent {
            via.unlend(uuid);
        }
        for Armed {
            lending,
            gone,
            stop,
        } in taken
        {
            drop(lending);
            // Resolves once the stripes being sent have stopped and the reads in this process
            // that took the descriptor have ended.
            let _ = gone.await;
            drop(stop);
        }
        Ok(())
    }

    /// Forgets region `id`, whose handles are gone, and revokes its grants.
    fn forget_region(&self, id: u64) {
        self.regions.lock().unwrap().remove(&id);
        let ended: Vec<GrantRec> = {
            let mut grants = self.grants.lock().unwrap();
            let gone: Vec<u64> = grants
                .iter()
                .filter(|(_, g)| g.regions.contains(&id))
                .map(|(&k, _)| k)
                .collect();
            gone.iter().filter_map(|k| grants.remove(k)).collect()
        };
        for rec in ended {
            self.end_grant(rec);
        }
    }

    /// The backend that moves `pair`.
    fn backend(&self, pair: Pair) -> Result<Arc<dyn Backend>> {
        let backends = self.backends.lock().unwrap();
        let b = backends.iter().rev().find(|b| b.pairs().contains(&pair));
        b.cloned()
            .ok_or_else(|| Error::Invalid(format!("no backend moves {pair:?}")))
    }

    /// The backend that allocates the agent's pinned memory: the one that moves pinned memory
    /// into device memory, if it allocates pinned memory ([`Backend::allocates`]).
    fn allocator(&self) -> Option<Arc<dyn Backend>> {
        let b = self.backend(Pair::Local(MemKind::Pinned, MemKind::Device));
        b.ok().filter(|b| b.allocates())
    }

    fn plan(self: &Arc<Self>, src: Side, dst: Side, opts: &ReqOpts) -> Result<Plan> {
        let verify = opts.verify;
        if !matches!(src, Side::Copies(_)) && (!opts.have.is_empty() || opts.source_stall.is_some())
        {
            return Err(Error::Invalid(
                "only a read of copies has descriptors held or a source stall".into(),
            ));
        }
        if let Some(transform) = &opts.transform {
            return self.plan_transform(src, dst, opts, transform.clone());
        }
        match (src, dst) {
            (Side::Local(s), Side::Local(d)) => {
                let (from, to) = (self.resolve(&s)?, self.resolve_writable(&d)?);
                let src_sums: Vec<Option<Sum>> = (sums_of(&s.0).into_iter().zip(&from))
                    .map(|(s, f)| s.or(f.known_crc32c().map(Sum::Crc32c)))
                    .collect();
                let (src_lens, dst_lens, kind) = (lens(&from), lens(&to), kind_of(&to));
                let from = from.into_iter().map(Source::Local).collect();
                let (moves, checks) = pair(from, &src_sums, to, &sums_of(&d.0))?;
                let checks = marked(verify, &src_lens, &dst_lens, kind, checks)?;
                let route = self.route(moves, checks, opts)?;
                Ok(Plan::Batch {
                    route,
                    notify_to: Vec::new(),
                    armed: 0,
                })
            }
            (Side::Remote(peer, g), Side::Local(d)) if g.via.is_some() => {
                self.lent_read(vec![(peer, g)], d, opts)
            }
            (Side::Remotes(parts), Side::Local(d))
                if parts.iter().any(|(_, g)| g.via.is_some()) =>
            {
                self.lent_read(parts, d, opts)
            }
            (Side::Remote(peer, g), Side::Local(d)) => {
                check_grant(&peer, &g, false)?;
                let to = self.resolve_writable(&d)?;
                let glens: Vec<u64> = g.descs.iter().map(|x| x.len).collect();
                pieces(&glens, &lens(&to))?;
                if peer.process == process() {
                    let dst_sums = sums_of(&d.0);
                    let sums = dst_sums.iter().chain(g.descs.iter().map(|x| &x.sum));
                    check_device_sums(kind_of(&to), sums.flatten(), verify)?;
                    return Ok(Plan::LocalRead {
                        peer,
                        grant: g,
                        to,
                        dst_sums,
                        verify,
                    });
                }
                self.tcp_read(vec![(peer, g)], d, opts)
            }
            (Side::Remotes(parts), Side::Local(d)) => {
                if let Some((p, _)) = parts.iter().find(|(p, _)| p.process == process()) {
                    return Err(Error::Invalid(format!(
                        "a striped read of {}, of this process",
                        p.name
                    )));
                }
                self.tcp_read(parts, d, opts)
            }
            (Side::Copies(sources), Side::Local(d)) => {
                if verify == Verify::Deferred {
                    return Err(Error::Invalid("a read of copies is not deferred".into()));
                }
                self.copies(sources, d, opts).map(Plan::Copies)
            }
            (Side::Local(s), Side::Remote(peer, g)) => {
                if verify == Verify::Deferred {
                    return Err(Error::Invalid(
                        "a write into a peer's grant is checked by the peer, not deferred".into(),
                    ));
                }
                check_grant(&peer, &g, true)?;
                let from = self.resolve(&s)?;
                let glens: Vec<u64> = g.descs.iter().map(|x| x.len).collect();
                // The receiver cuts the two lists where either one is cut.
                pieces(&lens(&from), &glens)?;
                if peer.process == process() {
                    return Ok(Plan::LocalWrite {
                        peer,
                        target: g,
                        descs: s.0,
                        srcs: from,
                    });
                }
                if peer.ctl.is_none() {
                    return Err(Error::Invalid(format!("{} takes no writes", peer.name)));
                }
                if self.data.is_none() {
                    return Err(Error::Invalid(
                        "an agent that listens on nothing writes nothing".into(),
                    ));
                }
                Ok(Plan::Write {
                    peer,
                    target: g,
                    descs: s.0,
                    srcs: from,
                })
            }
            (
                Side::Remote(..) | Side::Remotes(_) | Side::Copies(_),
                Side::Remote(..) | Side::Remotes(_) | Side::Copies(_),
            ) => Err(Error::Invalid("a request with both sides a peer's".into())),
            (Side::Local(_), Side::Remotes(_)) => {
                Err(Error::Invalid("a write striped across peers".into()))
            }
            (Side::Local(_), Side::Copies(_)) => Err(Error::Invalid("a write into copies".into())),
        }
    }

    /// A read over tcp of the grants of `parts`, peers of other processes, their descriptors in
    /// order, into `d`.
    fn tcp_read(
        self: &Arc<Self>,
        parts: Vec<(Peer, Grant)>,
        d: DescList,
        opts: &ReqOpts,
    ) -> Result<Plan> {
        let to = self.resolve_writable(&d)?;
        let (mut srcs, mut src_sums) = (Vec::new(), Vec::new());
        for (peer, g) in &parts {
            check_grant(peer, g, false)?;
            let addr = peer
                .data
                .clone()
                .ok_or_else(|| Error::Invalid(format!("{} serves no reads", peer.name)))?;
            for s in &g.descs {
                srcs.push(Source::Remote {
                    addr: addr.clone(),
                    uuid: s.uuid,
                    token: g.token,
                    at: 0,
                    len: s.len,
                });
                src_sums.push(s.sum);
            }
        }
        let src_lens: Vec<u64> = srcs.iter().map(Source::len).collect();
        let dst_lens = lens(&to);
        let kind = kind_of(&to);
        let (moves, checks) = pair(srcs, &src_sums, to, &sums_of(&d.0))?;
        let checks = marked(opts.verify, &src_lens, &dst_lens, kind, checks)?;
        // A source descriptor its grant has no sum of has the sum its arm was made with
        // reported, a pending grant's arm-time sum, and is checked against it where neither list
        // has a sum of it: a CRC-32C where its bytes are in host memory, which an agent that takes
        // no CRC at land does not check.
        let pieces = pieces(&src_lens, &dst_lens)?;
        let at = |i: usize| pieces.partition_point(|p| p.src < i);
        let arm_checks: Vec<ArmCheck> = (0..src_lens.len())
            .filter(|&i| src_sums[i].is_none())
            .map(|i| {
                let moves = at(i)..at(i + 1);
                let covered = checks.iter().any(|c| c.moves == moves);
                let checked = self.chunk_crc && !covered && opts.verify == Verify::Sums;
                ArmCheck {
                    desc: i,
                    moves,
                    checked,
                }
            })
            .collect();
        let route = self.route_arms(moves, self.land_checks(checks), arm_checks, opts)?;
        let notify_to = parts.into_iter().map(|(p, _)| p).collect();
        Ok(Plan::Batch {
            route,
            notify_to,
            armed: src_lens.len(),
        })
    }

    /// A read of the grants of `parts`, each lent through one backend ([`ExposeOpts::via`]), their
    /// descriptors in order, into `d`: in one batch of this agent's backend of the same name,
    /// which reads each peer's lends at the address its metadata gives for it, in this process
    /// or another.
    fn lent_read(
        self: &Arc<Self>,
        parts: Vec<(Peer, Grant)>,
        d: DescList,
        opts: &ReqOpts,
    ) -> Result<Plan> {
        let via = parts[0].1.via.clone().unwrap_or_default();
        if parts
            .iter()
            .any(|(_, g)| g.via.as_deref() != Some(via.as_str()))
        {
            return Err(Error::Invalid(
                "a striped read of grants not all lent through one backend".into(),
            ));
        }
        let to = self.resolve_writable(&d)?;
        let kind = kind_of(&to);
        let reads_into = |p: &Pair| matches!(p, Pair::Read(_, k) if *k == kind);
        let reads = |b: &&Arc<dyn Backend>| b.name() == via && b.pairs().iter().any(reads_into);
        let backend = {
            let backends = self.backends.lock().unwrap();
            backends.iter().rev().find(reads).cloned()
        };
        let backend = backend.ok_or_else(|| {
            Error::Invalid(format!(
                "no backend {via} reads a lend into {}",
                kind.name()
            ))
        })?;
        let (mut srcs, mut src_sums) = (Vec::new(), Vec::new());
        for (peer, g) in &parts {
            check_grant(peer, g, false)?;
            let addr = peer.backends.get(&via).ok_or_else(|| {
                Error::Invalid(format!("{} lends nothing through {via}", peer.name))
            })?;
            for s in &g.descs {
                srcs.push(Source::Remote {
                    addr: addr.clone(),
                    uuid: s.uuid,
                    token: g.token,
                    at: 0,
                    len: s.len,
                });
                src_sums.push(s.sum);
            }
        }
        let src_lens: Vec<u64> = srcs.iter().map(Source::len).collect();
        let dst_lens = lens(&to);
        let (moves, checks) = pair(srcs, &src_sums, to, &sums_of(&d.0))?;
        let checks = marked(opts.verify, &src_lens, &dst_lens, kind, checks)?;
        let mut moves = self.moves_by(backend, moves, checks, opts.verify)?;
        // A deferred read has the sums the lends were armed with reported, which a backend that
        // takes them as it pulls tells ([`Completion::armed_sum`]), as the expected sums of the
        // descriptors that have none.
        let mut armed = 0;
        if opts.verify == Verify::Deferred {
            let pieces = pieces(&src_lens, &dst_lens)?;
            let at = |i: usize| pieces.partition_point(|p| p.src < i);
            moves.arm_checks = (0..src_lens.len())
                .map(|i| ArmCheck {
                    desc: i,
                    moves: at(i)..at(i + 1),
                    checked: false,
                })
                .collect();
            armed = src_lens.len();
        }
        let notify_to = parts.into_iter().map(|(p, _)| p).collect();
        Ok(Plan::Batch {
            route: Route::Direct(moves),
            notify_to,
            armed,
        })
    }

    /// `checks` of bytes landed over tcp, less those of a CRC-32C if the agent takes no CRC at
    /// land ([`AgentConfig::chunk_crc`]).
    fn land_checks(&self, mut checks: Vec<SumCheck>) -> Vec<SumCheck> {
        checks.retain(|c| self.lands_checked(&c.sum));
        checks
    }

    /// Whether a sum is checked as bytes land over tcp.
    fn lands_checked(&self, sum: &Sum) -> bool {
        self.chunk_crc || !matches!(sum, Sum::Crc32c(_))
    }

    /// How `moves` run: in one batch of the backend of their pair if one moves it and reaches
    /// their memory ([`reaches`]), else through a ring of pinned memory in two hops
    /// ([`Self::hops`]).
    fn route(
        self: &Arc<Self>,
        moves: Vec<Move>,
        checks: Vec<SumCheck>,
        opts: &ReqOpts,
    ) -> Result<Route> {
        self.route_arms(moves, checks, Vec::new(), opts)
    }

    /// [`Self::route`] of `moves` from peers' arms, the sums of `arms` reported and checked
    /// ([`ArmCheck`]) where they land in one batch or pass through a ring's slots.
    fn route_arms(
        self: &Arc<Self>,
        moves: Vec<Move>,
        checks: Vec<SumCheck>,
        arms: Vec<ArmCheck>,
        opts: &ReqOpts,
    ) -> Result<Route> {
        let pair = match moves.first() {
            Some(Move {
                src: Source::Local(s),
                dst,
            }) => Pair::Local(s.kind(), dst.kind()),
            Some(Move { dst, .. }) => Pair::Read(MemKind::Host, dst.kind()),
            None => Pair::Local(MemKind::Host, MemKind::Host),
        };
        let pair = match self.backend(pair) {
            Ok(b) => {
                let src_reached = moves.iter().all(|m| match &m.src {
                    Source::Local(s) => reaches(&*b, &s.mem, m.dst.mem.device),
                    Source::Remote { .. } => true,
                });
                let dst_reached = moves.iter().all(|m| {
                    let device = match &m.src {
                        Source::Local(s) => s.mem.device,
                        Source::Remote { .. } => None,
                    };
                    reaches(&*b, &m.dst.mem, device)
                });
                if src_reached && dst_reached {
                    let mut m = self.moves(pair, moves, checks, opts.verify)?;
                    m.arm_checks = arms;
                    return Ok(Route::Direct(m));
                }
                // Pinned memory that the backend does not reach for the move's device moves
                // through a ring that it does, as host memory moves.
                let host = |reached: bool, k: MemKind| if reached { k } else { MemKind::Host };
                match pair {
                    Pair::Local(s, d) => Pair::Local(host(src_reached, s), host(dst_reached, d)),
                    Pair::Read(s, d) => Pair::Read(s, host(dst_reached, d)),
                }
            }
            Err(_) => pair,
        };
        self.hops(pair, moves, checks, arms, opts).map(Route::Hops)
    }

    /// `moves` of `pair`, which no backend moves at once, planned through a ring of pinned
    /// memory: hop 1 moves each chunk into a slot of the ring, hop 2 on from the slot into its
    /// destination, each hop one move. The moves are coalesced into runs ([`coalesced`]), and each
    /// run is cut into chunks of `opts.chunk_bytes`, the last shorter: a chunk is one range of each
    /// side, and holds the bytes of no more than one descriptor with a sum. A device checksum is
    /// checked once its runs' chunks have all landed in device memory, as the sum of theirs; a
    /// CRC-32C once its runs have landed in host memory, or as the CRC of their chunks where
    /// they landed in their slots, in order. Into device memory, consecutive chunks that are whole
    /// moves shorter than [`GATHER_BYTES`] share a slot, a group, whose hops are one batch each, a
    /// move for each chunk.
    fn hops(
        self: &Arc<Self>,
        pair: Pair,
        moves: Vec<Move>,
        checks: Vec<SumCheck>,
        mut arms: Vec<ArmCheck>,
        opts: &ReqOpts,
    ) -> Result<Hops> {
        let no_route = || {
            Error::Invalid(format!(
                "no backend moves {pair:?}, at once or through pinned memory"
            ))
        };
        // A region bound to a backend is moved by it alone, never through a ring.
        check_bound(None, &moves)?;
        let (first, to) = match pair {
            Pair::Local(a, b) => (Pair::Local(a, MemKind::Pinned), b),
            Pair::Read(a, b) => (Pair::Read(a, MemKind::Pinned), b),
        };
        // An object is written in one upload, not chunk by chunk.
        if to == MemKind::Object
            || to == MemKind::Pinned
            || first == Pair::Local(MemKind::Pinned, MemKind::Pinned)
        {
            return Err(no_route());
        }
        let first = self.backend(first).map_err(|_| no_route())?;
        let second = (self.backend(Pair::Local(MemKind::Pinned, to))).map_err(|_| no_route())?;
        let chunk = opts.chunk_bytes.unwrap_or(CHUNK_BYTES);
        if chunk == 0 || !chunk.is_multiple_of(pool::PAGE as u64) {
            return Err(Error::Invalid(format!(
                "chunks of {chunk} bytes, not a positive multiple of 4 KiB"
            )));
        }
        let verify = opts.verify;
        // Under Deferred, a descriptor's landed sum is taken of its own moves, which the runs
        // below hold several of: the runs span descriptors, and the second hop of a chunk moves
        // each descriptor's bytes as a move of its own.
        let deferred = verify == Verify::Deferred;
        let landed = deferred.then(|| {
            let dsts: Vec<Span> = moves.iter().map(|m| m.dst.clone()).collect();
            (dsts, checks.clone())
        });
        // From here on, each move is a run of the request's moves.
        let (moves, checks, held) =
            coalesced(moves, if deferred { Vec::new() } else { checks }, &mut arms);
        let pieces = landed.map(|(dsts, checks)| {
            let first = held
                .iter()
                .scan(0, |at, &n| {
                    *at += n;
                    Some(*at - n)
                })
                .collect();
            Box::new(Pieces {
                first,
                dsts,
                checks,
            })
        });
        // A CRC-32C is checked where its bytes land in host memory: in their destination if that
        // is host memory, else in the slots their chunks pass through.
        let mut slot_crc = vec![false; moves.len()];
        // An arm's CRC-32C, of a descriptor checked by it, is checked in the slots too.
        let mut arm_of = vec![None; moves.len()];
        for (i, a) in arms.iter().enumerate() {
            a.moves.clone().for_each(|k| arm_of[k] = Some(i));
            if a.checked && verify == Verify::Sums && !to.is_host() {
                a.moves.clone().for_each(|k| slot_crc[k] = true);
            }
        }
        for c in checks.iter().filter(|_| verify == Verify::Sums) {
            match c.sum {
                Sum::Crc32c(_) if to.is_host() => {}
                Sum::Crc32c(_) => c.moves.clone().for_each(|k| slot_crc[k] = true),
                Sum::Device(_) if to == MemKind::Device => {}
                Sum::Device(_) => {
                    return Err(Error::Invalid(
                        "a device checksum is checked where bytes land in device memory".into(),
                    ))
                }
            }
        }
        // A chunk's slot is for its device, on the device's node: the destination's, or the
        // source's out of device memory; else, as a pool of the agent's own is.
        let device_at = |m: &Move| match &m.src {
            _ if to == MemKind::Device => (m.dst.mem.node(), m.dst.mem.device),
            Source::Local(s) if s.kind() == MemKind::Device => (s.mem.node(), s.mem.device),
            _ => (None, None),
        };
        // Moves into device memory that are shorter than `gather` bytes share slots, in groups of
        // consecutive moves up to that many bytes, not one slot and one program a move. Moves
        // out of device memory are programs of their own, and are not grouped.
        let from_device = moves
            .iter()
            .any(|m| matches!(&m.src, Source::Local(s) if s.kind() == MemKind::Device));
        let gather = (to == MemKind::Device && !from_device).then(|| GATHER_BYTES.min(chunk));
        // A ring of the agent's own has slots of the longest chunk cut ([`ring_slot`]), or of the
        // bytes the shorter moves into one region share; a ring named, of `chunk` bytes.
        let longest = (moves.iter()).map(|m| m.dst.len().min(chunk)).max();
        let mut by_region: HashMap<u64, u64> = HashMap::new();
        for m in &moves {
            *by_region.entry(m.dst.mem.id).or_default() += m.dst.len();
        }
        let most = by_region.values().copied().max().unwrap_or(0);
        let shared = match (longest, gather) {
            (Some(n), Some(g)) if n < g => Some(n.max(g.min(most))),
            _ => longest,
        };
        let slot = shared.map_or(chunk, |n| ring_slot(n).min(chunk));
        let mut rings: Vec<Arc<Ring>> = Vec::new();
        if opts.ring.is_some() {
            let ring = self.ring(opts.ring, chunk, None, None)?;
            for b in [&first, &second] {
                let reached = |m: &Move| reaches(&**b, &ring.mem, device_at(m).1);
                if !moves.iter().all(reached) {
                    let (id, name) = (ring.mem.id, b.name());
                    return Err(Error::Invalid(format!(
                        "ring region {id} is pinned memory that backend {name} did not allocate \
                         for the devices of the request"
                    )));
                }
            }
            rings.push(ring);
        }
        let (mut chunks, mut per_move) = (Vec::new(), Vec::new());
        for (k, m) in moves.iter().enumerate() {
            let ring = match opts.ring {
                Some(_) => 0,
                // The devices a ring serves share it: a ring of the agent's own memory serves
                // every device of its node.
                None => {
                    let (node, device) = device_at(m);
                    let ring = self.ring(None, slot, node, device)?;
                    match rings.iter().position(|r| Arc::ptr_eq(r, &ring)) {
                        Some(i) => i,
                        None => {
                            rings.push(ring);
                            rings.len() - 1
                        }
                    }
                }
            };
            let len = m.dst.len();
            let cuts: Vec<u64> = (0..len).step_by(chunk as usize).collect();
            per_move.push(cuts.len());
            for at in cuts {
                let n = chunk.min(len - at);
                chunks.push(Chunk {
                    of: k,
                    at,
                    src: m.src.part(at, n),
                    dst: m.dst.part(at, n),
                    ring,
                });
            }
        }
        // A group is consecutive chunks that are each a whole move of whole pages (so that each
        // is page-aligned in the slot, as direct I/O and DMA need), of one region and one ring,
        // whose bytes fit a slot of the ring up to the gather bound.
        let mut groups: Vec<Vec<Chunk>> = Vec::new();
        for c in chunks {
            let paged = |x: &Chunk| x.dst.len().is_multiple_of(pool::PAGE as u64);
            let fits = |g: &Vec<Chunk>| {
                let first = &g[0];
                let bytes = g.iter().map(|x| x.dst.len()).sum::<u64>() + c.dst.len();
                gather.is_some_and(|bound| bytes <= bound.min(rings[c.ring].slot))
                    && [first.of, c.of].iter().all(|&k| per_move[k] == 1)
                    && g.iter().all(paged)
                    && paged(&c)
                    && first.ring == c.ring
                    && Arc::ptr_eq(&first.dst.mem, &c.dst.mem)
            };
            match groups.last_mut() {
                Some(g) if fits(g) => g.push(c),
                _ => groups.push(vec![c]),
            }
        }
        // Groups take their slots in turn, a group of each device's region in turn, so that the
        // devices' hops run at once; a peer's grant is read in its order, as a peer lends device
        // memory in its order.
        if moves.iter().all(|m| matches!(m.src, Source::Local(_))) {
            groups = interleaved(groups, |g| match &g[0].src {
                Source::Local(s) if s.kind() == MemKind::Device => s.mem.id,
                _ => g[0].dst.mem.id,
            });
        }
        let mut ranges = Vec::with_capacity(groups.len());
        let mut chunks = Vec::new();
        for g in groups {
            ranges.push(chunks.len()..chunks.len() + g.len());
            chunks.extend(g);
        }
        Ok(Hops {
            first,
            second,
            chunks,
            groups: ranges,
            dsts: moves.into_iter().map(|m| m.dst).collect(),
            checks,
            arms,
            arm_of,
            slot_crc,
            per_move,
            held,
            pieces,
            rings,
            verify,
        })
    }

    /// The ring of `named`'s slots of `slot` bytes, the same while a request holds it; without a
    /// name, the agent's own ring of such slots on `node` for `device`, made at its first use.
    /// Where the backend that allocates the agent's pinned memory ([`Self::allocator`]) does and
    /// `device` is given, the ring is that backend's memory for the device, of
    /// [`AgentConfig::ring_slots_per_device`] slots and [`RING_LOOKAHEAD`]; otherwise it is the
    /// agent's own memory, of [`AgentConfig::ring_slots_per_device`] slots per TPU function on
    /// the node (on every node, for none) and [`RING_LOOKAHEAD`]. The lookahead is more where a
    /// memcpy part for each worker of a node takes more slots. With no node, the ring is placed
    /// as [`Agent::alloc_pinned`] places a pool, or bound to no node where the TPU functions span
    /// nodes.
    fn ring(
        self: &Arc<Self>,
        named: Option<RegionId>,
        slot: u64,
        node: Option<u32>,
        device: Option<u32>,
    ) -> Result<Arc<Ring>> {
        if let Some(id) = named {
            let mut rings = self.named_rings.lock().unwrap();
            if let Some(r) = rings.get(&(id.0, slot)).and_then(Weak::upgrade) {
                return Ok(r);
            }
            let mem = (self.regions.lock().unwrap().get(&id.0))
                .and_then(Weak::upgrade)
                .ok_or_else(|| Error::Invalid(format!("unknown region {}", id.0)))?;
            let ring = Ring::new(mem, slot)?;
            rings.retain(|_, r| r.strong_count() > 0);
            rings.insert((id.0, slot), Arc::downgrade(&ring));
            return Ok(ring);
        }
        let node = node.or_else(|| self.topology.device_node().ok().flatten());
        let by = self.allocator().map(|b| b.name().to_string()).zip(device);
        let devices = match by {
            Some(_) => 1,
            None => (self.topology.devices_by_node().into_iter())
                .filter(|&(n, _)| node.is_none() || n == node)
                .map(|(_, c)| c)
                .sum::<usize>()
                .max(1) as u64,
        };
        if let Some(r) = self.own_rings.lock().unwrap().get(&(node, slot, by)) {
            return Ok(r.clone());
        }
        // Enough chunks in their first hop at once for a memcpy part on each of a node's
        // workers: a chunk of a slot's bytes is cut into parts of at least the part floor.
        let parts_a_chunk = (slot / self.memcpy.part_bytes()).max(1);
        let lookahead = RING_LOOKAHEAD.max((self.workers.threads() as u64).div_ceil(parts_a_chunk));
        let slots = devices * self.ring_slots_per_device + lookahead;
        // Not under the lock: registering the ring's pool tells the backends of it.
        let pool = Agent(self.clone()).pinned_on(slots * slot, slot, node, device)?;
        let ring = Ring::new(pool.0.mem.clone(), slot)?;
        let mem = &pool.0.mem;
        let key = (node, slot, mem.allocated_by.clone().zip(mem.device));
        let mut own = self.own_rings.lock().unwrap();
        Ok(own.entry(key).or_insert(ring).clone())
    }

    /// `moves` through the backend of `pair`, checked against `checks` once they have landed.
    fn moves(
        &self,
        pair: Pair,
        moves: Vec<Move>,
        checks: Vec<SumCheck>,
        verify: Verify,
    ) -> Result<Moves> {
        self.moves_by(self.backend(pair)?, moves, checks, verify)
    }

    /// `moves` by `backend`, which moves each region they are of that is bound to a backend
    /// ([`Agent::register_device_for`]).
    fn moves_by(
        &self,
        backend: Arc<dyn Backend>,
        moves: Vec<Move>,
        checks: Vec<SumCheck>,
        verify: Verify,
    ) -> Result<Moves> {
        check_bound(Some(backend.name()), &moves)?;
        check_device_sums(kind_of_moves(&moves), checks.iter().map(|c| &c.sum), verify)?;
        Ok(Moves {
            backend,
            moves,
            checks,
            verify,
            arm_checks: Vec::new(),
        })
    }

    /// Runs a batch of moves through `backend` until it ends, `deadline` or `cancel`, then checks
    /// the sums of their descriptors, counting its seconds in the request's hops. Every move has
    /// ended when this returns.
    async fn run_batch(
        &self,
        m: &Moves,
        deadline: Instant,
        progress: Arc<Progress>,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<()> {
        let t0 = Instant::now();
        let got = self
            .run_batch_unclocked(m, deadline, progress, cancel)
            .await;
        let bytes = m.moves.iter().map(|m| m.dst.len()).sum();
        let seconds = t0.elapsed().as_secs_f64();
        let _ = REQUEST_HOPS.try_with(|c| c.batch(m.backend.name(), bytes, seconds));
        got
    }

    async fn run_batch_unclocked(
        &self,
        m: &Moves,
        deadline: Instant,
        progress: Arc<Progress>,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<()> {
        let Moves {
            backend,
            moves,
            checks,
            verify,
            arm_checks,
        } = m;
        let verify = *verify;
        let id = BatchId(self.next_id());
        let (tx, mut rx) = oneshot::channel();
        let batch = Batch {
            id,
            moves: moves.clone(),
            deadline,
            deferred: verify == Verify::Deferred,
        };
        let reported = progress.clone();
        backend.post(batch, Completion { tx, progress });
        let check = || {
            let dst = |k: usize| &moves[k].dst;
            let arm = reported.arm_sums.lock().unwrap().clone();
            if verify == Verify::Deferred {
                let armed = (arm_checks.iter())
                    .filter_map(|a| Some((a.moves.clone(), *arm.get(&a.moves.start)?)));
                let checks = with_armed(checks, armed, |k| dst(k).kind());
                check_sums(dst, &checks, verify, &reported, backend.name())?;
            } else {
                check_sums(dst, checks, verify, &reported, backend.name())?;
            }
            let mut by_desc = reported.desc_arm_sums.lock().unwrap();
            for a in arm_checks {
                if let Some(&sum) = arm.get(&a.moves.start) {
                    by_desc.insert(a.desc, sum);
                }
            }
            drop(by_desc);
            let checked: Vec<ArmCheck> = arm_checks.iter().filter(|a| a.checked).cloned().collect();
            let armed = arm_sum_checks(dst, &checked, &reported);
            check_sums(dst, &armed, verify, &reported, backend.name())
        };
        let ended = |r: std::result::Result<Result<()>, oneshot::error::RecvError>| {
            r.unwrap_or_else(|_| {
                Err(Error::Backend {
                    name: backend.name().to_string(),
                    msg: "dropped a batch without ending it".into(),
                })
            })
        };
        let stopped = tokio::select! {
            r = &mut rx => return ended(r).and_then(|()| check()),
            () = tokio::time::sleep_until(deadline) => Error::Deadline,
            () = cancelled(cancel) => Error::Cancelled,
        };
        backend.cancel(id);
        match ended(rx.await) {
            Ok(()) => check(),
            Err(Error::Cancelled) => Err(stopped),
            Err(e) => Err(e),
        }
    }

    async fn run_route(
        &self,
        route: &Route,
        deadline: Instant,
        progress: Arc<Progress>,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<()> {
        match route {
            Route::Direct(m) => self.run_batch(m, deadline, progress, cancel).await,
            Route::Hops(h) => self.run_hops(h, deadline, progress, cancel).await,
        }
    }

    /// Runs the groups of chunks of `h` at once, as many moving as the ring has slots, until they
    /// have all landed, one fails, `deadline` or `cancel`; then checks the sums of their
    /// descriptors. Every chunk has ended when this returns.
    async fn run_hops(
        &self,
        h: &Hops,
        deadline: Instant,
        progress: Arc<Progress>,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<()> {
        let (stop, stopped) = watch::channel(false);
        let failed: Mutex<Option<Error>> = Mutex::default();
        let landed: Vec<AtomicUsize> = h.per_move.iter().map(|_| AtomicUsize::new(0)).collect();
        // Per move, the sum of its chunks' device checksums, None once one landed unsummed.
        let dsums: Mutex<HashMap<usize, Option<[u32; 2]>>> = Mutex::default();
        // Per move whose CRC-32C is taken in the slots, its chunks' (offset, length, CRC).
        let crcs: Mutex<HashMap<usize, Vec<ChunkCrc>>> = Mutex::default();
        // Under Deferred, what the second hop took of the parts of each piece.
        let part_sums: Mutex<HashMap<usize, Vec<PartSum>>> = Mutex::default();
        let runs = h.groups.iter().map(|g| {
            let mut stopped = stopped.clone();
            let (stop, failed, landed, dsums, crcs, progress, part_sums) = (
                &stop, &failed, &landed, &dsums, &crcs, &progress, &part_sums,
            );
            async move {
                let group = &h.chunks[g.clone()];
                match self
                    .run_group(h, group, deadline, progress, &mut stopped)
                    .await
                {
                    Ok(sums) => {
                        for (c, ChunkSums { crc, dsum, parts }) in group.iter().zip(sums) {
                            for p in parts {
                                let mut by = part_sums.lock().unwrap();
                                by.entry(p.piece).or_default().push(p);
                            }
                            if let Some(crc) = crc {
                                let part = (c.at, c.dst.len() as usize, crc);
                                crcs.lock().unwrap().entry(c.of).or_default().push(part);
                            }
                            let mut d = dsums.lock().unwrap();
                            let lanes = d.entry(c.of).or_insert(Some([0, 0]));
                            *lanes = match (*lanes, dsum) {
                                (Some([a, b]), Some([x, y])) => {
                                    Some([a.wrapping_add(x), b.wrapping_add(y)])
                                }
                                _ => None,
                            };
                            drop(d);
                            progress.bytes.fetch_add(c.dst.len(), Ordering::Relaxed);
                            let done = landed[c.of].fetch_add(1, Ordering::AcqRel) + 1;
                            if done == h.per_move[c.of] {
                                progress.moves.fetch_add(h.held[c.of], Ordering::Relaxed);
                            }
                        }
                    }
                    Err(e) => {
                        failed.lock().unwrap().get_or_insert(e);
                        stop.send_replace(true);
                    }
                }
            }
        });
        let all = futures::future::join_all(runs);
        tokio::pin!(all);
        let by_caller = tokio::select! {
            _ = &mut all => false,
            () = cancelled(cancel) => {
                stop.send_replace(true);
                (&mut all).await;
                true
            }
        };
        if by_caller {
            return Err(Error::Cancelled);
        }
        if let Some(e) = failed.lock().unwrap().take() {
            return Err(e);
        }
        if let Some(p) = &h.pieces {
            let by_piece = std::mem::take(&mut *part_sums.lock().unwrap());
            return self.deferred_sums(h, p, by_piece, &progress.desc_arm_sums);
        }
        // What the moves landed, each move's as one batch's backend would report it.
        let whole = Progress::default();
        *whole.crcs.lock().unwrap() = (crcs.lock().unwrap().drain())
            .map(|(k, mut parts)| {
                parts.sort_unstable();
                let parts = parts.iter().map(|&(_, len, crc)| (len, crc));
                (k, crate::sums::crc32c_concat(parts))
            })
            .collect();
        *whole.dsums.lock().unwrap() = (dsums.lock().unwrap().drain())
            .filter_map(|(k, lanes)| lanes.map(|l| (k, l)))
            .collect();
        check_sums(|k| &h.dsts[k], &h.checks, h.verify, &whole, h.second.name())?;
        // An arm's CRC-32C of a descriptor not checked in its one chunk's slot is checked once
        // all of its chunks have landed: as the CRC of their slots', or of its destination.
        let by_desc = progress.desc_arm_sums.lock().unwrap().clone();
        let armed: Vec<SumCheck> = (h.arms.iter())
            .filter(|a| a.checked && !in_slot(h, a))
            .filter_map(|a| {
                let sum = by_desc.get(&a.desc).copied()?;
                matches!(sum, Sum::Crc32c(_)).then(|| SumCheck {
                    desc: a.desc,
                    sum,
                    moves: a.moves.clone(),
                    expected: true,
                })
            })
            .collect();
        check_sums(|k| &h.dsts[k], &armed, h.verify, &whole, h.first.name())
    }

    /// Records the sum each destination descriptor of `h` landed with ([`Verify::Deferred`]), from
    /// what its second hop took of the parts `by_piece` of each piece, `p`.
    fn deferred_sums(
        &self,
        h: &Hops,
        p: &Pieces,
        by_piece: HashMap<usize, Vec<PartSum>>,
        armed: &Mutex<HashMap<usize, Sum>>,
    ) -> Result<()> {
        let whole = Progress::default();
        let (mut crcs, mut dsums) = (HashMap::new(), HashMap::new());
        let by_desc = armed.lock().unwrap().clone();
        for (piece, mut parts) in by_piece {
            parts.sort_unstable_by_key(|s| s.at);
            if parts.iter().all(|s| s.crc.is_some()) {
                let each = parts
                    .iter()
                    .map(|s| (s.len as usize, s.crc.expect("checked")));
                crcs.insert(piece, crate::sums::crc32c_concat(each));
            }
            let lanes = parts.iter().map(|s| s.dsum).collect::<Option<Vec<_>>>();
            if let Some(lanes) = lanes {
                let sum = |lane: usize| lanes.iter().fold(0u32, |a, l| a.wrapping_add(l[lane]));
                dsums.insert(piece, [sum(0), sum(1)]);
            }
        }
        *whole.crcs.lock().unwrap() = crcs;
        *whole.dsums.lock().unwrap() = dsums;
        // An arm's runs are pieces from the first piece of its first run to that of the run past
        // its last.
        let arms = (h.arms.iter()).filter_map(|a| {
            let end = p.first.get(a.moves.end).copied();
            let pieces = p.first[a.moves.start]..end.unwrap_or(p.dsts.len());
            Some((pieces, *by_desc.get(&a.desc)?))
        });
        let checks = with_armed(&p.checks, arms, |k| p.dsts[k].kind());
        check_sums(|k| &p.dsts[k], &checks, h.verify, &whole, h.second.name())
    }

    /// Moves chunks `cs` of `h`, which share one slot of the ring, into it once one is free, each
    /// into its part of the slot in one batch of the first backend, and on from the slot into their
    /// destinations in one batch of the second; what the hops took of each chunk's bytes, in order.
    /// A chunk whose arm's sum is not the CRC-32C of its bytes fails the group before any of it
    /// moves on. The slot goes back once the second hop has ended.
    async fn run_group(
        &self,
        h: &Hops,
        cs: &[Chunk],
        deadline: Instant,
        progress: &Progress,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<Vec<ChunkSums>> {
        let t0 = Instant::now();
        let slot = tokio::select! {
            s = h.rings[cs[0].ring].take() => s,
            () = tokio::time::sleep_until(deadline) => return Err(Error::Deadline),
            () = cancelled(cancel) => return Err(Error::Cancelled),
        };
        let waited = t0.elapsed().as_secs_f64();
        let _ = REQUEST_HOPS.try_with(|c| *c.ring_wait_s.lock().unwrap() += waited);
        let whole = slot.span(cs.iter().map(|c| c.dst.len()).sum());
        let mut at = 0;
        let mids: Vec<Span> = (cs.iter())
            .map(|c| {
                let part = whole.part(at, c.dst.len());
                at += c.dst.len();
                part
            })
            .collect();
        let into = Moves {
            backend: h.first.clone(),
            moves: (cs.iter().zip(&mids))
                .map(|(c, mid)| Move {
                    src: c.src.clone(),
                    dst: mid.clone(),
                })
                .collect(),
            checks: Vec::new(),
            verify: h.verify,
            arm_checks: Vec::new(),
        };
        let slotted: Arc<Progress> = Arc::default();
        self.run_batch(&into, deadline, slotted.clone(), cancel)
            .await?;
        let mut crcs = Vec::with_capacity(cs.len());
        for (j, (c, mid)) in cs.iter().zip(&mids).enumerate() {
            let crc = h.slot_crc[c.of].then(|| {
                let taken = slotted.crcs.lock().unwrap().get(&j).copied();
                // SAFETY: the slot is the group's alone, and its first hop has ended.
                taken.unwrap_or_else(|| crate::sums::crc32c(unsafe { mid.bytes() }))
            });
            crcs.push(crc);
            if let Some(a) = h.arm_of[c.of].map(|i| &h.arms[i]) {
                let armed = slotted.arm_sums.lock().unwrap().get(&j).copied();
                if let Some(sum) = armed {
                    progress.desc_arm_sums.lock().unwrap().insert(a.desc, sum);
                }
                // A descriptor of this chunk alone is checked by its arm's CRC-32C here, in its
                // slot, before it moves on: a corrupt one never lands.
                if let (Some(want @ Sum::Crc32c(_)), Some(got)) = (armed, crc) {
                    if a.checked && in_slot(h, a) && want != Sum::Crc32c(got) {
                        return Err(Error::Integrity {
                            desc: a.desc,
                            expected: want,
                            got: Sum::Crc32c(got),
                        });
                    }
                }
            }
        }
        let parts: Vec<Option<Vec<Part>>> = (cs.iter())
            .map(|c| h.pieces.as_ref().map(|p| p.parts(h.held[c.of], c)))
            .collect();
        // Each chunk's second hop, a move or its parts' moves, one after another; the index of the
        // first move of each chunk's.
        let (mut moves, mut first) = (Vec::new(), Vec::new());
        for ((c, mid), parts) in cs.iter().zip(&mids).zip(&parts) {
            first.push(moves.len());
            match parts {
                Some(parts) => moves.extend(parts.iter().map(|p| Move {
                    src: Source::Local(mid.part(p.off, p.len)),
                    dst: c.dst.part(p.off, p.len),
                })),
                None => moves.push(Move {
                    src: Source::Local(mid.clone()),
                    dst: c.dst.clone(),
                }),
            }
        }
        let on = Moves {
            backend: h.second.clone(),
            moves,
            checks: Vec::new(),
            verify: h.verify,
            arm_checks: Vec::new(),
        };
        let landed: Arc<Progress> = Arc::default();
        self.run_batch(&on, deadline, landed.clone(), cancel)
            .await?;
        drop(slot);
        let crc_of = |k: usize| landed.crcs.lock().unwrap().get(&k).copied();
        let dsum_of = |k: usize| landed.dsums.lock().unwrap().get(&k).copied();
        let sums = (crcs.into_iter().zip(&first).zip(&parts))
            .map(|((crc, &first), parts)| ChunkSums {
                crc,
                dsum: dsum_of(first),
                parts: (parts.iter().flatten().enumerate())
                    .map(|(i, p)| PartSum {
                        piece: p.piece,
                        at: p.at,
                        len: p.len,
                        crc: crc_of(first + i),
                        dsum: dsum_of(first + i),
                    })
                    .collect(),
            })
            .collect();
        Ok(sums)
    }

    /// Takes a write from a peer into one of this agent's write grants: reads the peer's grant
    /// `source` into `target`'s descriptors, by `deadline`. A write that fails leaves the grant's
    /// use to the next one.
    async fn take_write(
        self: Arc<Self>,
        target: Grant,
        source: Grant,
        from: Peer,
        notify: Option<Vec<u8>>,
        deadline: Instant,
    ) -> Result<()> {
        let (spans, dst_sums) = self.claim_write(&target)?;
        let taken = self
            .read_write(spans, dst_sums, source, from, notify, deadline)
            .await;
        if taken.is_err() {
            self.refund_write(&target);
        }
        taken
    }

    /// Reads the peer's grant `source` into `spans`, whose descriptors' sums are `dst_sums`, and
    /// tells the agent's notifications of it if `notify`.
    async fn read_write(
        &self,
        spans: Vec<Span>,
        dst_sums: Vec<Option<Sum>>,
        source: Grant,
        from: Peer,
        notify: Option<Vec<u8>>,
        deadline: Instant,
    ) -> Result<()> {
        check_grant(&from, &source, false)?;
        let addr = from.data.clone().ok_or(Error::Revoked)?;
        let srcs = (source.descs.iter())
            .map(|s| Source::Remote {
                addr: addr.clone(),
                uuid: s.uuid,
                token: source.token,
                at: 0,
                len: s.len,
            })
            .collect();
        let sums: Vec<Option<Sum>> = source.descs.iter().map(|d| d.sum).collect();
        let (moves, checks) = pair(srcs, &sums, spans, &dst_sums)?;
        let verified = verified_descs(&dst_sums, |s| self.lands_checked(s));
        let read = Pair::Read(MemKind::Host, kind_of_moves(&moves));
        let moves = self.moves(read, moves, self.land_checks(checks), Verify::Sums)?;
        let (_keep, mut never) = watch::channel(false);
        self.run_batch(&moves, deadline, Arc::default(), &mut never)
            .await?;
        if let Some(bytes) = notify {
            self.push_notif(Notif {
                peer: from.name,
                bytes,
                verified,
            });
        }
        Ok(())
    }

    /// Takes one write of `target`, one of this agent's write grants: its destination spans and
    /// the sums the bytes of each must land with.
    fn claim_write(&self, target: &Grant) -> Result<(Vec<Span>, Vec<Option<Sum>>)> {
        let mut grants = self.grants.lock().unwrap();
        let rec = grants.get_mut(&target.id);
        let rec = rec.filter(|r| crate::tcp::same(&r.token, &target.token));
        let Some(w) = rec.and_then(|r| r.write.as_mut()) else {
            return Err(Error::Revoked);
        };
        if w.uses == 0 || w.deadline <= Instant::now() {
            return Err(Error::Revoked);
        }
        w.uses -= 1;
        Ok((w.spans.clone(), w.sums.clone()))
    }

    /// Gives back the use of `target`, one of this agent's write grants, that a write which then
    /// failed took ([`Self::claim_write`]): the destination's bytes are overwritten by the next
    /// write, and nobody was told of this one.
    fn refund_write(&self, target: &Grant) {
        let mut grants = self.grants.lock().unwrap();
        let rec = grants.get_mut(&target.id);
        let rec = rec.filter(|r| crate::tcp::same(&r.token, &target.token));
        if let Some(w) = rec.and_then(|r| r.write.as_mut()) {
            w.uses += 1;
        }
    }

    /// Takes one read of `grant`, one of this agent's read grants, for a reader in this process.
    /// An agent that listens on nothing counts the read here; of one that listens,
    /// [`Self::take_arms`] takes each descriptor's arm's use.
    fn claim_read(&self, grant: &Grant) -> Result<Claimed> {
        let mut grants = self.grants.lock().unwrap();
        let rec = grants.get_mut(&grant.id);
        let token = |r: &&mut GrantRec| crate::tcp::same(&r.token, &grant.token);
        let rec = rec.filter(|r| r.write.is_none()).filter(token);
        let rec = rec.ok_or(Error::Revoked)?;
        if rec.lending.is_some() {
            return Err(Error::Invalid(
                "a grant of device memory is read over tcp".into(),
            ));
        }
        if let Some((uses, deadline)) = &mut rec.unarmed {
            if *uses == 0 || *deadline <= Instant::now() {
                return Err(Error::Revoked);
            }
            *uses -= 1;
        }
        Ok(match &rec.pending {
            Some(p) => Claimed::Pending(p.lens.clone(), p.landed.subscribe()),
            None => Claimed::Whole(rec.spans.clone()),
        })
    }

    /// Takes one whole use of descriptors `descs` of `grant`, one of this agent's pending read
    /// grants, for a reader in this process, if each is armed: what each lends, which the reader
    /// holds until its copy of them has ended. `None`, taking nothing, if one is not armed.
    fn take_armed(&self, grant: &Grant, descs: Range<usize>) -> Result<Option<Vec<Arc<Lending>>>> {
        let grants = self.grants.lock().unwrap();
        let token = |r: &&GrantRec| crate::tcp::same(&r.token, &grant.token);
        let rec = grants.get(&grant.id).filter(token).ok_or(Error::Revoked)?;
        let p = rec.pending.as_ref().expect("claimed as a pending grant");
        let lent: Option<Vec<Arc<Lending>>> = p.armed[descs.clone()]
            .iter()
            .map(|a| a.as_ref().map(|a| a.lending.clone()))
            .collect();
        if lent.is_some() {
            self.take_arms(grant, descs)?;
        }
        Ok(lent)
    }

    /// Takes one whole use of the arms of descriptors `descs` of `grant`, one of this agent's read
    /// grants, for a reader in this process, as a pull of them over tcp would; nothing of an
    /// agent that listens on nothing, whose reads [`Self::claim_read`] counts.
    fn take_arms(&self, grant: &Grant, descs: Range<usize>) -> Result<()> {
        let Some(data) = &self.data else {
            return Ok(());
        };
        for d in &grant.descs[descs] {
            if !data.take_whole(d.uuid, &grant.token, d.len) {
                return Err(Error::Revoked);
            }
        }
        Ok(())
    }

    fn push_notif(&self, n: Notif) {
        self.notifs.queue.lock().unwrap().push_back(n);
        self.notifs.pushed.notify_one();
    }
}

/// Whether `backend` moves `mem`'s memory with no ring between, in a move whose other side is of
/// device `device`: all memory but pinned memory, and of pinned memory, any of a backend that
/// allocates none, or what it allocated for that device.
fn reaches(backend: &dyn Backend, mem: &RegionMem, device: Option<u32>) -> bool {
    mem.kind != MemKind::Pinned
        || !backend.allocates()
        || (mem.allocated_by.as_deref() == Some(backend.name()) && mem.device == device)
}

/// Whether `backend` moves memory of `mem`'s kind, from or into it, and `mem` is bound to no other
/// backend.
fn moves_region(backend: &dyn Backend, mem: &RegionMem) -> bool {
    let kind = mem.kind;
    let of_kind = backend.pairs().iter().any(|p| {
        let (Pair::Local(a, b) | Pair::Read(a, b)) = *p;
        a == kind || b == kind
    });
    of_kind && mem.bound.as_deref().is_none_or(|b| b == backend.name())
}

/// Tells `backend` of region `mem`, and has it told again once the region's memory goes.
fn register_with(backend: &Arc<dyn Backend>, mem: &RegionMem) {
    backend.register(&mem.info(), &*mem.owner);
    mem.registered.lock().unwrap().push(backend.clone());
}

/// `Invalid` if a region of `moves` is bound to a backend other than `backend`, of moves by it,
/// or to any, of moves through a ring.
fn check_bound(backend: Option<&str>, moves: &[Move]) -> Result<()> {
    let spans = moves.iter().flat_map(|m| match &m.src {
        Source::Local(s) => vec![s, &m.dst],
        Source::Remote { .. } => vec![&m.dst],
    });
    for s in spans {
        if let Some(b) = s.mem.bound.as_deref().filter(|&b| Some(b) != backend) {
            return Err(Error::Invalid(format!(
                "region {} is moved only by backend {b}",
                s.region()
            )));
        }
    }
    Ok(())
}

fn lens(spans: &[Span]) -> Vec<u64> {
    spans.iter().map(Span::len).collect()
}

/// The sum of each block of `descs`: a plain descriptor's own, none for the blocks of a strided
/// one.
fn sums_of(descs: &[Desc]) -> Vec<Option<Sum>> {
    descs
        .iter()
        .flat_map(|d| {
            assert!(d.count == 1 || d.sum.is_none(), "{d:?} is resolved");
            std::iter::repeat_n(d.sum, d.count as usize)
        })
        .collect()
}

/// The slot bytes of a ring of the agent's own for chunks of at most `longest` bytes: `longest`
/// rounded up to a power of two of at least a page, so that requests of a few sizes share rings.
fn ring_slot(longest: u64) -> u64 {
    longest.next_power_of_two().max(pool::PAGE as u64)
}

/// `items` in turns of one item per key, the keys in the order each first appears and each key's
/// items in their order: by their first letter, `[a1, a2, b1, a3, b2]` is `[a1, b1, a2, b2, a3]`.
fn interleaved<T>(items: Vec<T>, key: impl Fn(&T) -> u64) -> Vec<T> {
    let n = items.len();
    let mut by: Vec<(u64, VecDeque<T>)> = Vec::new();
    for item in items {
        let k = key(&item);
        match by.iter_mut().find(|(x, _)| *x == k) {
            Some((_, q)) => q.push_back(item),
            None => by.push((k, VecDeque::from([item]))),
        }
    }
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        out.extend(by.iter_mut().filter_map(|(_, q)| q.pop_front()));
    }
    out
}

/// `len` bytes of a request: from `src_at` of source descriptor `src`, into destination
/// descriptor `dst` from `dst_at`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Piece {
    src: usize,
    src_at: u64,
    dst: usize,
    dst_at: u64,
    len: u64,
}

/// A source and a destination list of descriptors of lengths `src` and `dst`, cut where either
/// one is cut: the pieces in order, each within one descriptor of each list, none of no bytes.
/// Refused unless the two lists hold as many bytes.
fn pieces(src: &[u64], dst: &[u64]) -> Result<Vec<Piece>> {
    let (a, b) = (src.iter().sum::<u64>(), dst.iter().sum::<u64>());
    if a != b {
        return Err(Error::Invalid(format!(
            "descriptors of {a} bytes in all into descriptors of {b}"
        )));
    }
    let mut out = Vec::with_capacity(src.len().max(dst.len()));
    let (mut i, mut i_at, mut j, mut j_at) = (0, 0, 0, 0);
    loop {
        while i < src.len() && i_at == src[i] {
            (i, i_at) = (i + 1, 0);
        }
        while j < dst.len() && j_at == dst[j] {
            (j, j_at) = (j + 1, 0);
        }
        // The lists end together, holding as many bytes.
        if i == src.len() {
            return Ok(out);
        }
        let len = (src[i] - i_at).min(dst[j] - j_at);
        out.push(Piece {
            src: i,
            src_at: i_at,
            dst: j,
            dst_at: j_at,
            len,
        });
        (i_at, j_at) = (i_at + len, j_at + len);
    }
}

/// A sum a request checks once its moves have landed: of descriptor `desc` of the list that
/// carries it, whose bytes moves `moves` are, in order.
#[derive(Debug, Clone)]
struct SumCheck {
    desc: usize,
    sum: Sum,
    moves: Range<usize>,
    /// Whether `sum` is one the request expects. A check that is not has a `sum` of zeros, of the
    /// kind the descriptor's bytes are taken one of, which a request with [`Verify::Deferred`]
    /// reports as the descriptor's landed sum.
    expected: bool,
}

/// Whether span `b` follows on from `a` in the same region, within one piece of pinned memory.
fn span_follows(a: &Span, b: &Span) -> bool {
    Arc::ptr_eq(&a.mem, &b.mem)
        && a.offset + a.len == b.offset
        && (a.mem.piece).is_none_or(|p| a.offset / p == (b.offset + b.len - 1) / p)
}

/// Whether source `b` follows on from `a` in the same region, or the same arm of a peer's.
fn source_follows(a: &Source, b: &Source) -> bool {
    match (a, b) {
        (Source::Local(a), Source::Local(b)) => span_follows(a, b),
        (
            Source::Remote {
                addr,
                uuid,
                token,
                at,
                len,
            },
            Source::Remote {
                addr: b_addr,
                uuid: b_uuid,
                token: b_token,
                at: b_at,
                ..
            },
        ) => (addr, uuid, token, at + len) == (b_addr, b_uuid, b_token, *b_at),
        _ => false,
    }
}

/// `moves` coalesced into runs, and `checks` over the runs: a move joins the run before it if it
/// follows on from it on both sides ([`source_follows`], [`span_follows`]) and no check's moves
/// start or end between the two, so that each check's moves are whole runs; `arms` likewise,
/// taken to their runs. Per run, how many of `moves` it holds.
fn coalesced(
    moves: Vec<Move>,
    mut checks: Vec<SumCheck>,
    arms: &mut [ArmCheck],
) -> (Vec<Move>, Vec<SumCheck>, Vec<usize>) {
    let bounds: HashSet<usize> = (checks.iter().map(|c| &c.moves))
        .chain(arms.iter().map(|a| &a.moves))
        .flat_map(|m| [m.start, m.end])
        .collect();
    // Per move, the run that holds it; then the runs' count, where a check's moves may end.
    let mut run_of = Vec::with_capacity(moves.len() + 1);
    let (mut runs, mut held): (Vec<Move>, Vec<usize>) = (Vec::new(), Vec::new());
    for (k, m) in moves.into_iter().enumerate() {
        let joins = runs.last().is_some_and(|r| {
            !bounds.contains(&k) && source_follows(&r.src, &m.src) && span_follows(&r.dst, &m.dst)
        });
        if joins {
            let r = runs.last_mut().expect("a run to join");
            match &mut r.src {
                Source::Local(s) => s.len += m.dst.len,
                Source::Remote { len, .. } => *len += m.dst.len,
            }
            r.dst.len += m.dst.len;
            *held.last_mut().expect("a count per run") += 1;
        } else {
            runs.push(m);
            held.push(1);
        }
        run_of.push(runs.len() - 1);
    }
    run_of.push(runs.len());
    // A check's moves start and end at runs' starts, or past the last run.
    for c in &mut checks {
        c.moves = run_of[c.moves.start]..run_of[c.moves.end];
    }
    for a in arms.iter_mut() {
        a.moves = run_of[a.moves.start]..run_of[a.moves.end];
    }
    (runs, checks, held)
}

/// The moves of `srcs` into `dsts`, cut where either list is cut ([`pieces`]), and the sums they
/// are checked against: each destination descriptor's sum of `dst_sums`, and each source
/// descriptor's of `src_sums` unless a destination descriptor's sum is over the same bytes.
/// Refuses a move that breaks a direct file's alignment, and a write into objects that does not
/// make each up whole, in order.
fn pair(
    srcs: Vec<Source>,
    src_sums: &[Option<Sum>],
    dsts: Vec<Span>,
    dst_sums: &[Option<Sum>],
) -> Result<(Vec<Move>, Vec<SumCheck>)> {
    let src_lens: Vec<u64> = srcs.iter().map(Source::len).collect();
    let (pieces, checks) = paired(&src_lens, src_sums, &lens(&dsts), dst_sums)?;
    let moves = piece_moves(&pieces, |p| srcs[p.src].part(p.src_at, p.len), &dsts)?;
    Ok((moves, checks))
}

/// Under [`Verify::Deferred`], `checks` of a source list of descriptors of lengths `src` moved
/// into a destination list of lengths `dst` of memory of kind `kind` ([`pieces`]), made one over
/// each destination descriptor of bytes, in order: the sum the descriptor was expected to have
/// (its own, or a source descriptor's over the same bytes), else a sum of the kind taken where
/// its bytes land, to report. Refuses a sum that is not checked where the bytes land. Other
/// requests' checks are returned as they are.
fn marked(
    verify: Verify,
    src: &[u64],
    dst: &[u64],
    kind: MemKind,
    checks: Vec<SumCheck>,
) -> Result<Vec<SumCheck>> {
    if verify != Verify::Deferred {
        return Ok(checks);
    }
    check_device_sums(kind, checks.iter().map(|c| &c.sum), Verify::Sums)?;
    let zero = match kind {
        MemKind::Device => Sum::Device([0, 0]),
        _ => Sum::Crc32c(0),
    };
    let pieces = pieces(src, dst)?;
    let at = |d: usize| pieces.partition_point(|p| p.dst < d);
    let marks = (0..dst.len()).filter(|&d| at(d) < at(d + 1)).map(|desc| {
        let moves = at(desc)..at(desc + 1);
        match checks.iter().find(|c| c.moves == moves) {
            Some(c) => SumCheck { desc, ..c.clone() },
            None => SumCheck {
                desc,
                sum: zero,
                moves,
                expected: false,
            },
        }
    });
    Ok(marks.collect())
}

/// `checks` with, for each of `arms`, the moves of a source descriptor and the sum its arm was
/// made with, that sum as the expected one of the check over the same moves that expects none, if
/// it is of the kind taken where those moves land (`kind(k)`, of move `k`).
fn with_armed(
    checks: &[SumCheck],
    arms: impl IntoIterator<Item = (Range<usize>, Sum)>,
    kind: impl Fn(usize) -> MemKind,
) -> Vec<SumCheck> {
    let mut checks = checks.to_vec();
    for (moves, sum) in arms {
        let of = |c: &&mut SumCheck| c.moves == moves && !c.expected;
        let landing = kind(moves.start);
        if let Some(c) = checks
            .iter_mut()
            .find(of)
            .filter(|_| checkable(landing, &sum))
        {
            c.sum = sum;
            c.expected = true;
        }
    }
    checks
}

/// The pieces of a source list of descriptors of lengths `src` into a destination list of
/// lengths `dst` ([`pieces`]), each a move, and the sums the moves are checked against, as
/// [`pair`] gives them.
fn paired(
    src: &[u64],
    src_sums: &[Option<Sum>],
    dst: &[u64],
    dst_sums: &[Option<Sum>],
) -> Result<(Vec<Piece>, Vec<SumCheck>)> {
    let pieces = pieces(src, dst)?;
    // Per descriptor of a list, the moves of its bytes: its pieces are consecutive.
    let moves_of = |n: usize, desc: fn(&Piece) -> usize| -> Vec<Range<usize>> {
        let at = |d: usize| pieces.partition_point(|p| desc(p) < d);
        (0..n).map(|d| at(d)..at(d + 1)).collect()
    };
    let checks_of = |sums: &[Option<Sum>], ranges: Vec<Range<usize>>| -> Vec<SumCheck> {
        (sums.iter().zip(ranges).enumerate())
            .filter_map(|(desc, (s, moves))| {
                s.map(|sum| SumCheck {
                    desc,
                    sum,
                    moves,
                    expected: true,
                })
            })
            .collect()
    };
    let mut checks = checks_of(dst_sums, moves_of(dst.len(), |p| p.dst));
    let covered: HashSet<(usize, usize)> = (checks.iter())
        .map(|c| (c.moves.start, c.moves.end))
        .collect();
    let from = checks_of(src_sums, moves_of(src.len(), |p| p.src));
    checks.extend(
        from.into_iter()
            .filter(|c| !covered.contains(&(c.moves.start, c.moves.end))),
    );
    checks.sort_by_key(|c| c.moves.start);
    Ok((pieces, checks))
}

/// The moves of `pieces`, each from the source `src` gives it into its part of `dsts`. Refuses a
/// move that breaks a direct file's alignment, and a write into objects that does not make each
/// up whole, in order.
fn piece_moves(
    pieces: &[Piece],
    src: impl Fn(&Piece) -> Source,
    dsts: &[Span],
) -> Result<Vec<Move>> {
    let moves: Vec<Move> = (pieces.iter())
        .map(|p| Move {
            src: src(p),
            dst: dsts[p.dst].part(p.dst_at, p.len),
        })
        .collect();
    for m in &moves {
        direct_aligned(&m.dst)?;
        if let Source::Local(s) = &m.src {
            direct_aligned(s)?;
            direct_memory(s, &m.dst)?;
            direct_memory(&m.dst, s)?;
        }
    }
    whole_objects(&moves)?;
    Ok(moves)
}

/// The kind of a list's spans, which [`Inner::resolve`] keeps to one; host for an empty list.
fn kind_of(spans: &[Span]) -> MemKind {
    spans.first().map_or(MemKind::Host, Span::kind)
}

fn kind_of_moves(moves: &[Move]) -> MemKind {
    moves.first().map_or(MemKind::Host, |m| m.dst.kind())
}

/// Refuses `span` of a file opened for direct I/O unless its offset and length are aligned as the
/// file's I/O must be.
fn direct_aligned(span: &Span) -> Result<()> {
    let Some(f) = span.mem.file().filter(|f| f.align > 1) else {
        return Ok(());
    };
    if !span.offset.is_multiple_of(f.align) || !span.len.is_multiple_of(f.align) {
        return Err(Error::Invalid(format!(
            "{}+{} of region {} breaks its direct I/O's {}-byte alignment",
            span.offset, span.len, span.mem.id, f.align
        )));
    }
    Ok(())
}

/// Refuses memory `mem` that a direct file span `file` moves from or into, unless it is aligned as
/// the file's I/O must be.
fn direct_memory(file: &Span, mem: &Span) -> Result<()> {
    let Some(f) = file.mem.file().filter(|f| f.align > 1) else {
        return Ok(());
    };
    if mem.kind().is_host() && !(mem.ptr() as u64).is_multiple_of(f.align) {
        return Err(Error::Invalid(format!(
            "memory at {:p} breaks the {}-byte alignment of region {}'s direct I/O",
            mem.ptr(),
            f.align,
            file.mem.id
        )));
    }
    Ok(())
}

/// Refuses moves into objects unless the moves of each object follow on and make it up whole, in
/// order: an object is written in one upload.
fn whole_objects(moves: &[Move]) -> Result<()> {
    if kind_of_moves(moves) != MemKind::Object {
        return Ok(());
    }
    let to: Vec<&Span> = moves.iter().map(|m| &m.dst).collect();
    let mut written = HashSet::new();
    for object in to.chunk_by(|a, b| a.mem.id == b.mem.id) {
        let ends = object
            .iter()
            .try_fold(0, |at, s| (s.offset == at).then_some(at + s.len));
        let id = object[0].mem.id;
        if ends != Some(object[0].mem.len) || !written.insert(id) {
            return Err(Error::Invalid(format!(
                "the descriptors written into object region {id} do not make it up whole, in order"
            )));
        }
    }
    Ok(())
}

/// Refuses, under `verify`, a device checksum of bytes that land outside device memory, of kind
/// `dst`, and a CRC-32C of bytes that land in it: each sum is checked where its bytes land.
fn check_device_sums<'a>(
    dst: MemKind,
    sums: impl IntoIterator<Item = &'a Sum>,
    verify: Verify,
) -> Result<()> {
    if verify == Verify::None {
        return Ok(());
    }
    for s in sums {
        match (dst == MemKind::Device, s) {
            (false, Sum::Device(_)) => {
                return Err(Error::Invalid(
                    "a device checksum is checked where bytes land in device memory".into(),
                ))
            }
            (true, Sum::Crc32c(_)) => {
                return Err(Error::Invalid(
                    "a CRC-32C is checked where bytes land in host memory, a file or an object"
                        .into(),
                ))
            }
            _ => {}
        }
    }
    Ok(())
}

/// The record in `grants` of `grant`, one of the agent's pending read grants, each of `descs` an
/// index of its descriptors: `Revoked` once the grant has ended, else `Invalid` unless it is one.
/// The sum descriptor `k` of `p` is armed with given `sum`: the grant's own, else `sum`. `Invalid`
/// if both are given and differ, or if `k` is armed already with another.
fn armed_sum(p: &Pending, k: usize, sum: Option<Sum>) -> Result<Option<Sum>> {
    let own = p.sums[k].or_else(|| p.armed[k].as_ref().and_then(|a| a.lending.sum));
    match (own, sum) {
        (Some(a), Some(b)) if a != b => Err(Error::Invalid(format!(
            "descriptor {k} is armed with {b:?}, but its sum is {a:?}"
        ))),
        _ => Ok(own.or(sum)),
    }
}

fn pending_rec<'a>(
    grants: &'a mut HashMap<u64, GrantRec>,
    grant: &Grant,
    descs: &[usize],
) -> Result<&'a mut GrantRec> {
    let rec = grants.get_mut(&grant.id).ok_or(Error::Revoked)?;
    if !crate::tcp::same(&rec.token, &grant.token) {
        return Err(Error::Invalid("a grant under another token".into()));
    }
    let Some(p) = &rec.pending else {
        return Err(Error::Invalid("not a pending read grant".into()));
    };
    let n = p.lens.len();
    if let Some(k) = descs.iter().find(|&&k| k >= n) {
        return Err(Error::Invalid(format!("descriptor {k} of a grant of {n}")));
    }
    if p.deadline <= Instant::now() {
        return Err(Error::Revoked);
    }
    Ok(rec)
}

/// The indices of the destination descriptors of `sums` whose sum satisfies `checked`.
fn verified_descs(sums: &[Option<Sum>], checked: impl Fn(&Sum) -> bool) -> Vec<usize> {
    (sums.iter().enumerate())
        .filter(|(_, s)| s.as_ref().is_some_and(&checked))
        .map(|(d, _)| d)
        .collect()
}

fn check_grant(peer: &Peer, g: &Grant, write: bool) -> Result<()> {
    check_wire(g.wire, &g.agent)?;
    if g.agent != peer.name {
        return Err(Error::Invalid(format!(
            "a grant of {} used as {}'s",
            g.agent, peer.name
        )));
    }
    if g.write != write {
        let want = if write { "write" } else { "read" };
        return Err(Error::Invalid(format!(
            "a grant that does not allow a {want}"
        )));
    }
    Ok(())
}

/// Checks each of `checks` under `verify` against what its moves landed, `dst(k)` the destination
/// of move `k`: a CRC-32C against the CRCs of its moves combined in order, each the one its
/// backend took as it moved the bytes, else the destination read again; a device checksum
/// against the sum of those its backend took where its moves' bytes landed in device memory.
/// Which sum is checked where was checked when the request was planned. Under
/// [`Verify::Deferred`], each check's landed sum is recorded in the request's report and none is
/// compared.
fn check_sums<'a>(
    dst: impl Fn(usize) -> &'a Span,
    checks: &[SumCheck],
    verify: Verify,
    progress: &Progress,
    backend: &str,
) -> Result<()> {
    if verify == Verify::None {
        return Ok(());
    }
    let crcs = progress.crcs.lock().unwrap();
    let dsums = progress.dsums.lock().unwrap();
    for c in checks {
        let got = match c.sum {
            Sum::Crc32c(_) => {
                let parts = c.moves.clone().map(|k| {
                    let d = dst(k);
                    let crc = crcs.get(&k).copied().unwrap_or_else(|| {
                        assert!(
                            d.kind().is_host(),
                            "a backend writing a file or an object sums it"
                        );
                        // SAFETY: the move has ended, and the destination is the request's
                        // alone.
                        crate::sums::crc32c(unsafe { d.bytes() })
                    });
                    (d.len() as usize, crc)
                });
                Sum::Crc32c(crate::sums::crc32c_concat(parts))
            }
            Sum::Device(_) => {
                let mut lanes = [0u32; 2];
                for k in c.moves.clone() {
                    let [x, y] = *dsums.get(&k).ok_or_else(|| Error::Backend {
                        name: backend.to_string(),
                        msg: format!("landed descriptor {} in device memory unsummed", c.desc),
                    })?;
                    lanes = [lanes[0].wrapping_add(x), lanes[1].wrapping_add(y)];
                }
                Sum::Device(lanes)
            }
        };
        if verify == Verify::Deferred {
            let expected = c.expected.then_some(c.sum);
            let landed = LandedSum {
                desc: c.desc,
                got,
                expected,
            };
            let _ = REQUEST_HOPS.try_with(|h| h.sums.lock().unwrap().push(landed));
        } else if got != c.sum {
            return Err(Error::Integrity {
                desc: c.desc,
                expected: c.sum,
                got,
            });
        }
    }
    Ok(())
}

/// A batch's moves, the backend that makes them, and the sums they are checked against.
struct Moves {
    backend: Arc<dyn Backend>,
    moves: Vec<Move>,
    checks: Vec<SumCheck>,
    verify: Verify,
    /// The source descriptors checked against the sum their arm was made with, as the backend
    /// reports it ([`Completion::armed_sum`]), where it reports one.
    arm_checks: Vec<ArmCheck>,
}

/// A source descriptor, `desc`, whose bytes are `moves`, all of one arm: its arm's sum reported,
/// and if `checked` its bytes checked against it.
#[derive(Clone)]
struct ArmCheck {
    desc: usize,
    moves: Range<usize>,
    checked: bool,
}

/// Whether `a`'s descriptor is checked by its arm's CRC-32C in its slot, before it moves on: one
/// chunk of `h` (one move, cut in no more chunks) whose CRC is taken there.
fn in_slot(h: &Hops, a: &ArmCheck) -> bool {
    a.moves.len() == 1 && h.per_move[a.moves.start] == 1 && h.slot_crc[a.moves.start]
}

/// Whether `sum` is checked where bytes land in memory of `kind`: a device checksum in device
/// memory, a CRC-32C elsewhere.
fn checkable(kind: MemKind, sum: &Sum) -> bool {
    matches!(
        (kind == MemKind::Device, sum),
        (true, Sum::Device(_)) | (false, Sum::Crc32c(_))
    )
}

/// The checks of `arm_checks` whose arm's sum the backend reported in `progress`, of the memory
/// their moves landed in (`dst(k)`, of move `k`).
fn arm_sum_checks<'a>(
    dst: impl Fn(usize) -> &'a Span,
    arm_checks: &[ArmCheck],
    progress: &Progress,
) -> Vec<SumCheck> {
    let arm = progress.arm_sums.lock().unwrap();
    (arm_checks.iter())
        .filter_map(|c| {
            let sum = *arm.get(&c.moves.start)?;
            checkable(dst(c.moves.start).kind(), &sum).then(|| SumCheck {
                desc: c.desc,
                sum,
                moves: c.moves.clone(),
                expected: true,
            })
        })
        .collect()
}

/// How a request's moves run.
enum Route {
    /// In one batch of the backend that moves their pair.
    Direct(Moves),
    /// Through a ring of pinned memory, in two hops ([`Inner::hops`]).
    Hops(Hops),
}

impl Route {
    fn bytes(&self) -> u64 {
        match self {
            Self::Direct(m) => m.moves.iter().map(|m| m.dst.len()).sum(),
            Self::Hops(h) => h.dsts.iter().map(Span::len).sum(),
        }
    }
}

/// A request's chunks, moved through `rings` by `first` into their slots and by `second` on into
/// the destination. A move here is a run of the request's moves ([`coalesced`]).
struct Hops {
    first: Arc<dyn Backend>,
    second: Arc<dyn Backend>,
    chunks: Vec<Chunk>,
    /// The chunks, in ranges, that share a slot of a ring and move in two batches, one a hop:
    /// each a group of whole moves, or a chunk alone.
    groups: Vec<Range<usize>>,
    /// The destinations of the moves, whole, the sums checked once their chunks have all landed,
    /// and the chunks of each move.
    dsts: Vec<Span>,
    checks: Vec<SumCheck>,
    /// The source descriptors whose arms' sums are reported and checked, in moves; per move, the
    /// one that holds it, if any.
    arms: Vec<ArmCheck>,
    arm_of: Vec<Option<usize>>,
    /// Per move, whether its chunks' CRC-32Cs are taken where they land in their slots.
    slot_crc: Vec<bool>,
    per_move: Vec<usize>,
    /// Per move, how many of the request's moves it holds.
    held: Vec<usize>,
    /// Of a request with [`Verify::Deferred`], its moves as they were before they were held in
    /// runs.
    pieces: Option<Box<Pieces>>,
    rings: Vec<Arc<Ring>>,
    verify: Verify,
}

/// A request's moves, its pieces, before [`coalesced`] ran them together: per run, its first
/// piece; the destination of each piece; and the checks over the pieces, one for each destination
/// descriptor.
struct Pieces {
    first: Vec<usize>,
    dsts: Vec<Span>,
    checks: Vec<SumCheck>,
}

/// `len` bytes at `at` of a piece, `off` bytes into the chunk that holds them.
struct Part {
    piece: usize,
    at: u64,
    off: u64,
    len: u64,
}

impl Pieces {
    /// The parts of piece bytes that chunk `c` of a run of `held` pieces holds, in order.
    fn parts(&self, held: usize, c: &Chunk) -> Vec<Part> {
        let (from, to) = (c.at, c.at + c.dst.len());
        let mut parts = Vec::new();
        let mut start = 0u64;
        for piece in self.first[c.of]..self.first[c.of] + held {
            let len = self.dsts[piece].len();
            let (lo, hi) = (start.max(from), (start + len).min(to));
            if lo < hi {
                parts.push(Part {
                    piece,
                    at: lo - start,
                    off: lo - from,
                    len: hi - lo,
                });
            }
            start += len;
        }
        parts
    }
}

/// A chunk of move `of`, `at` bytes into it, through ring `ring` of its request's.
struct Chunk {
    of: usize,
    at: u64,
    src: Source,
    dst: Span,
    ring: usize,
}

/// A chunk's offset in its move, its length and the CRC-32C of its bytes.
type ChunkCrc = (u64, usize, u32);

/// What the hops of a chunk took of its bytes: the CRC-32C where it landed in its slot, if its
/// move's is taken there, and the device checksum where it landed in device memory, if the
/// second hop took one.
struct ChunkSums {
    crc: Option<u32>,
    dsum: Option<[u32; 2]>,
    /// Of a request with [`Verify::Deferred`], what the second hop took of each part of a piece
    /// the chunk holds.
    parts: Vec<PartSum>,
}

/// The CRC-32C and the device checksum the second hop took of a part of a piece, `len` bytes at
/// `at`.
struct PartSum {
    piece: usize,
    at: u64,
    len: u64,
    crc: Option<u32>,
    dsum: Option<[u32; 2]>,
}

/// Resolves once `cancel` is set; never if its sender goes unset.
async fn cancelled(cancel: &mut watch::Receiver<bool>) {
    if cancel.wait_for(|c| *c).await.is_err() {
        std::future::pending::<()>().await;
    }
}

enum Plan {
    Batch {
        route: Route,
        /// The peers whose grants the request reads, told of it once it has landed.
        notify_to: Vec<Peer>,
        /// Of a read of peers' grants over tcp, their descriptors, whose arms' sums the report
        /// gives; else 0.
        armed: usize,
    },
    Write {
        peer: Peer,
        target: Grant,
        descs: Vec<Desc>,
        srcs: Vec<Span>,
    },
    /// A read of the grant of an agent of this process.
    LocalRead {
        peer: Peer,
        grant: Grant,
        to: Vec<Span>,
        dst_sums: Vec<Option<Sum>>,
        verify: Verify,
    },
    /// A write into the grant of an agent of this process.
    LocalWrite {
        peer: Peer,
        target: Grant,
        descs: Vec<Desc>,
        srcs: Vec<Span>,
    },
    Copies(copies::Copies),
    /// A request whose source bytes pass through a transform.
    Transform(xform::Xform),
}

struct ReqInner {
    agent: Arc<Inner>,
    /// The request's id among the agent's, which a refused repost names.
    id: u64,
    plan: Plan,
    opts: ReqOpts,
    /// Whether a post of the request has not ended yet.
    in_flight: AtomicBool,
}

/// A planned request, posted any number of times, one post at a time.
#[derive(Clone)]
pub struct Req(Arc<ReqInner>);

impl Req {
    /// Starts the request without blocking: `Busy` if the request has a post that has not ended,
    /// or if the agent has as many posted as it admits.
    pub fn post(&self) -> Result<Posted> {
        let agent = &self.0.agent;
        if self.0.in_flight.swap(true, Ordering::AcqRel) {
            return Err(Error::Busy(format!(
                "request {} of agent {} has a post in flight",
                self.0.id, agent.name
            )));
        }
        if agent.posted.fetch_add(1, Ordering::AcqRel) >= agent.max_posted {
            agent.posted.fetch_sub(1, Ordering::AcqRel);
            self.0.in_flight.store(false, Ordering::Release);
            return Err(Error::Busy(TOO_MANY_POSTED.into()));
        }
        let (state, ended) = watch::channel(None);
        let (cancel, cancelled) = watch::channel(false);
        let progress: Arc<Progress> = Arc::default();
        let (io, copies) = match &self.0.plan {
            Plan::Copies(c) => {
                let (io, caller) = c.io();
                (Some(io), Some(caller))
            }
            _ => (None, None),
        };
        let req = self.0.clone();
        let (p, reported) = (progress.clone(), progress.clone());
        let read = copies.as_ref().map(|c| c.state.clone());
        agent.rt.spawn(async move {
            let t0 = Instant::now();
            let by_addr: Arc<ByAddr> = Arc::default();
            let hops: Arc<HopClock> = Arc::default();
            let run = req.run(p, cancelled, io);
            let run = REQUEST_BYTES_BY_ADDR.scope(by_addr.clone(), run);
            let run = REQUEST_HOPS.scope(hops.clone(), run);
            let got = run.await.map(|bytes| {
                let seconds = t0.elapsed().as_secs_f64();
                let nics = (req.agent.by_nic([by_addr.get()]).into_iter())
                    .map(|(nic, [bytes])| NicBytes {
                        nic,
                        bytes,
                        rate: bytes as f64 / seconds / 1e9,
                    })
                    .collect();
                let (sources, corrupt) = match &read {
                    Some(c) => {
                        let st = c.borrow();
                        (st.sources.clone(), st.corrupt.clone())
                    }
                    None => (Vec::new(), Vec::new()),
                };
                let armed_sums = match &req.plan {
                    Plan::Batch { armed, .. } => {
                        let by_desc = reported.desc_arm_sums.lock().unwrap();
                        (0..*armed).map(|d| by_desc.get(&d).copied()).collect()
                    }
                    _ => Vec::new(),
                };
                let mut sums = std::mem::take(&mut *hops.sums.lock().unwrap());
                sums.sort_by_key(|s| s.desc);
                let source_bytes = match &req.plan {
                    Plan::Transform(_) => hops.source_bytes.load(Ordering::Relaxed),
                    _ => bytes,
                };
                Report {
                    bytes,
                    source_bytes,
                    seconds,
                    nics,
                    sources,
                    corrupt,
                    hops: std::mem::take(&mut *hops.hops.lock().unwrap()),
                    ring_wait_s: *hops.ring_wait_s.lock().unwrap(),
                    armed_sums,
                    sums,
                    retries: reported.retries.load(Ordering::Relaxed),
                    retried_stripes: reported.retried_stripes.load(Ordering::Relaxed),
                    retried_bytes: reported.retried_bytes.load(Ordering::Relaxed),
                }
            });
            req.agent.posted.fetch_sub(1, Ordering::AcqRel);
            // Before the post's end is told, so that a caller who sees it may post again.
            req.in_flight.store(false, Ordering::Release);
            state.send_replace(Some(got));
        });
        Ok(Posted {
            ended,
            cancel: Arc::new(cancel),
            progress,
            copies,
        })
    }
}

impl ReqInner {
    /// Runs the request once, telling `copies` of a read of copies' each change and failing and
    /// adding the sources its caller does; its bytes.
    async fn run(
        &self,
        progress: Arc<Progress>,
        mut cancel: watch::Receiver<bool>,
        copies: Option<copies::CopiesIo>,
    ) -> Result<u64> {
        let deadline = Instant::now() + self.opts.timeout;
        match &self.plan {
            Plan::Batch {
                route, notify_to, ..
            } => {
                let agent = &self.agent;
                agent
                    .run_route(route, deadline, progress, &mut cancel)
                    .await?;
                if let Some(bytes) = &self.opts.notify {
                    for peer in notify_to {
                        let ctl = peer.ctl.as_ref().ok_or_else(|| {
                            Error::Invalid(format!("{} takes no notifications", peer.name))
                        })?;
                        let msg = Ctl::Notify {
                            from: agent.name.clone(),
                            bytes: bytes.clone(),
                        };
                        tokio::time::timeout_at(deadline, call(ctl, &msg))
                            .await
                            .map_err(|_| Error::Deadline)??;
                    }
                }
                Ok(route.bytes())
            }
            Plan::Write {
                peer,
                target,
                descs,
                srcs,
            } => {
                let agent = &self.agent;
                let sums = sums_of(descs);
                let source = agent.grant(descs, srcs.clone(), sums, deadline, 1, false, false)?;
                let msg = Ctl::Write(Box::new(WriteMsg {
                    target: target.clone(),
                    source: source.clone(),
                    from: agent.peer(),
                    notify: self.opts.notify.clone(),
                    timeout_s: self.opts.timeout.as_secs_f64(),
                }));
                let ctl = peer.ctl.as_ref().expect("checked when planned");
                let reply = call(ctl, &msg);
                tokio::pin!(reply);
                let stopped = tokio::select! {
                    r = &mut reply => {
                        r?;
                        let bytes = srcs.iter().map(Span::len).sum();
                        progress.moves.store(srcs.len(), Ordering::Relaxed);
                        progress.bytes.store(bytes, Ordering::Relaxed);
                        return Ok(bytes);
                    }
                    () = tokio::time::sleep_until(deadline) => Error::Deadline,
                    () = cancelled(&mut cancel) => Error::Cancelled,
                };
                // The peer's read of the source fails once it is revoked, and the peer answers
                // once that read has ended; a peer that does not answer has failed.
                Agent(agent.clone()).revoke(&source);
                match tokio::time::timeout(PEER_GRACE, reply).await {
                    Ok(Ok(())) => Ok(srcs.iter().map(Span::len).sum()),
                    Ok(Err(_)) => Err(stopped),
                    Err(_) => Err(Error::PeerFailed(format!(
                        "{} did not end a stopped write within {PEER_GRACE:?}",
                        peer.name
                    ))),
                }
            }
            Plan::LocalRead {
                peer,
                grant,
                to,
                dst_sums,
                verify,
            } => {
                let source = local_agent(peer)?;
                let mut claimed = source.claim_read(grant)?;
                let src_lens = match &claimed {
                    Claimed::Whole(from) => lens(from),
                    Claimed::Pending(lens, _) => lens.clone(),
                };
                let n = src_lens.len();
                let src_sums: Vec<Option<Sum>> = grant.descs.iter().map(|d| d.sum).collect();
                let (pieces, checks) = paired(&src_lens, &src_sums, &lens(to), dst_sums)?;
                let checks = marked(*verify, &src_lens, &lens(to), kind_of(to), checks)?;
                // Per source descriptor, the first of its pieces, a move each; then the pieces'
                // count.
                let first: Vec<usize> = (0..=n)
                    .map(|d| pieces.partition_point(|p| p.src < d))
                    .collect();
                // Per move, whether it is one of a check's moves past their first: no run ends
                // before it.
                let mut inside = vec![false; pieces.len() + 1];
                for c in checks.iter().filter(|c| c.moves.len() > 1) {
                    inside[c.moves.start + 1..c.moves.end].fill(true);
                }
                // The end of the run of source descriptors from `at` that have landed, cut back
                // to where no check's moves run on.
                let ready = |marked: &[bool], at: usize| {
                    let mut end = at;
                    while end < n && marked[end] {
                        end += 1;
                    }
                    while end > at && inside[first[end]] {
                        end -= 1;
                    }
                    end
                };
                let mut opts = self.opts.clone();
                opts.verify = *verify;
                // Read in order, in runs of whole source descriptors, each run once its
                // descriptors are armed; of a grant not pending, in one run.
                let mut at = 0;
                while at < n {
                    let mut end = n;
                    // Of a pending grant, what lends the run's descriptors, and their spans.
                    // Dropped last of the run's, once nothing of the run holds a span of them.
                    let (lent, spans) = match &mut claimed {
                        Claimed::Whole(from) => {
                            source.take_arms(grant, 0..n)?;
                            (Vec::new(), from.clone())
                        }
                        Claimed::Pending(_, landed) => {
                            let marked = landed.wait_for(|l| {
                                end = ready(l, at);
                                end > at
                            });
                            let marked = async { marked.await.map(drop) };
                            tokio::select! {
                                r = marked => r.map_err(|_| Error::Revoked)?,
                                () = tokio::time::sleep_until(deadline) => {
                                    return Err(Error::Deadline)
                                }
                                () = cancelled(&mut cancel) => return Err(Error::Cancelled),
                            }
                            // A descriptor withdrawn since is waited for again.
                            let Some(lent) = source.take_armed(grant, at..end)? else {
                                continue;
                            };
                            let spans = lent.iter().map(|l| l.span.clone()).collect();
                            (lent, spans)
                        }
                    };
                    let (lo, hi) = (first[at], first[end]);
                    let src = |p: &Piece| Source::Local(spans[p.src - at].part(p.src_at, p.len));
                    let moves = piece_moves(&pieces[lo..hi], src, to)?;
                    let mut run_checks: Vec<SumCheck> = (checks.iter())
                        .filter(|c| lo <= c.moves.start && c.moves.end <= hi)
                        .map(|c| SumCheck {
                            moves: c.moves.start - lo..c.moves.end - lo,
                            ..c.clone()
                        })
                        .collect();
                    // A descriptor the grant has no sum of is checked against the one it was
                    // armed with, where the destination has none of its bytes and the sum is of
                    // the memory they land in; of a deferred request, the arm's sum is the
                    // expected one of a destination descriptor that has none.
                    for (d, l) in (at..end).zip(&lent) {
                        let moves = first[d] - lo..first[d + 1] - lo;
                        let deferred = *verify == Verify::Deferred;
                        let Some(sum) = l.sum.filter(|_| deferred || grant.descs[d].sum.is_none())
                        else {
                            continue;
                        };
                        if deferred {
                            run_checks = with_armed(&run_checks, [(moves, sum)], |_| kind_of(to));
                            continue;
                        }
                        let covered = run_checks.iter().any(|c| c.moves == moves);
                        if !covered && checkable(kind_of(to), &sum) {
                            run_checks.push(SumCheck {
                                desc: d,
                                sum,
                                moves,
                                expected: true,
                            });
                        }
                    }
                    run_checks.sort_by_key(|c| c.moves.start);
                    let route = self.agent.route(moves, run_checks, &opts)?;
                    self.agent
                        .run_route(&route, deadline, progress.clone(), &mut cancel)
                        .await?;
                    // The next run's moves are counted from 0 again.
                    progress.crcs.lock().unwrap().clear();
                    progress.dsums.lock().unwrap().clear();
                    progress.arm_sums.lock().unwrap().clear();
                    at = end;
                }
                self.notify(&source, Vec::new());
                Ok(to.iter().map(Span::len).sum())
            }
            Plan::LocalWrite {
                peer,
                target,
                descs,
                srcs,
            } => {
                let dest = local_agent(peer)?;
                let (into, dst_sums) = dest.claim_write(target)?;
                let from = srcs.iter().cloned().map(Source::Local).collect();
                let wrote = async {
                    let (moves, checks) = pair(from, &sums_of(descs), into, &dst_sums)?;
                    let mut opts = self.opts.clone();
                    opts.verify = Verify::Sums;
                    let route = self.agent.route(moves, checks, &opts)?;
                    (self.agent)
                        .run_route(&route, deadline, progress, &mut cancel)
                        .await
                };
                if let Err(e) = wrote.await {
                    dest.refund_write(target);
                    return Err(e);
                }
                self.notify(&dest, verified_descs(&dst_sums, |_| true));
                Ok(srcs.iter().map(Span::len).sum())
            }
            Plan::Copies(c) => {
                let io = copies.expect("a read of copies is posted with its state");
                (self.agent)
                    .run_copies(c, deadline, progress, &mut cancel, io)
                    .await
            }
            Plan::Transform(x) => {
                let agent = &self.agent;
                agent
                    .run_transform(x, deadline, progress, &mut cancel)
                    .await?;
                Ok(x.bytes())
            }
        }
    }

    /// Hands the request's notification to `peer`, an agent of this process, with the descriptors
    /// of its write grant that landed checked, if the request wrote into one.
    fn notify(&self, peer: &Inner, verified: Vec<usize>) {
        if let Some(bytes) = &self.opts.notify {
            peer.push_notif(Notif {
                peer: self.agent.name.clone(),
                bytes: bytes.clone(),
                verified,
            });
        }
    }
}

/// How long a writer waits for a peer to end a write it stopped.
const PEER_GRACE: Duration = Duration::from_secs(10);

/// A posted request.
#[derive(Clone)]
pub struct Posted {
    ended: watch::Receiver<Option<Result<Report>>>,
    cancel: Arc<watch::Sender<bool>>,
    progress: Arc<Progress>,
    /// Of a read of copies: what its caller watches, fails and adds sources through.
    copies: Option<copies::CopiesCaller>,
}

impl Posted {
    pub fn status(&self) -> Status {
        match &*self.ended.borrow() {
            None => {
                let (descs_done, bytes_done) = self.progress.get();
                Status::InProgress {
                    descs_done,
                    bytes_done,
                }
            }
            Some(Ok(r)) => Status::Done(r.clone()),
            Some(Err(e)) => Status::Failed(e.clone()),
        }
    }

    /// Resolves once every byte has landed and checked, or the request has failed: then nothing
    /// of the request writes any destination any more.
    pub async fn done(&self) -> Result<Report> {
        let mut ended = self.ended.clone();
        let got = ended
            .wait_for(Option::is_some)
            .await
            .expect("a request's task ends it before it goes");
        got.clone().expect("waited for")
    }

    /// Ends the request soon as `Cancelled`, unless it ends first.
    pub fn cancel(&self) {
        self.cancel.send_replace(true);
    }

    /// Of a read of copies ([`Side::Copies`]): how far it has got, or once it has ended, however
    /// it ended, what it did. `None` for other requests.
    pub fn copies(&self) -> Option<CopiesState> {
        self.copies.as_ref().map(|c| c.state.borrow().clone())
    }

    /// Of a read of copies: its state as it changes, such as each descriptor's landing. `None`
    /// for other requests.
    pub fn copies_watch(&self) -> Option<CopiesWatch> {
        self.copies.as_ref().map(|c| CopiesWatch(c.state.clone()))
    }

    /// Of a read of copies: fails its source `source` (by its index in the request's order) for
    /// `why`, as a source that stalls is failed, unless it has failed or the request has ended:
    /// its reads in flight, at every part, are stopped, each of its descriptors is pending again
    /// once its read has ended, to be read from the other sources, and its report's `failed` is
    /// `why`. A caller that learns a source has gone (its process died) fails it at once, rather
    /// than at its stall bound ([`ReqOpts::source_stall`]). If it was the last live source, the
    /// request fails as when every source has failed. `Invalid` for another request, or a source
    /// it does not have.
    pub fn fail_source(&self, source: usize, why: &str) -> Result<()> {
        let Some(copies) = &self.copies else {
            return Err(Error::Invalid(
                "a source is failed in a read of copies".into(),
            ));
        };
        let sources = copies.adds.sources();
        if source >= sources {
            return Err(Error::Invalid(format!(
                "source {source} of a read of {sources} copies"
            )));
        }
        // Refused once the request has ended, which fails no source then.
        let _ = copies.fail.send((source, why.to_string()));
        Ok(())
    }
}

/// The first frame each way of a control connection: its sender's wire version, 0 of a frame
/// that carries none.
#[derive(Serialize, Deserialize)]
struct Hello {
    #[serde(default)]
    wire: u32,
}

/// The control messages between agents.
#[derive(Serialize, Deserialize)]
enum Ctl {
    Write(Box<WriteMsg>),
    Notify { from: String, bytes: Vec<u8> },
}

/// A write: read `source`, of the sender's, into `target`, of the receiver's.
#[derive(Serialize, Deserialize)]
struct WriteMsg {
    target: Grant,
    source: Grant,
    from: Peer,
    notify: Option<Vec<u8>>,
    timeout_s: f64,
}

/// An error as a peer answers it.
#[derive(Serialize, Deserialize)]
enum WireError {
    Invalid(String),
    Busy,
    Revoked,
    Deadline,
    Cancelled,
    Integrity {
        desc: usize,
        expected: Sum,
        got: Sum,
    },
    Failed(String),
}

impl From<&Error> for WireError {
    fn from(e: &Error) -> Self {
        match e {
            Error::Invalid(m) => Self::Invalid(m.clone()),
            Error::Busy(_) => Self::Busy,
            Error::Revoked => Self::Revoked,
            Error::Deadline => Self::Deadline,
            Error::Cancelled => Self::Cancelled,
            &Error::Integrity {
                desc,
                expected,
                got,
            } => Self::Integrity {
                desc,
                expected,
                got,
            },
            e => Self::Failed(e.to_string()),
        }
    }
}

impl From<WireError> for Error {
    fn from(e: WireError) -> Self {
        match e {
            WireError::Invalid(m) => Self::Invalid(m),
            WireError::Busy => Self::Busy(TOO_MANY_POSTED.into()),
            WireError::Revoked => Self::Revoked,
            WireError::Deadline => Self::Deadline,
            WireError::Cancelled => Self::Cancelled,
            WireError::Integrity {
                desc,
                expected,
                got,
            } => Self::Integrity {
                desc,
                expected,
                got,
            },
            WireError::Failed(m) => Self::PeerFailed(m),
        }
    }
}

/// The largest control message an agent reads.
const MAX_CTL_BYTES: u32 = 64 << 20;

async fn send_frame(conn: &mut TcpStream, body: &[u8]) -> std::io::Result<()> {
    conn.write_all(&(body.len() as u32).to_le_bytes()).await?;
    conn.write_all(body).await
}

async fn read_frame(conn: &mut TcpStream) -> std::io::Result<Vec<u8>> {
    let mut len = [0u8; 4];
    conn.read_exact(&mut len).await?;
    let len = u32::from_le_bytes(len);
    if len > MAX_CTL_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("a control message of {len} bytes"),
        ));
    }
    let mut body = vec![0u8; len as usize];
    conn.read_exact(&mut body).await?;
    Ok(body)
}

/// The hello of this library's wire version.
fn hello() -> Vec<u8> {
    serde_json::to_vec(&Hello { wire: WIRE_VERSION }).expect("a hello encodes")
}

/// Sends `msg` to the agent at control address `addr` and returns its answer; refuses an agent
/// of another wire version.
async fn call(addr: &str, msg: &Ctl) -> Result<()> {
    let failed = |e: std::io::Error| Error::PeerFailed(format!("{addr}: {e}"));
    let mut conn = TcpStream::connect(addr).await.map_err(failed)?;
    let body = serde_json::to_vec(msg).expect("a control message encodes");
    // The message goes without waiting for the agent's hello, which costs no round trip: an
    // agent of another version answers its own hello and closes the connection unread.
    send_frame(&mut conn, &hello()).await.map_err(failed)?;
    send_frame(&mut conn, &body).await.map_err(failed)?;
    let theirs = read_frame(&mut conn).await.map_err(failed)?;
    let theirs: Hello = serde_json::from_slice(&theirs)
        .map_err(|e| Error::PeerFailed(format!("{addr}: a hello: {e}")))?;
    check_wire(theirs.wire, addr)?;
    let answer = read_frame(&mut conn).await.map_err(failed)?;
    let answer: std::result::Result<(), WireError> = serde_json::from_slice(&answer)
        .map_err(|e| Error::PeerFailed(format!("{addr}: an answer: {e}")))?;
    answer.map_err(Error::from)
}

/// Answers the control messages of peers until the agent is gone.
async fn serve_ctl(listener: TcpListener, agent: Weak<Inner>) {
    while let Ok((mut conn, _)) = listener.accept().await {
        let agent = agent.clone();
        tokio::spawn(async move {
            let Ok(theirs) = read_frame(&mut conn).await else {
                return;
            };
            // Answered either way, so that a peer of another version learns this agent's.
            if send_frame(&mut conn, &hello()).await.is_err() {
                return;
            }
            let theirs = serde_json::from_slice::<Hello>(&theirs).map_or(0, |h| h.wire);
            if theirs != WIRE_VERSION {
                close_after_peer(conn).await;
                return;
            }
            let Ok(body) = read_frame(&mut conn).await else {
                return;
            };
            let Some(agent) = agent.upgrade() else {
                return;
            };
            let answer = match serde_json::from_slice::<Ctl>(&body) {
                Ok(Ctl::Notify { from, bytes }) => {
                    agent.push_notif(Notif {
                        peer: from,
                        bytes,
                        verified: Vec::new(),
                    });
                    Ok(())
                }
                Ok(Ctl::Write(w)) => {
                    let WriteMsg {
                        target,
                        source,
                        from,
                        notify,
                        timeout_s,
                    } = *w;
                    let deadline = Instant::now() + Duration::from_secs_f64(timeout_s.max(0.0));
                    agent
                        .take_write(target, source, from, notify, deadline)
                        .await
                }
                Err(e) => Err(Error::Invalid(format!("a control message: {e}"))),
            };
            let answer: std::result::Result<(), WireError> =
                answer.map_err(|e| WireError::from(&e));
            let body = serde_json::to_vec(&answer).expect("an answer encodes");
            let _ = send_frame(&mut conn, &body).await;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{NullBackend, RegionInfo};
    use crate::tcp::MIN_STRIPE_BYTES;

    pub(super) const T: Duration = Duration::from_secs(30);
    const HOST: Pair = Pair::Local(MemKind::Host, MemKind::Host);

    pub(super) fn pattern(n: usize, seed: u64) -> Vec<u8> {
        let mut rng = fastrand::Rng::with_seed(seed);
        (0..n).map(|_| rng.u8(..)).collect()
    }

    pub(super) fn listening(name: &str) -> Agent {
        let cfg = AgentConfig {
            listen: Some("127.0.0.1:0".into()),
            ..AgentConfig::default()
        };
        Agent::new(name, cfg).unwrap()
    }

    /// `region`'s bytes, read while no request writes them.
    pub(super) fn bytes_of(region: &Region) -> Vec<u8> {
        let mem = &region.0.mem;
        // SAFETY: the region's memory, which no request writes meanwhile.
        unsafe { std::slice::from_raw_parts(mem.addr as *const u8, mem.len as usize) }.to_vec()
    }

    /// `region` in descriptors of `piece` bytes, the last one shorter; with each one's CRC-32C if
    /// `crcs`.
    fn cut(region: &Region, piece: u64, crcs: bool) -> DescList {
        let bytes = if crcs { bytes_of(region) } else { Vec::new() };
        let descs = (0..region.len())
            .step_by(piece as usize)
            .map(|at| {
                let len = piece.min(region.len() - at);
                let part = || &bytes[at as usize..(at + len) as usize];
                let sum = crcs.then(|| Sum::Crc32c(crc32c::crc32c(part())));
                Desc {
                    sum,
                    ..region.desc(at, len)
                }
            })
            .collect();
        DescList(descs)
    }

    /// `of`'s peer `at`; one of another process's, which `of` reaches over tcp, if `tcp`.
    pub(super) fn peer_of(of: &Agent, at: &Agent, tcp: bool) -> Peer {
        let mut peer = of.load_remote(&at.local_meta()).unwrap();
        if tcp {
            peer.process = !process();
        }
        peer
    }

    fn notifying(bytes: &[u8]) -> ReqOpts {
        let mut opts = ReqOpts::new(T);
        opts.notify = Some(bytes.to_vec());
        opts
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_of_a_peers_grant_lands_its_bytes_checked_and_tells_the_peer() {
        for tcp in [false, true] {
            a_read_of_a_peers_grant_lands_its_bytes_checked_and_tells_the_peer_by(tcp).await;
        }
    }

    /// Over tcp, or within the process.
    async fn a_read_of_a_peers_grant_lands_its_bytes_checked_and_tells_the_peer_by(tcp: bool) {
        let (src, dst) = (listening("src"), listening("dst"));
        let n = 3 * MIN_STRIPE_BYTES + 5;
        let want = pattern(n, 1);
        let from = src.register_vec(want.clone());
        let grant = src.expose(&cut(&from, 1 << 20, true), ExposeOpts::read(T));
        let peer = peer_of(&dst, &src, tcp);
        let into = dst.register_vec(vec![0; n]);
        let read = Side::Remote(peer, grant.unwrap());
        let req = dst.request(
            read,
            Side::Local(cut(&into, 1 << 20, false)),
            notifying(b"landed"),
        );
        let report = req.unwrap().post().unwrap().done().await.unwrap();
        assert_eq!(report.bytes, n as u64);
        assert!(bytes_of(&into) == want);
        let told = Notif {
            peer: "dst".into(),
            bytes: b"landed".to_vec(),
            verified: Vec::new(),
        };
        assert_eq!(src.notifications().try_recv(), Some(told));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_write_into_a_peers_grant_lands_there_checked_and_tells_the_peer() {
        for tcp in [false, true] {
            a_write_into_a_peers_grant_lands_there_checked_and_tells_the_peer_by(tcp).await;
        }
    }

    /// Over tcp, or within the process.
    async fn a_write_into_a_peers_grant_lands_there_checked_and_tells_the_peer_by(tcp: bool) {
        let (from, to) = (listening("from"), listening("to"));
        let n = 2 * MIN_STRIPE_BYTES + 3;
        let want = pattern(n, 2);
        let src = from.register_vec(want.clone());
        let dst = to.register_vec(vec![0; n]);
        let grant = to.expose(&cut(&dst, 1 << 20, false), ExposeOpts::write(T));
        let peer = peer_of(&from, &to, tcp);
        let write = Side::Remote(peer, grant.unwrap());
        let req = from.request(
            Side::Local(cut(&src, 1 << 20, true)),
            write,
            notifying(b"w"),
        );
        let req = req.unwrap();
        let report = req.post().unwrap().done().await.unwrap();
        assert_eq!(report.bytes, n as u64);
        assert!(bytes_of(&dst) == want);
        let told = Notif {
            peer: "from".into(),
            bytes: b"w".to_vec(),
            verified: Vec::new(),
        };
        assert_eq!(to.notifications().try_recv(), Some(told));
        // The grant allowed one write.
        let again = req.post().unwrap().done().await;
        assert!(matches!(again, Err(Error::Revoked)), "{again:?}");
    }

    /// `region`, which will hold `bytes`, in descriptors of `piece` bytes, each with `bytes`'
    /// CRC-32C if `summed(index)`.
    fn expecting(
        region: &Region,
        bytes: &[u8],
        piece: usize,
        summed: impl Fn(usize) -> bool,
    ) -> DescList {
        let chunks = bytes.chunks(piece).enumerate();
        let descs = chunks.map(|(i, c)| Desc {
            sum: summed(i).then(|| Sum::Crc32c(crc32c::crc32c(c))),
            ..region.desc((i * piece) as u64, c.len() as u64)
        });
        DescList(descs.collect())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_write_is_checked_against_the_sums_of_the_grant_it_writes_into() {
        for tcp in [false, true] {
            a_write_is_checked_against_the_sums_of_the_grant_it_writes_into_by(tcp).await;
        }
    }

    /// Over tcp, or within the process.
    async fn a_write_is_checked_against_the_sums_of_the_grant_it_writes_into_by(tcp: bool) {
        let (from, to) = (listening("from"), listening("to"));
        let (piece, n) = (1 << 18, 8 << 18);
        let want = pattern(n, 5);
        let mut bad = want.clone();
        bad[piece * 5 + 3] ^= 0xff;
        let peer = peer_of(&from, &to, tcp);
        // The writer's sums describe what it holds, so only the grant's can tell `bad` is wrong.
        let write = |held: &[u8], expect: &dyn Fn(usize) -> bool| {
            let src = from.register_vec(held.to_vec());
            let dst = to.register_vec(vec![0; n]);
            let target = expecting(&dst, &want, piece, expect);
            let grant = to.expose(&target, ExposeOpts::write(T)).unwrap();
            let req = from.request(
                Side::Local(expecting(&src, held, piece, |_| true)),
                Side::Remote(peer.clone(), grant),
                notifying(b"w"),
            );
            (req.unwrap(), dst)
        };
        let all: Vec<usize> = (0..8).collect();

        let (req, dst) = write(&want, &|_| true);
        req.post().unwrap().done().await.unwrap();
        assert!(bytes_of(&dst) == want);
        let told = to.notifications().try_recv().unwrap();
        assert_eq!(told.verified, all);

        // A chunk of the grant that is checked and lands wrong fails the whole write, which
        // notifies nothing, though the chunks before and after it landed.
        let (req, _dst) = write(&bad, &|_| true);
        let got = req.post().unwrap().done().await;
        assert!(
            matches!(got, Err(Error::Integrity { desc: 5, .. })),
            "{got:?}"
        );
        assert_eq!(to.notifications().try_recv(), None);

        // Only the descriptors of the grant that have a sum are checked, and reported.
        let (req, dst) = write(&bad, &|i| i % 2 == 0);
        req.post().unwrap().done().await.unwrap();
        assert!(bytes_of(&dst) == bad);
        let told = to.notifications().try_recv().unwrap();
        assert_eq!(told.verified, [0, 2, 4, 6]);
        let (req, _dst) = write(&bad, &|i| i % 2 == 1);
        let got = req.post().unwrap().done().await;
        assert!(
            matches!(got, Err(Error::Integrity { desc: 5, .. })),
            "{got:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_consumed_revoked_or_dropped_grant_is_refused() {
        for tcp in [false, true] {
            a_consumed_revoked_or_dropped_grant_is_refused_by(tcp).await;
        }
    }

    /// Over tcp, or within the process.
    async fn a_consumed_revoked_or_dropped_grant_is_refused_by(tcp: bool) {
        let (src, dst) = (listening("src"), listening("dst"));
        let from = src.register_vec(pattern(4096, 3));
        let peer = peer_of(&dst, &src, tcp);
        let into = dst.register_vec(vec![0; 4096]);
        let read = |g: Grant| {
            let side = Side::Remote(peer.clone(), g);
            dst.request(side, Side::Local(into.descs()), ReqOpts::new(T))
                .unwrap()
        };
        let refused = |r: Result<Report>| assert!(matches!(r, Err(Error::Revoked)), "{r:?}");
        let once = src.expose(&from.descs(), ExposeOpts::read(T)).unwrap();
        let req = read(once.clone());
        req.post().unwrap().done().await.unwrap();
        refused(req.post().unwrap().done().await);
        assert!(!src.revoke(&once), "a consumed grant has ended");
        let mut twice = ExposeOpts::read(T);
        twice.uses = 2;
        let req = read(src.expose(&from.descs(), twice).unwrap());
        for _ in 0..2 {
            req.post().unwrap().done().await.unwrap();
        }
        refused(req.post().unwrap().done().await);
        let revoked = src.expose(&from.descs(), ExposeOpts::read(T)).unwrap();
        assert!(src.revoke(&revoked));
        assert!(!src.revoke(&revoked));
        refused(read(revoked).post().unwrap().done().await);
        // Dropping a region revokes its grants.
        let other = src.register_vec(pattern(4096, 4));
        let gone = src.expose(&other.descs(), ExposeOpts::read(T)).unwrap();
        drop(other);
        refused(read(gone).post().unwrap().done().await);
        // A grant past its deadline.
        let short = src.expose(&from.descs(), ExposeOpts::read(Duration::from_millis(20)));
        tokio::time::sleep(Duration::from_millis(50)).await;
        refused(read(short.unwrap()).post().unwrap().done().await);
    }

    /// Writes `bytes` into `region` at `at`, where no request moves meanwhile.
    pub(super) fn write_at(region: &Region, at: u64, bytes: &[u8]) {
        let mem = &region.0.mem;
        assert!(at + bytes.len() as u64 <= mem.len);
        let addr = (mem.addr + at as usize) as *mut u8;
        // SAFETY: inside the region's memory, which no request moves meanwhile.
        unsafe { std::slice::from_raw_parts_mut(addr, bytes.len()) }.copy_from_slice(bytes);
    }

    pub(super) fn pending(timeout: Duration) -> ExposeOpts {
        let mut opts = ExposeOpts::read(timeout);
        opts.pending = true;
        opts
    }

    /// Waits until `posted` has landed `n` descriptors, or has ended.
    pub(super) async fn landing(posted: &Posted, n: usize) {
        let deadline = Instant::now() + T;
        while matches!(posted.status(), Status::InProgress { descs_done, .. } if descs_done < n) {
            assert!(Instant::now() < deadline, "{:?}", posted.status());
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// The sources a pending grant is read from, and whether over tcp: a listening agent, over
    /// tcp and within the process, and an agent that listens on nothing, within the process.
    fn pending_sources() -> [(Agent, bool); 3] {
        let quiet = Agent::new("src", AgentConfig::default()).unwrap();
        [
            (listening("src"), true),
            (listening("src"), false),
            (quiet, false),
        ]
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pending_grant_is_read_descriptor_by_descriptor_as_each_is_marked_landed() {
        for (src, tcp) in pending_sources() {
            a_pending_grant_is_read_descriptor_by_descriptor_as_each_is_marked_landed_by(src, tcp)
                .await;
        }
    }

    /// Over tcp, or within the process.
    async fn a_pending_grant_is_read_descriptor_by_descriptor_as_each_is_marked_landed_by(
        src: Agent,
        tcp: bool,
    ) {
        const K: usize = 4096;
        let dst = listening("dst");
        let want = pattern(3 * K, 40);
        // The source's bytes have not landed yet; their sums are known.
        let from = src.register_vec(vec![0; 3 * K]);
        let descs = (0..3).map(|d| Desc {
            sum: Some(Sum::Crc32c(crc32c::crc32c(&want[d * K..(d + 1) * K]))),
            ..from.desc((d * K) as u64, K as u64)
        });
        let grant = src.expose(&DescList(descs.collect()), pending(T)).unwrap();
        let peer = peer_of(&dst, &src, tcp);
        let into = dst.register_vec(vec![0; 3 * K]);
        let read = Side::Remote(peer, grant.clone());
        let req = dst.request(read, Side::Local(into.descs()), ReqOpts::new(T));
        let posted = req.unwrap().post().unwrap();
        for d in 0..3 {
            // Nothing past the descriptors marked is read.
            tokio::time::sleep(Duration::from_millis(30)).await;
            let status = posted.status();
            assert!(
                matches!(status, Status::InProgress { descs_done, .. } if descs_done == d),
                "{status:?}"
            );
            write_at(&from, (d * K) as u64, &want[d * K..(d + 1) * K]);
            src.landed(&grant, &[d]).unwrap();
            landing(&posted, d + 1).await;
        }
        let report = posted.done().await.unwrap();
        assert_eq!(report.bytes, 3 * K as u64);
        assert!(bytes_of(&into) == want);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_revoked_pending_grants_reader_ends_without_the_descriptors_not_marked_landed() {
        for (src, tcp) in pending_sources() {
            a_revoked_pending_grants_reader_ends_without_the_descriptors_not_marked_landed_by(
                src, tcp,
            )
            .await;
        }
    }

    /// Over tcp, where a read of an arm never made waits for it until its deadline unless it asks
    /// once the arm is disarmed, or within the process, where it is refused.
    async fn a_revoked_pending_grants_reader_ends_without_the_descriptors_not_marked_landed_by(
        src: Agent,
        tcp: bool,
    ) {
        const K: usize = 4096;
        let dst = listening("dst");
        // Bytes in the source whose second descriptor its holder never marks landed.
        let from = src.register_vec(pattern(2 * K, 41));
        let descs = DescList(vec![from.desc(0, K as u64), from.desc(K as u64, K as u64)]);
        let grant = src.expose(&descs, pending(T)).unwrap();
        let peer = peer_of(&dst, &src, tcp);
        let into = dst.register_vec(vec![0; 2 * K]);
        let read = Side::Remote(peer, grant.clone());
        let opts = ReqOpts::new(Duration::from_millis(500));
        let posted = dst.request(read, Side::Local(into.descs()), opts);
        let posted = posted.unwrap().post().unwrap();
        src.landed(&grant, &[0]).unwrap();
        landing(&posted, 1).await;
        assert!(src.revoke(&grant));
        let got = posted.done().await;
        if tcp {
            assert!(
                matches!(got, Err(Error::Deadline | Error::Revoked)),
                "{got:?}"
            );
        } else {
            assert!(matches!(got, Err(Error::Revoked)), "{got:?}");
        }
        let (read, source) = (bytes_of(&into), bytes_of(&from));
        assert!(read[..K] == source[..K]);
        assert!(
            read[K..].iter().all(|&b| b == 0),
            "an unmarked byte was read"
        );
        let late = src.landed(&grant, &[1]);
        assert!(matches!(late, Err(Error::Revoked)), "{late:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_cancelled_or_late_tcp_read_ends_once_its_pulls_stopped_and_nothing_lands_after() {
        const K: usize = 4096;
        let (src, dst) = (listening("src"), listening("dst"));
        for late in [false, true] {
            // Three descriptors, the first marked landed at once, the others only once the
            // read has ended.
            let from = src.register_vec(pattern(3 * K, 42));
            let descs = (0..3).map(|d| from.desc((d * K) as u64, K as u64));
            let grant = src.expose(&DescList(descs.collect()), pending(T)).unwrap();
            let into = dst.register_vec(vec![0; 3 * K]);
            let read = Side::Remote(peer_of(&dst, &src, true), grant.clone());
            let timeout = if late { Duration::from_millis(300) } else { T };
            let req = dst.request(read, Side::Local(into.descs()), ReqOpts::new(timeout));
            let posted = req.unwrap().post().unwrap();
            src.landed(&grant, &[0]).unwrap();
            landing(&posted, 1).await;
            if !late {
                posted.cancel();
            }
            let got = posted.done().await;
            if late {
                assert!(matches!(got, Err(Error::Deadline)), "{got:?}");
            } else {
                assert!(matches!(got, Err(Error::Cancelled)), "{got:?}");
            }
            // Every pull has stopped: the descriptors armed now are read by none.
            src.landed(&grant, &[1, 2]).unwrap();
            tokio::time::sleep(Duration::from_millis(100)).await;
            let read = bytes_of(&into);
            assert!(read[..K] == bytes_of(&from)[..K]);
            assert!(
                read[K..].iter().all(|&b| b == 0),
                "a byte landed after the read ended"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn landed_and_a_pending_expose_refuse_what_is_not_a_pending_read_of_host_memory() {
        let (a, b) = (listening("a"), listening("b"));
        let r = a.register_vec(vec![0; 4096]);
        let invalid = |got: Result<()>, what: &str| {
            assert!(
                matches!(&got, Err(Error::Invalid(m)) if m.contains(what)),
                "{got:?}"
            );
        };
        let g = a.expose(&r.descs(), pending(T)).unwrap();
        invalid(b.landed(&g, &[0]), "a grant of a, not of b");
        invalid(a.landed(&g, &[0, 1]), "descriptor 1 of a grant of 1");
        a.landed(&g, &[0]).unwrap();
        a.landed(&g, &[0, 0]).unwrap();
        let plain = a.expose(&r.descs(), ExposeOpts::read(T)).unwrap();
        invalid(a.landed(&plain, &[0]), "not a pending read grant");
        let mut write = ExposeOpts::write(T);
        write.pending = true;
        invalid(a.expose(&r.descs(), write).map(drop), "a pending grant");
        let (d, hbm) = with_device("d", 4096);
        invalid(
            d.expose(&hbm.descs(), pending(T)).map(drop),
            "a pending grant",
        );
        // A grant that has ended: revoked, or past its deadline.
        let revoked = a.expose(&r.descs(), pending(T)).unwrap();
        assert!(a.revoke(&revoked));
        let got = a.landed(&revoked, &[0]);
        assert!(matches!(got, Err(Error::Revoked)), "{got:?}");
        let short = a.expose(&r.descs(), pending(Duration::from_millis(20)));
        tokio::time::sleep(Duration::from_millis(50)).await;
        let got = a.landed(&short.unwrap(), &[0]);
        assert!(matches!(got, Err(Error::Revoked)), "{got:?}");
    }

    /// The handles of `region`'s memory: the region's own and those of the spans of it kept.
    fn holders(region: &Region) -> usize {
        Arc::strong_count(&region.0.mem)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_grant_bound_as_each_descriptor_lands_is_read_through_one_slot_each_lands_in_turn() {
        for (src, tcp) in pending_sources() {
            a_grant_bound_as_each_descriptor_lands_is_read_through_one_slot_each_lands_in_turn_by(
                src, tcp,
            )
            .await;
        }
    }

    /// Over tcp, or within the process.
    async fn a_grant_bound_as_each_descriptor_lands_is_read_through_one_slot_each_lands_in_turn_by(
        src: Agent,
        tcp: bool,
    ) {
        const K: usize = 4096;
        let dst = listening("dst");
        let want = pattern(3 * K, 42);
        let part = |d: usize| &want[d * K..(d + 1) * K];
        let sizes: Vec<(u64, Option<Sum>)> = (0..3)
            .map(|d| (K as u64, Some(Sum::Crc32c(crc32c::crc32c(part(d))))))
            .collect();
        let grant = src.expose_pending(&sizes, ExposeOpts::read(T)).unwrap();
        let slot = src.register_vec(vec![0; K]);
        let held = holders(&slot);
        let into = dst.register_vec(vec![0; 3 * K]);
        let read = Side::Remote(peer_of(&dst, &src, tcp), grant.clone());
        let req = dst.request(read, Side::Local(into.descs()), ReqOpts::new(T));
        let posted = req.unwrap().post().unwrap();
        for d in 0..3 {
            // Nothing past the descriptors landed is read.
            tokio::time::sleep(Duration::from_millis(30)).await;
            let status = posted.status();
            assert!(
                matches!(status, Status::InProgress { descs_done, .. } if descs_done == d),
                "{status:?}"
            );
            write_at(&slot, 0, part(d));
            src.land(&grant, d, &slot.desc(0, K as u64)).unwrap();
            landing(&posted, d + 1).await;
            // Read and taken back, the slot is the source's again for the next descriptor.
            src.withdraw(&grant, &[d]).await.unwrap();
            assert_eq!(holders(&slot), held);
        }
        let report = posted.done().await.unwrap();
        assert_eq!(report.bytes, 3 * K as u64);
        assert!(bytes_of(&into) == want);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_withdrawn_descriptor_is_read_from_where_it_is_armed_next() {
        for (src, tcp) in pending_sources() {
            a_withdrawn_descriptor_is_read_from_where_it_is_armed_next_by(src, tcp).await;
        }
    }

    /// Over tcp, or within the process.
    async fn a_withdrawn_descriptor_is_read_from_where_it_is_armed_next_by(src: Agent, tcp: bool) {
        const K: usize = 4096;
        let dst = listening("dst");
        let want = pattern(K, 43);
        let into = dst.register_vec(vec![0; K]);
        let read = |g: &Grant| {
            let side = Side::Remote(peer_of(&dst, &src, tcp), g.clone());
            let req = dst.request(side, Side::Local(into.descs()), ReqOpts::new(T));
            req.unwrap().post().unwrap()
        };
        // Landed at memory of other bytes and taken back before any read, then landed elsewhere.
        let grant = src.expose_pending(&[(K as u64, None)], ExposeOpts::read(T));
        let grant = grant.unwrap();
        let (stale, fresh) = (
            src.register_vec(pattern(K, 44)),
            src.register_vec(want.clone()),
        );
        src.land(&grant, 0, &stale.desc(0, K as u64)).unwrap();
        src.withdraw(&grant, &[0]).await.unwrap();
        src.land(&grant, 0, &fresh.desc(0, K as u64)).unwrap();
        read(&grant).done().await.unwrap();
        assert!(bytes_of(&into) == want);
        // A descriptor of a grant of `pending` withdrawn is waited for until marked again.
        write_at(&into, 0, &[0; K]);
        let from = src.register_vec(pattern(K, 45));
        let marked = src.expose(&from.descs(), pending(T)).unwrap();
        src.landed(&marked, &[0]).unwrap();
        src.withdraw(&marked, &[0]).await.unwrap();
        let posted = read(&marked);
        tokio::time::sleep(Duration::from_millis(30)).await;
        let status = posted.status();
        assert!(
            matches!(status, Status::InProgress { descs_done: 0, .. }),
            "{status:?}"
        );
        write_at(&from, 0, &want);
        src.landed(&marked, &[0]).unwrap();
        posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn withdraw_and_the_end_of_a_grant_let_go_of_the_memory_its_descriptors_landed_at() {
        for (src, tcp) in pending_sources() {
            withdraw_and_the_end_of_a_grant_let_go_of_the_memory_its_descriptors_landed_at_by(
                src, tcp,
            )
            .await;
        }
    }

    /// Over tcp, or within the process.
    async fn withdraw_and_the_end_of_a_grant_let_go_of_the_memory_its_descriptors_landed_at_by(
        src: Agent,
        tcp: bool,
    ) {
        const K: usize = 4096;
        let dst = listening("dst");
        let want = pattern(2 * K, 46);
        let slots = [
            src.register_vec(want[..K].to_vec()),
            src.register_vec(want[K..].to_vec()),
        ];
        let held = holders(&slots[0]);
        let sizes = [(K as u64, None); 2];
        let land = |g: &Grant, d: usize| src.land(g, d, &slots[d].desc(0, K as u64)).unwrap();
        // Withdrawn before any read: neither the grant nor the data server keeps the slot.
        let grant = src.expose_pending(&sizes, ExposeOpts::read(T)).unwrap();
        land(&grant, 1);
        assert!(holders(&slots[1]) > held);
        src.withdraw(&grant, &[1]).await.unwrap();
        assert_eq!(holders(&slots[1]), held);
        let into = dst.register_vec(vec![0; 2 * K]);
        let read = Side::Remote(peer_of(&dst, &src, tcp), grant.clone());
        let req = dst.request(read, Side::Local(into.descs()), ReqOpts::new(T));
        let posted = req.unwrap().post().unwrap();
        if !tcp {
            // A reader in the process waiting for descriptor 0 keeps nothing of descriptor 1.
            land(&grant, 1);
            tokio::time::sleep(Duration::from_millis(30)).await;
            src.withdraw(&grant, &[1]).await.unwrap();
            assert_eq!(holders(&slots[1]), held);
        }
        land(&grant, 0);
        land(&grant, 1);
        posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        // Read, the descriptors are taken back as those not read are.
        src.withdraw(&grant, &[0, 1]).await.unwrap();
        assert_eq!((holders(&slots[0]), holders(&slots[1])), (held, held));
        // So does a revoke, and the grant's deadline.
        for timeout in [T, Duration::from_millis(50)] {
            let g = src
                .expose_pending(&sizes, ExposeOpts::read(timeout))
                .unwrap();
            land(&g, 0);
            assert!(holders(&slots[0]) > held);
            if timeout == T {
                assert!(src.revoke(&g));
            } else {
                tokio::time::sleep(Duration::from_millis(200)).await;
                assert!(!src.revoke(&g), "the grant ended at its deadline");
            }
            assert_eq!(holders(&slots[0]), held);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn withdraw_cuts_off_a_tcp_read_streaming_the_descriptor_and_resolves_once_it_stops() {
        // One stream, so that the descriptor is one stripe, more than the link's buffers hold.
        const N: usize = 64 << 20;
        let src = listening("src");
        let cfg = AgentConfig {
            listen: Some("127.0.0.1:0".into()),
            tcp_streams: Some(1),
            ..AgentConfig::default()
        };
        let dst = Agent::new("dst", cfg).unwrap();
        let want = pattern(N, 47);
        let slot = src.register_vec(want.clone());
        let held = holders(&slot);
        let grant = src.expose_pending(&[(N as u64, None)], ExposeOpts::read(T));
        let grant = grant.unwrap();
        src.land(&grant, 0, &slot.desc(0, N as u64)).unwrap();
        let link = Link::to(&src, Flow::Stall).await;
        let into = dst.register_vec(vec![0; N]);
        let read = |peer: Peer| {
            let side = Side::Remote(peer, grant.clone());
            let req = dst.request(side, Side::Local(into.descs()), ReqOpts::new(T));
            req.unwrap().post().unwrap()
        };
        let posted = read(link.peer(&dst, &src));
        // The server is sending the stripe, which the link holds.
        link.holding(1).await;
        let withdrawn = tokio::time::timeout(Duration::from_secs(5), src.withdraw(&grant, &[0]));
        withdrawn
            .await
            .expect("withdraw waits on no reader")
            .unwrap();
        assert_eq!(holders(&slot), held);
        link.set(Flow::Open);
        let got = posted.done().await;
        assert!(matches!(got, Err(Error::PeerFailed(_))), "{got:?}");
        // Begun, the descriptor is refused until it is armed again.
        let got = read(peer_of(&dst, &src, true)).done().await;
        assert!(matches!(got, Err(Error::Revoked)), "{got:?}");
        src.land(&grant, 0, &slot.desc(0, N as u64)).unwrap();
        read(peer_of(&dst, &src, true)).done().await.unwrap();
        assert!(bytes_of(&into) == want);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn withdraw_waits_for_a_read_in_the_process_copying_the_descriptor() {
        const K: usize = 4096;
        let src = listening("src");
        let slot = src.alloc_pinned(K as u64, K as u64, None, None).unwrap();
        let want = pattern(K, 48);
        write_at(&slot, 0, &want);
        let held = holders(&slot);
        let grant = src.expose_pending(&[(K as u64, None)], ExposeOpts::read(T));
        let grant = grant.unwrap();
        src.land(&grant, 0, &slot.desc(0, K as u64)).unwrap();
        // The reader's copy into device memory is held until the gate opens.
        let dst = small("dst");
        let gated = Arc::new(Gated::new());
        dst.add_backend(gated.clone());
        let mem = Box::new(DeviceMem(Mutex::new(vec![0; K])));
        let hbm = dst.register_device(K as u64, 0, None, mem);
        let read = Side::Remote(peer_of(&dst, &src, false), grant.clone());
        let req = dst.request(read, Side::Local(hbm.descs()), ReqOpts::new(T));
        let posted = req.unwrap().post().unwrap();
        let deadline = Instant::now() + T;
        while gated.held() < 1 {
            assert!(Instant::now() < deadline, "nothing posted");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let withdrawn = src.withdraw(&grant, &[0]);
        tokio::pin!(withdrawn);
        let early = tokio::time::timeout(Duration::from_millis(100), &mut withdrawn).await;
        assert!(
            early.is_err(),
            "withdraw resolved while a read copied the descriptor"
        );
        gated.open();
        withdrawn.await.unwrap();
        assert_eq!(holders(&slot), held);
        posted.done().await.unwrap();
        assert!(device_bytes(&hbm) == want);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn land_withdraw_and_a_bound_expose_refuse_what_they_cannot_serve() {
        let (a, hbm) = with_device("a", 4096);
        let b = listening("b");
        let slot = a.register_vec(vec![0; 4096]);
        let at = slot.desc(0, 4096);
        let invalid = |got: Result<()>, what: &str| {
            assert!(
                matches!(&got, Err(Error::Invalid(m)) if m.contains(what)),
                "{got:?}"
            );
        };
        let revoked = |got: Result<()>| assert!(matches!(got, Err(Error::Revoked)), "{got:?}");
        let one = [(4096, None)];
        let g = a.expose_pending(&one, ExposeOpts::read(T)).unwrap();
        invalid(b.land(&g, 0, &at), "a grant of a, not of b");
        invalid(a.land(&g, 1, &at), "descriptor 1 of a grant of 1");
        let short = slot.desc(0, 100);
        invalid(
            a.land(&g, 0, &short),
            "100 bytes landed for descriptor 0 of 4096",
        );
        invalid(a.land(&g, 0, &hbm.descs().0[0]), "host memory, not device");
        invalid(a.landed(&g, &[0]), "has none to mark landed");
        a.land(&g, 0, &at).unwrap();
        invalid(a.land(&g, 0, &at), "descriptor 0 is armed");
        invalid(b.withdraw(&g, &[0]).await, "a grant of a, not of b");
        invalid(
            a.withdraw(&g, &[0, 1]).await,
            "descriptor 1 of a grant of 1",
        );
        a.withdraw(&g, &[0]).await.unwrap();
        // Not armed: nothing to take back.
        a.withdraw(&g, &[0, 0]).await.unwrap();
        let plain = a.expose(&slot.descs(), ExposeOpts::read(T)).unwrap();
        invalid(a.land(&plain, 0, &at), "not a pending read grant");
        invalid(a.withdraw(&plain, &[0]).await, "not a pending read grant");
        let marked = a.expose(&slot.descs(), pending(T)).unwrap();
        invalid(
            a.land(&marked, 0, &at),
            "not a grant whose memory each land binds",
        );
        let write = a.expose_pending(&one, ExposeOpts::write(T));
        invalid(write.map(drop), "a pending grant");
        let mut none = ExposeOpts::read(T);
        none.uses = 0;
        invalid(a.expose_pending(&one, none).map(drop), "a grant of no uses");
        // A grant that has ended: revoked, or past its deadline.
        assert!(a.revoke(&g));
        revoked(a.land(&g, 0, &at));
        revoked(a.withdraw(&g, &[0]).await);
        let short = a.expose_pending(&one, ExposeOpts::read(Duration::from_millis(20)));
        let short = short.unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        revoked(a.land(&short, 0, &at));
        revoked(a.withdraw(&short, &[0]).await);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_corrupt_descriptor_fails_its_read_by_its_crc() {
        for tcp in [false, true] {
            a_corrupt_descriptor_fails_its_read_by_its_crc_by(tcp).await;
        }
    }

    /// Over tcp, or within the process.
    async fn a_corrupt_descriptor_fails_its_read_by_its_crc_by(tcp: bool) {
        let (src, dst) = (listening("src"), listening("dst"));
        let from = src.register_vec(pattern(3 * 4096, 5));
        let mut descs = cut(&from, 4096, true);
        let Some(Sum::Crc32c(crc)) = descs.0[1].sum else {
            unreachable!()
        };
        descs.0[1].sum = Some(Sum::Crc32c(crc ^ 1));
        let grant = src.expose(&descs, ExposeOpts::read(T)).unwrap();
        let peer = peer_of(&dst, &src, tcp);
        let into = dst.register_vec(vec![0; 3 * 4096]);
        let read = Side::Remote(peer, grant);
        let req = dst.request(read, Side::Local(cut(&into, 4096, false)), ReqOpts::new(T));
        let got = req.unwrap().post().unwrap().done().await;
        let want = (Sum::Crc32c(crc ^ 1), Sum::Crc32c(crc));
        match got {
            Err(Error::Integrity {
                desc: 1,
                expected,
                got,
            }) => assert_eq!((expected, got), want),
            other => panic!("{other:?}"),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn requests_the_agent_cannot_serve_are_refused_as_planned() {
        let (src, dst) = (listening("src"), listening("dst"));
        let from = src.register_vec(pattern(4096, 6));
        let into = dst.register_vec(vec![0; 4096]);
        let peer = dst.load_remote(&src.local_meta()).unwrap();
        let grant = src.expose(&from.descs(), ExposeOpts::read(T)).unwrap();
        let invalid = |r: Result<Req>| match r {
            Err(Error::Invalid(m)) => m,
            Err(e) => panic!("{e:?}"),
            Ok(_) => panic!("planned"),
        };
        let local = |d: Desc| Side::Local(DescList(vec![d]));
        let remote = || Side::Remote(peer.clone(), grant.clone());
        let opts = || ReqOpts::new(T);
        let m = invalid(dst.request(remote(), local(into.desc(1, 4096)), opts()));
        assert!(m.contains("outside region"), "{m}");
        let m = invalid(dst.request(remote(), local(into.desc(0, 4095)), opts()));
        assert!(
            m.contains("4096 bytes in all into descriptors of 4095"),
            "{m}"
        );
        let mut device = into.desc(0, 4096);
        device.sum = Some(Sum::Device([1, 2]));
        let m = invalid(dst.request(remote(), local(device), opts()));
        assert!(m.contains("device memory"), "{m}");
        // A read grant written, and a grant used as another peer's.
        let m = invalid(dst.request(local(into.desc(0, 4096)), remote(), opts()));
        assert!(m.contains("does not allow"), "{m}");
        let me = src.load_remote(&dst.local_meta()).unwrap();
        let m = invalid(src.request(
            Side::Remote(me, grant.clone()),
            local(from.desc(0, 4096)),
            opts(),
        ));
        assert!(m.contains("used as"), "{m}");
        // A region whose handles are gone.
        let gone = into.desc(0, 4096);
        drop(into);
        let m = invalid(dst.request(remote(), local(gone), opts()));
        assert!(m.contains("unknown region"), "{m}");
        // An agent that listens on nothing serves no reads to another process.
        let quiet = Agent::new("quiet", AgentConfig::default()).unwrap();
        let r = quiet.register_vec(vec![0; 16]);
        let g = quiet.expose(&r.descs(), ExposeOpts::read(T)).unwrap();
        let far = peer_of(&dst, &quiet, true);
        let small = dst.register_vec(vec![0; 16]);
        let m = invalid(dst.request(Side::Remote(far, g), Side::Local(small.descs()), opts()));
        assert!(m.contains("serves no reads"), "{m}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_agent_that_listens_on_nothing_grants_reads_to_agents_of_its_process() {
        let quiet = Agent::new("quiet", AgentConfig::default()).unwrap();
        let other = small("other");
        let want = pattern(4096, 10);
        let from = quiet.register_vec(want.clone());
        let mut opts = ExposeOpts::read(T);
        opts.uses = 2;
        let grant = quiet.expose(&from.descs(), opts).unwrap();
        let peer = peer_of(&other, &quiet, false);
        let into = other.register_vec(vec![0; 4096]);
        let read = Side::Remote(peer, grant.clone());
        let req = other.request(read, Side::Local(into.descs()), ReqOpts::new(T));
        let req = req.unwrap();
        for _ in 0..2 {
            req.post().unwrap().done().await.unwrap();
        }
        assert!(bytes_of(&into) == want);
        let third = req.post().unwrap().done().await;
        assert!(matches!(third, Err(Error::Revoked)), "{third:?}");
        assert!(!quiet.revoke(&grant), "its reads are used up");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_striped_across_two_peers_lands_each_part_and_tells_each_peer() {
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let half = 2 * MIN_STRIPE_BYTES as u64 + 7;
        let (wa, wb) = (pattern(half as usize, 11), pattern(half as usize, 12));
        let (ra, rb) = (a.register_vec(wa.clone()), b.register_vec(wb.clone()));
        let ga = a
            .expose(&cut(&ra, 1 << 20, true), ExposeOpts::read(T))
            .unwrap();
        let gb = b
            .expose(&cut(&rb, 1 << 20, true), ExposeOpts::read(T))
            .unwrap();
        let parts = vec![(peer_of(&dst, &a, true), ga), (peer_of(&dst, &b, true), gb)];
        let into = dst.register_vec(vec![0; 2 * half as usize]);
        // The destination cut as the two grants are, one after the other.
        let piece = 1u64 << 20;
        let r = &into;
        let part = |at: u64| {
            (0..half)
                .step_by(piece as usize)
                .map(move |o| r.desc(at + o, piece.min(half - o)))
        };
        let to = DescList(part(0).chain(part(half)).collect());
        let striped = Side::Remotes(parts.clone());
        let req = dst.request(striped, Side::Local(to.clone()), notifying(b"striped"));
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&into) == [wa, wb].concat());
        let told = Notif {
            peer: "dst".into(),
            bytes: b"striped".to_vec(),
            verified: Vec::new(),
        };
        assert_eq!(a.notifications().try_recv(), Some(told.clone()));
        assert_eq!(b.notifications().try_recv(), Some(told));
        // A part of this process's, and a striped write, are refused.
        let near = vec![(peer_of(&dst, &a, false), parts[0].1.clone())];
        let r = dst.request(
            Side::Remotes(near),
            Side::Local(to.clone()),
            ReqOpts::new(T),
        );
        assert!(matches!(r, Err(Error::Invalid(m)) if m.contains("striped read")));
        let r = dst.request(Side::Local(to), Side::Remotes(parts), ReqOpts::new(T));
        assert!(matches!(r, Err(Error::Invalid(m)) if m.contains("striped")));
    }

    /// A read striped across `n` peers, each a part of 3 MiB and 7 bytes, into an agent that
    /// pulls from at most 2 peers at once, with the grant of peer `revoked` revoked first, if
    /// given: its outcome, and the most peers it pulled from at once.
    async fn a_read_striped_across(n: usize, revoked: Option<usize>) -> (Result<()>, usize) {
        let dst = listening("dst");
        dst.0.client.set_sources(2);
        let part = 3 * MIN_STRIPE_BYTES as u64 + 7;
        let mut parts = Vec::new();
        let mut want = Vec::new();
        let mut peers = Vec::new();
        for k in 0..n {
            let p = listening(&format!("p{k}"));
            let w = pattern(part as usize, 40 + k as u64);
            let r = p.register_vec(w.clone());
            let g = p
                .expose(&cut(&r, 1 << 20, true), ExposeOpts::read(T))
                .unwrap();
            if revoked == Some(k) {
                assert!(p.revoke(&g));
            }
            parts.push((peer_of(&dst, &p, true), g));
            want.extend(w);
            peers.push((p, r));
        }
        let into = dst.register_vec(vec![0; want.len()]);
        let to = Side::Local(cut(&into, 1 << 20, false));
        let req = dst
            .request(Side::Remotes(parts), to, ReqOpts::new(T))
            .unwrap();
        let done = req.post().unwrap().done().await.map(drop);
        if done.is_ok() {
            assert!(bytes_of(&into) == want);
        }
        (done, dst.0.client.sources_peak())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_striped_across_more_peers_than_the_bound_pulls_from_that_many_at_once() {
        let (done, peak) = a_read_striped_across(6, None).await;
        done.unwrap();
        assert!(peak <= 2, "{peak}");
        // Peers fewer than the bound are pulled from all at once, as with no bound.
        let (done, peak) = a_read_striped_across(1, None).await;
        done.unwrap();
        assert_eq!(peak, 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_striped_read_of_a_revoked_grant_fails_as_revoked_past_the_bound() {
        for revoked in [0, 5] {
            let (done, peak) = a_read_striped_across(6, Some(revoked)).await;
            assert!(matches!(done, Err(Error::Revoked)), "{revoked}: {done:?}");
            assert!(peak <= 2, "{peak}");
        }
    }

    /// The bytes of a descriptor of the reads of copies below, and their descriptors.
    const COPY: u64 = 64 << 10;
    const COPIES: usize = 8;

    /// A region of `agent`'s holding `bytes`, cut in descriptors of [`COPY`] bytes, each with the
    /// CRC-32C of its part of `sums`: of the region's own bytes, unless the region is corrupt.
    fn copy_of(agent: &Agent, bytes: &[u8], sums: &[u8]) -> (Region, DescList) {
        let region = agent.register_vec(bytes.to_vec());
        let descs = crcs_of(cut(&region, COPY, false), sums, 0);
        (region, descs)
    }

    /// The part of `bytes` of descriptor `i` of a read of copies.
    fn part(bytes: &[u8], i: usize) -> &[u8] {
        &bytes[i * COPY as usize..(i + 1) * COPY as usize]
    }

    fn crc_of(bytes: &[u8], i: usize) -> Sum {
        Sum::Crc32c(crc32c::crc32c(part(bytes, i)))
    }

    /// A read grant of an agent's whose descriptors are armed only as [`Self::arm`] arms each, in
    /// any order, as a relay arms each descriptor once it has landed.
    struct Late {
        agent: Agent,
        grant: Grant,
        spans: Vec<Span>,
    }

    impl Late {
        fn new(agent: &Agent, descs: &DescList) -> Late {
            let grant = Grant {
                agent: agent.name().into(),
                id: agent.0.next_id(),
                token: random(),
                write: false,
                descs: (descs.0.iter())
                    .map(|d| GrantDesc {
                        uuid: u64::from_le_bytes(random()),
                        len: d.len,
                        sum: d.sum,
                    })
                    .collect(),
                wire: WIRE_VERSION,
                via: None,
            };
            Late {
                agent: agent.clone(),
                grant,
                spans: agent.0.resolve(descs).unwrap(),
            }
        }

        fn arm(&self, i: usize) {
            let data = self.agent.0.data.as_ref().unwrap();
            let lent: Lent = Arc::new(SpanLent(self.spans[i].clone()));
            data.arm(
                self.grant.descs[i].uuid,
                self.grant.token,
                lent,
                Instant::now() + T,
            );
        }

        fn arm_all(&self) {
            (0..self.spans.len()).for_each(|i| self.arm(i));
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Flow {
        Open,
        /// Each request for bytes is held, a wait for an arm is not.
        Hold,
        /// Each request for bytes is forwarded and its answer's status, and its bytes are held.
        Stall,
        /// Every stream is closed.
        Cut,
    }

    /// A link to an agent's data server that forwards each request and its answer as its flow
    /// says, and an answer the server cuts short as cut short.
    struct Link {
        addr: SocketAddr,
        flow: watch::Sender<Flow>,
        /// The requests for bytes, or answers, held so far.
        held: Arc<AtomicUsize>,
        /// The requests of no bytes forwarded to the server so far, as a wait for an arm is.
        waits: Arc<AtomicUsize>,
        /// The stripes yet to be cut: their answers are cut after `CUT_AFTER` bytes of their
        /// bytes, the server's end of their stream closed first.
        cuts: Arc<AtomicUsize>,
    }

    /// The bytes of a cut stripe that its reader gets.
    const CUT_AFTER: u64 = 4096;

    impl Link {
        async fn to(agent: &Agent, flow: Flow) -> Link {
            let server = agent.0.data.as_ref().unwrap().addr;
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let (tx, rx) = watch::channel(flow);
            let (held, waits, cuts): (Arc<AtomicUsize>, Arc<AtomicUsize>, Arc<AtomicUsize>) =
                Default::default();
            let (h, w, c) = (held.clone(), waits.clone(), cuts.clone());
            tokio::spawn(async move {
                loop {
                    let down = tokio::select! {
                        a = listener.accept() => a.unwrap().0,
                        () = cut_off(rx.clone()) => return,
                    };
                    let (mut flow, h, w, c) = (rx.clone(), h.clone(), w.clone(), c.clone());
                    tokio::spawn(async move {
                        let Ok(up) = TcpStream::connect(server).await else {
                            return;
                        };
                        let cut = cut_off(flow.clone());
                        tokio::select! {
                            _ = relay(down, up, &mut flow, &h, &w, &c) => {}
                            () = cut => {}
                        }
                    });
                }
            });
            Link {
                addr,
                flow: tx,
                held,
                waits,
                cuts,
            }
        }

        /// Cuts the next `stripes` stripes that the server sends over the link, each once.
        fn cut_next(&self, stripes: usize) {
            self.cuts.store(stripes, Ordering::SeqCst);
        }

        /// `of`'s peer `at`, reached over the link.
        fn peer(&self, of: &Agent, at: &Agent) -> Peer {
            let mut peer = peer_of(of, at, true);
            peer.data = Some(self.addr.to_string());
            peer
        }

        fn set(&self, flow: Flow) {
            self.flow.send_replace(flow);
        }

        /// Returns once the link has held `n` requests for bytes, or answers.
        async fn holding(&self, n: usize) {
            let t0 = Instant::now();
            while self.held.load(Ordering::Relaxed) < n {
                assert!(t0.elapsed() < T, "{:?}", self.held);
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }

        /// Returns once the link has forwarded `n` requests of no bytes.
        async fn waiting(&self, n: usize) {
            let t0 = Instant::now();
            while self.waits.load(Ordering::Relaxed) < n {
                assert!(t0.elapsed() < T, "{:?}", self.waits);
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
    }

    /// Resolves once `flow` is cut.
    async fn cut_off(mut flow: watch::Receiver<Flow>) {
        let _ = flow.wait_for(|f| *f == Flow::Cut).await;
    }

    /// Forwards each request of `down` to `up`, and its answer back, as `flow` says.
    async fn relay(
        mut down: TcpStream,
        mut up: TcpStream,
        flow: &mut watch::Receiver<Flow>,
        held: &AtomicUsize,
        waits: &AtomicUsize,
        cuts: &AtomicUsize,
    ) -> std::io::Result<()> {
        let mut hello = [0u8; crate::tcp::HELLO_BYTES];
        down.read_exact(&mut hello).await?;
        up.write_all(&hello).await?;
        // The answer of a server that lists no data addresses: `OK` and a count of 0.
        let mut answer = [0u8; 2];
        up.read_exact(&mut answer).await?;
        assert_eq!(answer, [0, 0], "one NIC's answer");
        down.write_all(&answer).await?;
        let mut req = [0u8; crate::tcp::REQUEST_BYTES];
        loop {
            down.read_exact(&mut req).await?;
            if req[24..32] == crate::tcp::WATCH_ASK.to_le_bytes() {
                // A watch: its uuids follow the request, and its answer's rows follow the count
                // after its `OK`.
                let n = u64::from_le_bytes(req[0..8].try_into().unwrap()) as usize;
                let mut uuids = vec![0u8; 8 * n];
                down.read_exact(&mut uuids).await?;
                if *flow.borrow() == Flow::Cut {
                    return Ok(());
                }
                up.write_all(&req).await?;
                up.write_all(&uuids).await?;
                let mut status = [0u8; 1];
                up.read_exact(&mut status).await?;
                down.write_all(&status).await?;
                if status[0] == 0 {
                    let mut count = [0u8; 4];
                    up.read_exact(&mut count).await?;
                    down.write_all(&count).await?;
                    let rows = u32::from_le_bytes(count) as usize * crate::tcp::WATCH_ROW_BYTES;
                    let mut rows = vec![0u8; rows];
                    up.read_exact(&mut rows).await?;
                    down.write_all(&rows).await?;
                }
                continue;
            }
            if req[24..32] == crate::tcp::PUSH_ASK.to_le_bytes() {
                // A subscription: its uuids follow the request, and frames of rows come back
                // until each uuid has had its row.
                let mut left = u64::from_le_bytes(req[0..8].try_into().unwrap()) as usize;
                let mut uuids = vec![0u8; 8 * left];
                down.read_exact(&mut uuids).await?;
                if *flow.borrow() == Flow::Cut {
                    return Ok(());
                }
                up.write_all(&req).await?;
                up.write_all(&uuids).await?;
                while left > 0 {
                    let mut head = [0u8; 5];
                    up.read_exact(&mut head).await?;
                    down.write_all(&head).await?;
                    assert_eq!(head[0], 0, "a subscription answered");
                    let count = u32::from_le_bytes(head[1..5].try_into().unwrap()) as usize;
                    let mut rows = vec![0u8; count * crate::tcp::WATCH_ROW_BYTES];
                    up.read_exact(&mut rows).await?;
                    down.write_all(&rows).await?;
                    left -= count;
                }
                continue;
            }
            let len = u64::from_le_bytes(req[32..40].try_into().unwrap());
            if len > 0 && *flow.borrow() == Flow::Hold {
                held.fetch_add(1, Ordering::Relaxed);
                let _ = flow.wait_for(|f| *f != Flow::Hold).await;
            }
            if *flow.borrow() == Flow::Cut {
                return Ok(());
            }
            up.write_all(&req).await?;
            if len == 0 {
                waits.fetch_add(1, Ordering::Relaxed);
            }
            let mut status = [0u8; 1];
            up.read_exact(&mut status).await?;
            down.write_all(&status).await?;
            if status[0] == 0 && len == 0 && req[24..32] == crate::tcp::SUM_ASK.to_le_bytes() {
                let mut sum = [0u8; crate::tcp::SUM_BYTES];
                up.read_exact(&mut sum).await?;
                down.write_all(&sum).await?;
            }
            if status[0] == 0 {
                if len > 0 && *flow.borrow() == Flow::Stall {
                    held.fetch_add(1, Ordering::Relaxed);
                    let _ = flow.wait_for(|f| *f != Flow::Stall).await;
                }
                let cut = len > 0
                    && cuts
                        .try_update(Ordering::SeqCst, Ordering::SeqCst, |c| c.checked_sub(1))
                        .is_ok();
                if cut {
                    tokio::io::copy(&mut (&mut up).take(CUT_AFTER), &mut down).await?;
                    // The server learns that its stream failed before the reader does.
                    drop(up);
                    tokio::time::sleep(Duration::from_millis(30)).await;
                    return Ok(());
                }
                let sent = tokio::io::copy(&mut (&mut up).take(len), &mut down).await?;
                if sent < len {
                    return Ok(());
                }
            }
        }
    }

    /// An agent that pulls over one stream, so that a descriptor of [`ONE_STRIPE`] bytes is one
    /// stripe, more than a link's buffers hold.
    fn one_stream(name: &str) -> Agent {
        let cfg = AgentConfig {
            listen: Some("127.0.0.1:0".into()),
            tcp_streams: Some(1),
            ..AgentConfig::default()
        };
        Agent::new(name, cfg).unwrap()
    }

    const ONE_STRIPE: usize = 32 << 20;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_deferred_read_over_a_link_cut_once_lands_its_sums_once_and_reports_the_retry() {
        let (src, dst) = (listening("src"), one_stream("dst"));
        let want = pattern(ONE_STRIPE, 61);
        let from = src.register_vec(want.clone());
        let descs = cut(&from, ONE_STRIPE as u64, true);
        let grant = src.expose(&descs, ExposeOpts::read(T)).unwrap();
        let link = Link::to(&src, Flow::Open).await;
        link.cut_next(1);
        let into = dst.register_vec(vec![0; ONE_STRIPE]);
        let mut opts = ReqOpts::new(T);
        opts.verify = Verify::Deferred;
        let read = Side::Remote(link.peer(&dst, &src), grant);
        let req = dst.request(read, Side::Local(into.descs()), opts);
        let report = req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&into) == want);
        assert_eq!(report.mismatches(), []);
        let sum = Sum::Crc32c(crc32c::crc32c(&want));
        let landed = LandedSum {
            desc: 0,
            got: sum,
            expected: Some(sum),
        };
        assert_eq!(report.sums, [landed]);
        assert_eq!(report.armed_sums, [None]);
        let wasted = CUT_AFTER;
        let counted = (report.retries, report.retried_stripes, report.retried_bytes);
        assert_eq!(counted, (1, 1, wasted));
        assert_eq!(dst.stats().tcp_retries, 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_write_whose_pull_fails_leaves_its_grant_for_the_next_write_which_lands() {
        let (engine, node) = (listening("engine"), one_stream("node"));
        let want = pattern(ONE_STRIPE, 62);
        let from = engine.register_vec(want.clone());
        let source = engine.expose(&cut(&from, ONE_STRIPE as u64, true), ExposeOpts::read(T));
        let source = source.unwrap();
        let into = node.register_vec(vec![0; ONE_STRIPE]);
        let target = node.expose(&cut(&into, ONE_STRIPE as u64, false), ExposeOpts::write(T));
        let target = target.unwrap();
        let link = Link::to(&engine, Flow::Open).await;
        let write = |notify: &[u8]| {
            let (target, source) = (target.clone(), source.clone());
            let from = link.peer(&node, &engine);
            let notify = Some(notify.to_vec());
            let deadline = Instant::now() + T;
            node.0
                .clone()
                .take_write(target, source, from, notify, deadline)
        };
        // Every attempt at the stripe is cut: the write fails, and tells nothing.
        link.cut_next(usize::MAX);
        let got = write(b"cut").await;
        assert!(matches!(got, Err(Error::PeerFailed(_))), "{got:?}");
        assert_eq!(node.notifications().try_recv(), None);
        // The grant's one use and the source's bytes are still there for the next write.
        link.cut_next(1);
        write(b"retried").await.unwrap();
        assert!(bytes_of(&into) == want);
        let told = node.notifications().try_recv().unwrap();
        assert_eq!(told.bytes, b"retried");
        assert_eq!(told.verified, Vec::<usize>::new());
        // That write spent the use.
        let again = write(b"again").await;
        assert!(matches!(again, Err(Error::Revoked)), "{again:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_source_whose_stripe_is_cut_once_is_not_failed_by_a_read_of_copies() {
        let (src, dst) = (listening("src"), one_stream("dst"));
        let want = pattern(ONE_STRIPE, 63);
        let from = src.register_vec(want.clone());
        let grant = src.expose(&cut(&from, ONE_STRIPE as u64, true), ExposeOpts::read(T));
        let link = Link::to(&src, Flow::Open).await;
        link.cut_next(1);
        let into = dst.register_vec(vec![0; ONE_STRIPE]);
        let copies = Side::Copies(vec![vec![(link.peer(&dst, &src), grant.unwrap())]]);
        let req = dst.request(copies, Side::Local(into.descs()), ReqOpts::new(T));
        let report = req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&into) == want);
        let [source] = &report.sources[..] else {
            panic!("{report:?}")
        };
        assert!(source.failed.is_none(), "{source:?}");
        assert_eq!((source.descs, dst.stats().tcp_retries), (1, 1));
    }

    /// The state of `posted`, a read of copies, once `done` holds of it.
    async fn until(posted: &Posted, done: impl Fn(&CopiesState) -> bool) -> CopiesState {
        let mut watch = posted.copies_watch().unwrap();
        loop {
            let st = watch.state();
            if done(&st) {
                return st;
            }
            let changed = tokio::time::timeout(T, watch.changed()).await;
            assert!(changed.unwrap(), "the request ended at {st:?}");
        }
    }

    /// Copies of one part each, one of each of `sources`.
    fn whole(sources: Vec<(Peer, Grant)>) -> Vec<Vec<(Peer, Grant)>> {
        sources.into_iter().map(|s| vec![s]).collect()
    }

    /// A read of `copies` into `into`, cut in descriptors of [`COPY`] bytes.
    fn striped_into(
        dst: &Agent,
        copies: Vec<Vec<(Peer, Grant)>>,
        into: &Region,
        opts: ReqOpts,
    ) -> Req {
        let to = Side::Local(cut(into, COPY, false));
        dst.request(Side::Copies(copies), to, opts).unwrap()
    }

    /// A read of `sources`, each a copy of one part, into `into`.
    fn copies_into(dst: &Agent, sources: Vec<(Peer, Grant)>, into: &Region, opts: ReqOpts) -> Req {
        striped_into(dst, whole(sources), into, opts)
    }

    /// A region of `agent`'s holding descriptors `at` of `want`, each with its CRC-32C, and a
    /// read grant of them: a part of a copy of `want`.
    fn stripe_of(agent: &Agent, want: &[u8], at: Range<usize>) -> (Region, Grant) {
        let bytes = &want[at.start * COPY as usize..at.end * COPY as usize];
        let (region, descs) = copy_of(agent, bytes, bytes);
        let grant = agent.expose(&descs, ExposeOpts::read(T)).unwrap();
        (region, grant)
    }

    fn failed(r: &SourceReport) -> &str {
        r.failed.as_deref().unwrap_or_else(|| panic!("{r:?}"))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_of_copies_of_two_sources_lands_every_descriptor_checked_from_one_or_the_other()
    {
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let n = 4 * COPIES;
        let want = pattern(n * COPY as usize, 20);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let ga = a.expose(&da, ExposeOpts::read(T)).unwrap();
        let gb = b.expose(&db, ExposeOpts::read(T)).unwrap();
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![(peer_of(&dst, &a, true), ga), (peer_of(&dst, &b, true), gb)];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        assert_eq!(report.bytes, want.len() as u64);
        let [ra, rb] = &report.sources[..] else {
            panic!("{report:?}")
        };
        assert_eq!(ra.descs + rb.descs, n);
        assert_eq!(ra.bytes + rb.bytes, want.len() as u64);
        assert!(ra.failed.is_none() && rb.failed.is_none() && report.corrupt.is_empty());
        let st = posted.copies().unwrap();
        assert_eq!(st.landed, vec![true; n]);
        assert_eq!((st.sources, st.corrupt), (report.sources, report.corrupt));
        assert!(matches!(posted.status(), Status::Done(_)));
    }

    /// A source of a read of copies is given descriptors while their bytes in flight stay within
    /// `COPIES_IN_FLIGHT_BYTES`: of eight descriptors of 64 MiB more than those bytes hold, a
    /// source whose reads are held takes as many as they hold, and the other source, armed once
    /// they are in flight, reads the other eight and no more.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_source_of_a_read_of_copies_takes_descriptors_while_their_bytes_in_flight_allow() {
        const LEN: u64 = 64 << 20;
        let held = (copies::COPIES_IN_FLIGHT_BYTES / LEN) as usize;
        let n = held + 8;
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        // Zeroed and never written by the test, so that the held descriptors' pages are never
        // touched.
        let zeros = || vec![0; n * LEN as usize];
        let (ra, rb) = (a.register_vec(zeros()), b.register_vec(zeros()));
        let ga = a
            .expose(&cut(&ra, LEN, false), ExposeOpts::read(T))
            .unwrap();
        let late = Late::new(&b, &cut(&rb, LEN, false));
        let link = Link::to(&a, Flow::Hold).await;
        let into = dst.register_vec(zeros());
        let sources = vec![
            (link.peer(&dst, &a), ga),
            (peer_of(&dst, &b, true), late.grant.clone()),
        ];
        let to = Side::Local(cut(&into, LEN, false));
        let posted = dst
            .request(Side::Copies(whole(sources)), to, ReqOpts::new(T))
            .unwrap()
            .post()
            .unwrap();
        link.holding(1).await;
        late.arm_all();
        until(&posted, |st| st.sources[1].descs == n - held).await;
        // Time for the second source to take more, were the first's reads in flight fewer.
        tokio::time::sleep(Duration::from_millis(300)).await;
        let st = posted.copies().unwrap();
        let from: Vec<Option<usize>> = (0..n).map(|i| (i >= held).then_some(1)).collect();
        assert_eq!(st.from, from, "{st:?}");
        posted.cancel();
        link.set(Flow::Cut);
        let got = posted.done().await;
        assert!(matches!(got, Err(Error::Cancelled)), "{got:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_source_cut_off_mid_read_is_failed_and_its_descriptors_are_read_whole_from_another() {
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 21);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let first = Late::new(&a, &da);
        let link = Link::to(&a, Flow::Hold).await;
        let late = Late::new(&b, &db);
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (link.peer(&dst, &a), first.grant.clone()),
            (peer_of(&dst, &b, true), late.grant.clone()),
        ];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        // The first source has the two descriptors it arms in flight; the second takes the rest.
        first.arm(0);
        first.arm(1);
        link.holding(2).await;
        late.arm_all();
        until(&posted, |st| st.sources[1].descs == COPIES - 2).await;
        link.set(Flow::Cut);
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        let [ra, rb] = &report.sources[..] else {
            panic!("{report:?}")
        };
        assert!(failed(ra).contains("peer failed"), "{ra:?}");
        assert_eq!((ra.descs, rb.descs), (0, COPIES));
        assert!(rb.failed.is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_grant_revoked_mid_read_fails_its_source_and_the_rest_is_read_from_another() {
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 22);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let ga = a.expose(&da, ExposeOpts::read(T)).unwrap();
        let link = Link::to(&a, Flow::Hold).await;
        let late = Late::new(&b, &db);
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (link.peer(&dst, &a), ga.clone()),
            (peer_of(&dst, &b, true), late.grant.clone()),
        ];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        link.holding(1).await;
        assert!(a.revoke(&ga));
        link.set(Flow::Open);
        until(&posted, |st| st.sources[0].failed.is_some()).await;
        late.arm_all();
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        let [ra, rb] = &report.sources[..] else {
            panic!("{report:?}")
        };
        assert!(failed(ra).contains("refused"), "{ra:?}");
        assert_eq!((ra.descs, rb.descs), (0, COPIES));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_source_that_lands_nothing_for_its_stall_is_failed_but_one_waiting_for_arms_is_not() {
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 23);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let ga = a.expose(&da, ExposeOpts::read(T)).unwrap();
        let link = Link::to(&a, Flow::Hold).await;
        let late = Late::new(&b, &db);
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (link.peer(&dst, &a), ga),
            (peer_of(&dst, &b, true), late.grant.clone()),
        ];
        let stall = Duration::from_millis(500);
        let mut opts = ReqOpts::new(T);
        opts.source_stall = Some(stall);
        let t0 = Instant::now();
        let posted = copies_into(&dst, sources, &into, opts).post().unwrap();
        let st = until(&posted, |st| st.sources[0].failed.is_some()).await;
        assert!(t0.elapsed() >= stall, "{:?}", t0.elapsed());
        assert!(failed(&st.sources[0]).contains("landed nothing"), "{st:?}");
        // The second source, waiting for its arms all the while, is live.
        tokio::time::sleep(2 * stall).await;
        assert!(posted.copies().unwrap().sources[1].failed.is_none());
        late.arm_all();
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        assert_eq!(
            (report.sources[0].descs, report.sources[1].descs),
            (0, COPIES)
        );
        link.set(Flow::Cut);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_corrupt_source_is_failed_and_its_descriptors_read_again_from_another() {
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 24);
        let bad = pattern(want.len(), 25);
        // The first source's bytes are not those its sums are of.
        let (_ra, da) = copy_of(&a, &bad, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let ga = a.expose(&da, ExposeOpts::read(T)).unwrap();
        let late = Late::new(&b, &db);
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (peer_of(&dst, &a, true), ga),
            (peer_of(&dst, &b, true), late.grant.clone()),
        ];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        until(&posted, |st| st.sources[0].failed.is_some()).await;
        late.arm_all();
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        let first = report
            .corrupt
            .first()
            .unwrap_or_else(|| panic!("{report:?}"));
        for c in &report.corrupt {
            let sums = (crc_of(&want, c.desc), crc_of(&bad, c.desc));
            assert_eq!(
                (c.source.as_str(), c.expected, c.got),
                ("a", sums.0, sums.1)
            );
        }
        let reason = format!("corrupt descriptor {}", first.desc);
        assert_eq!(report.sources[0].failed, Some(reason));
        assert_eq!(report.sources[1].descs, COPIES);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_of_copies_corrupt_at_every_source_fails_as_the_last_ones_corrupt_descriptor() {
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 26);
        let (_ra, da) = copy_of(&a, &pattern(want.len(), 27), &want);
        let (_rb, db) = copy_of(&b, &pattern(want.len(), 28), &want);
        let ga = a.expose(&da, ExposeOpts::read(T)).unwrap();
        let gb = b.expose(&db, ExposeOpts::read(T)).unwrap();
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![(peer_of(&dst, &a, true), ga), (peer_of(&dst, &b, true), gb)];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        let (desc, expected, got) = match posted.done().await {
            Err(Error::Integrity {
                desc,
                expected,
                got,
            }) => (desc, expected, got),
            other => panic!("{other:?}"),
        };
        assert_eq!(expected, crc_of(&want, desc));
        let st = posted.copies().unwrap();
        assert!(st.sources.iter().all(|s| s.failed.is_some()), "{st:?}");
        let named = |c: &Corrupt| (c.desc, c.expected, c.got) == (desc, expected, got);
        assert!(st.corrupt.iter().any(named), "{st:?}");
        assert!(["a", "b"]
            .iter()
            .all(|p| st.corrupt.iter().any(|c| c.source == *p)));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_of_copies_whose_every_source_fails_names_each_and_keeps_what_landed() {
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 29);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let late = Late::new(&a, &da);
        let link = Link::to(&a, Flow::Open).await;
        let gb = b.expose(&db, ExposeOpts::read(T)).unwrap();
        assert!(b.revoke(&gb));
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (link.peer(&dst, &a), late.grant.clone()),
            (peer_of(&dst, &b, true), gb),
        ];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        late.arm(0);
        late.arm(1);
        until(&posted, |st| st.landed[0] && st.landed[1]).await;
        link.set(Flow::Cut);
        let m = match posted.done().await {
            Err(Error::PeerFailed(m)) => m,
            other => panic!("{other:?}"),
        };
        assert!(m.starts_with("all 2 sources failed: a: "), "{m}");
        assert!(m.contains("; b: the grant was refused"), "{m}");
        let st = posted.copies().unwrap();
        let mut landed = vec![false; COPIES];
        landed[..2].fill(true);
        assert_eq!(st.landed, landed);
        assert_eq!((st.sources[0].descs, st.sources[1].descs), (2, 0));
        let got = bytes_of(&into);
        assert!(part(&got, 0) == part(&want, 0) && part(&got, 1) == part(&want, 1));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn descriptors_the_destination_has_are_not_read_and_the_rest_are() {
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 30);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let ga = a.expose(&da, ExposeOpts::read(T)).unwrap();
        let gb = b.expose(&db, ExposeOpts::read(T)).unwrap();
        let into = dst.register_vec(vec![7; want.len()]);
        let sources = vec![(peer_of(&dst, &a, true), ga), (peer_of(&dst, &b, true), gb)];
        let have = vec![1, 3, 6];
        let mut opts = ReqOpts::new(T);
        opts.have = have.clone();
        let posted = copies_into(&dst, sources.clone(), &into, opts)
            .post()
            .unwrap();
        let report = posted.done().await.unwrap();
        let got = bytes_of(&into);
        for i in 0..COPIES {
            if have.contains(&i) {
                assert!(part(&got, i).iter().all(|&x| x == 7), "descriptor {i}");
            } else {
                assert!(part(&got, i) == part(&want, i), "descriptor {i}");
            }
        }
        let read = COPIES - have.len();
        assert_eq!(report.bytes, read as u64 * COPY);
        assert_eq!(report.sources.iter().map(|s| s.descs).sum::<usize>(), read);
        assert_eq!(posted.copies().unwrap().landed, vec![true; COPIES]);
        // Each descriptor read from one source left its arm at the other, and one held its arm
        // at both.
        let armed = |x: &Agent| x.0.data.as_ref().unwrap().armed();
        // A server consumes an arm once the write of its last stripe returns, which can be after
        // the reader has landed the stripe.
        let t0 = Instant::now();
        while armed(&a) + armed(&b) != 2 * COPIES - read {
            assert!(t0.elapsed() < T, "{} arms", armed(&a) + armed(&b));
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let mut opts = ReqOpts::new(T);
        opts.have = vec![COPIES];
        let r = dst.request(
            Side::Copies(whole(sources)),
            Side::Local(cut(&into, COPY, false)),
            opts,
        );
        assert!(matches!(r, Err(Error::Invalid(m)) if m.contains("held, of 8")));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn copies_that_differ_and_reads_of_copies_the_agent_cannot_serve_are_refused() {
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 31);
        let (ra, da) = copy_of(&a, &want, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let ga = a.expose(&da, ExposeOpts::read(T)).unwrap();
        let gb = b.expose(&db, ExposeOpts::read(T)).unwrap();
        let into = dst.register_vec(vec![0; want.len()]);
        let to = || Side::Local(cut(&into, COPY, false));
        let (pa, pb) = (peer_of(&dst, &a, true), peer_of(&dst, &b, true));
        let invalid =
            |src: Side, dst_side: Side, opts: ReqOpts| match dst.request(src, dst_side, opts) {
                Err(Error::Invalid(m)) => m,
                Err(e) => panic!("{e:?}"),
                Ok(_) => panic!("planned"),
            };
        let opts = || ReqOpts::new(T);
        // Cut otherwise, and summed over other bytes.
        let halves = crcs_of(cut(&ra, COPY / 2, false), &want, 0);
        let gh = a.expose(&halves, ExposeOpts::read(T)).unwrap();
        let other = crcs_of(cut(&ra, COPY, false), &pattern(want.len(), 32), 0);
        let go = a.expose(&other, ExposeOpts::read(T)).unwrap();
        for g in [gh, go] {
            let sources = vec![(pb.clone(), gb.clone()), (pa.clone(), g)];
            let m = invalid(Side::Copies(whole(sources)), to(), opts());
            assert!(m.contains("a's grants are not a copy of b's"), "{m}");
        }
        let m = invalid(Side::Copies(Vec::new()), to(), opts());
        assert!(m.contains("no source"), "{m}");
        let m = invalid(Side::Copies(vec![Vec::new()]), to(), opts());
        assert!(m.contains("a copy of no parts"), "{m}");
        let sources = || Side::Copies(vec![vec![(pa.clone(), ga.clone())]]);
        let m = invalid(sources(), Side::Local(into.descs()), opts());
        assert!(m.contains("not cut as its copies are"), "{m}");
        let m = invalid(sources(), to(), notifying(b"x"));
        assert!(m.contains("notifies no peer"), "{m}");
        let m = invalid(Side::Local(cut(&into, COPY, false)), sources(), opts());
        assert!(m.contains("a write into copies"), "{m}");
        // Descriptors held, and a source stall, of another request.
        let mut held = opts();
        held.have = vec![0];
        let m = invalid(Side::Remote(pa.clone(), ga.clone()), to(), held);
        assert!(m.contains("only a read of copies"), "{m}");
    }

    /// The streams `of` keeps for waits for arms at `at`'s data server: as many as it held at
    /// once.
    pub(super) fn wait_streams(of: &Agent, at: &Peer) -> usize {
        of.0.client.wait_streams(at.data.as_deref().unwrap())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_of_copies_reads_descriptors_armed_past_its_first_pending_on_one_watch_a_part() {
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let n = 8 * COPIES;
        let want = pattern(n * COPY as usize, 46);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let (la, lb) = (Late::new(&a, &da), Late::new(&b, &db));
        let into = dst.register_vec(vec![0; want.len()]);
        let (pa, pb) = (peer_of(&dst, &a, true), peer_of(&dst, &b, true));
        assert!(pa.arm_watch && pb.arm_watch);
        let sources = vec![
            (pa.clone(), la.grant.clone()),
            (pb.clone(), lb.grant.clone()),
        ];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        // The last descriptors are armed first, in reverse, as a relay lands them: each is read
        // while the first ones are not armed.
        let back = n - COPIES..n;
        for i in back.clone().rev() {
            if i % 2 == 0 {
                la.arm(i)
            } else {
                lb.arm(i)
            }
        }
        let st = until(&posted, |st| back.clone().all(|i| st.landed[i])).await;
        let front = &st.landed[..n - COPIES];
        assert!(front.iter().all(|l| !l), "{front:?}");
        // At each source, one watch for its every pending descriptor beside a wait of each read
        // in flight, of the half of the last descriptors it armed, not a wait for each descriptor.
        let bound = 1 + COPIES / 2;
        let (sa, sb) = (wait_streams(&dst, &pa), wait_streams(&dst, &pb));
        assert!(sa <= bound && sb <= bound, "{sa} {sb}");
        for i in (0..n - COPIES).rev() {
            la.arm(i);
        }
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        assert!(
            report.sources.iter().all(|s| s.failed.is_none()),
            "{report:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_of_copies_of_peers_that_watch_no_arms_waits_for_its_first_pending_as_before() {
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 47);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let (la, lb) = (Late::new(&a, &da), Late::new(&b, &db));
        let into = dst.register_vec(vec![0; want.len()]);
        // Peers of an agent from before the watch: their metadata says nothing of it. Each is
        // reached over a link, which counts the waits the read sends it.
        let older = |at: &Agent, link: &Link| {
            let mut meta: serde_json::Value = serde_json::from_slice(&at.local_meta()).unwrap();
            meta.as_object_mut().unwrap().remove("arm_watch");
            let meta = serde_json::to_vec(&meta).unwrap();
            let mut peer = dst.load_remote(&meta).unwrap();
            peer.process = !process();
            peer.data = Some(link.addr.to_string());
            peer
        };
        let (ka, kb) = (
            Link::to(&a, Flow::Open).await,
            Link::to(&b, Flow::Open).await,
        );
        let (pa, pb) = (older(&a, &ka), older(&b, &kb));
        assert!(!pa.arm_watch && !pb.arm_watch);
        let sources = vec![
            (pa.clone(), la.grant.clone()),
            (pb.clone(), lb.grant.clone()),
        ];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        // Each source is sent a wait for each of its descriptors, all ahead, before any is armed.
        ka.waiting(COPIES).await;
        kb.waiting(COPIES).await;
        // Each source arms half of them, so that each answers the waits for its half, whose
        // streams are kept, and the waits for the other half are dropped as the other lands them.
        for i in 0..COPIES / 2 {
            la.arm(i);
            lb.arm(COPIES / 2 + i);
        }
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        assert!(
            report.sources.iter().all(|s| s.failed.is_none()),
            "{report:?}"
        );
        // A wait for each descriptor ahead at each source, more than a watch and the reads'.
        let bound = 1 + copies::COPIES_IN_FLIGHT;
        let (sa, sb) = (wait_streams(&dst, &pa), wait_streams(&dst, &pb));
        assert!(sa > bound && sb > bound, "{sa} {sb}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_source_cut_off_mid_read_fails_its_watch_and_another_reads_the_rest() {
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let n = 4 * COPIES;
        let want = pattern(n * COPY as usize, 48);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let (la, lb) = (Late::new(&a, &da), Late::new(&b, &db));
        let link = Link::to(&a, Flow::Open).await;
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (link.peer(&dst, &a), la.grant.clone()),
            (peer_of(&dst, &b, true), lb.grant.clone()),
        ];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        // The first source arms its last descriptors out of order, then is cut off while its
        // watch waits for the rest.
        for i in (n - COPIES..n).rev() {
            la.arm(i);
        }
        until(&posted, |st| st.sources[0].descs == COPIES).await;
        link.set(Flow::Cut);
        lb.arm_all();
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        let [ra, rb] = &report.sources[..] else {
            panic!("{report:?}")
        };
        assert!(failed(ra).contains("peer failed"), "{ra:?}");
        assert_eq!((ra.descs, rb.descs), (COPIES, n - COPIES));
        assert!(rb.failed.is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_of_copies_waits_for_arms_made_late_in_any_order() {
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 33);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let (la, lb) = (Late::new(&a, &da), Late::new(&b, &db));
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (peer_of(&dst, &a, true), la.grant.clone()),
            (peer_of(&dst, &b, true), lb.grant.clone()),
        ];
        // Nothing armed by the deadline.
        let short = ReqOpts::new(Duration::from_millis(300));
        let posted = copies_into(&dst, sources.clone(), &into, short)
            .post()
            .unwrap();
        let got = posted.done().await;
        assert!(matches!(got, Err(Error::Deadline)), "{got:?}");
        assert!(posted
            .copies()
            .unwrap()
            .sources
            .iter()
            .all(|s| s.failed.is_none()));
        // Waits for arms longer than a stall, then the arms in any order.
        let mut opts = ReqOpts::new(T);
        opts.source_stall = Some(Duration::from_millis(500));
        let posted = copies_into(&dst, sources, &into, opts).post().unwrap();
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert!(matches!(posted.status(), Status::InProgress { .. }));
        for i in (0..COPIES).rev() {
            la.arm(i);
            if i % 2 == 0 {
                lb.arm(COPIES - 1 - i);
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        assert!(
            report.sources.iter().all(|s| s.failed.is_none()),
            "{report:?}"
        );
        assert_eq!(
            report.sources.iter().map(|s| s.descs).sum::<usize>(),
            COPIES
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn copies_striped_across_hosts_each_their_own_way_are_read_whole_from_the_parts() {
        let (a1, a2) = (listening("a1"), listening("a2"));
        let (b1, b2, dst) = (listening("b1"), listening("b2"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 50);
        let (_r1, g1) = stripe_of(&a1, &want, 0..4);
        let (_r2, g2) = stripe_of(&a2, &want, 4..COPIES);
        let (_r3, g3) = stripe_of(&b1, &want, 0..2);
        let (_r4, g4) = stripe_of(&b2, &want, 2..COPIES);
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            vec![
                (peer_of(&dst, &a1, true), g1),
                (peer_of(&dst, &a2, true), g2),
            ],
            vec![
                (peer_of(&dst, &b1, true), g3),
                (peer_of(&dst, &b2, true), g4),
            ],
        ];
        let posted = striped_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        assert_eq!(report.bytes, want.len() as u64);
        let [ra, rb] = &report.sources[..] else {
            panic!("{report:?}")
        };
        assert_eq!((ra.peer.as_str(), rb.peer.as_str()), ("a1", "b1"));
        assert_eq!(ra.descs + rb.descs, COPIES);
        assert!(ra.failed.is_none() && rb.failed.is_none() && report.corrupt.is_empty());
        assert_eq!(posted.copies().unwrap().landed, vec![true; COPIES]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_part_of_a_copy_cut_off_mid_read_fails_its_copy_and_the_other_copy_reads_the_rest() {
        let (a1, a2) = (listening("a1"), listening("a2"));
        let (b1, b2, dst) = (listening("b1"), listening("b2"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 51);
        let (_r1, g1) = stripe_of(&a1, &want, 0..4);
        let (_r2, g2) = stripe_of(&a2, &want, 4..COPIES);
        let (head, tail) = want.split_at(2 * COPY as usize);
        let (_r3, d3) = copy_of(&b1, head, head);
        let (_r4, d4) = copy_of(&b2, tail, tail);
        let link = Link::to(&a1, Flow::Hold).await;
        let (l3, l4) = (Late::new(&b1, &d3), Late::new(&b2, &d4));
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            vec![(link.peer(&dst, &a1), g1), (peer_of(&dst, &a2, true), g2)],
            vec![
                (peer_of(&dst, &b1, true), l3.grant.clone()),
                (peer_of(&dst, &b2, true), l4.grant.clone()),
            ],
        ];
        let posted = striped_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        // The first copy, armed first, takes every descriptor: it lands what its second part
        // holds and is left with its first part's in flight.
        link.holding(1).await;
        l3.arm_all();
        l4.arm_all();
        until(&posted, |st| {
            st.sources[0].descs + st.sources[1].descs == COPIES - 4
        })
        .await;
        link.set(Flow::Cut);
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        let [ra, rb] = &report.sources[..] else {
            panic!("{report:?}")
        };
        let reason = failed(ra);
        assert!(
            reason.starts_with("a1: ") && reason.contains("peer failed"),
            "{ra:?}"
        );
        assert!(ra.descs <= COPIES - 4, "{report:?}");
        assert_eq!(ra.descs + rb.descs, COPIES);
        assert!(rb.failed.is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn striped_copies_whose_joined_descriptors_differ_in_lengths_or_sums_are_refused() {
        let (a1, a2) = (listening("a1"), listening("a2"));
        let (b1, b2, dst) = (listening("b1"), listening("b2"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 52);
        let (_r1, g1) = stripe_of(&a1, &want, 0..4);
        let (_r2, g2) = stripe_of(&a2, &want, 4..COPIES);
        let (r3, _) = copy_of(&b1, &want[..2 * COPY as usize], &want);
        let (_r4, g4) = stripe_of(&b2, &want, 2..COPIES);
        // The second copy's first part cut otherwise, and summed over other bytes.
        let halves = crcs_of(cut(&r3, COPY / 2, false), &want, 0);
        let gh = b1.expose(&halves, ExposeOpts::read(T)).unwrap();
        let other = crcs_of(cut(&r3, COPY, false), &pattern(want.len(), 53), 0);
        let go = b1.expose(&other, ExposeOpts::read(T)).unwrap();
        let into = dst.register_vec(vec![0; want.len()]);
        let a = vec![
            (peer_of(&dst, &a1, true), g1),
            (peer_of(&dst, &a2, true), g2),
        ];
        for g in [gh, go] {
            let b = vec![
                (peer_of(&dst, &b1, true), g),
                (peer_of(&dst, &b2, true), g4.clone()),
            ];
            let to = Side::Local(cut(&into, COPY, false));
            match dst.request(Side::Copies(vec![a.clone(), b]), to, ReqOpts::new(T)) {
                Err(Error::Invalid(m)) => {
                    assert!(m.contains("b1's grants are not a copy of a1's"), "{m}")
                }
                Err(e) => panic!("{e:?}"),
                Ok(_) => panic!("planned"),
            }
        }
    }

    /// An agent that listens on nothing, whose grants only agents of its process read.
    fn quiet(name: &str) -> Agent {
        Agent::new(name, AgentConfig::default()).unwrap()
    }

    /// A pending read grant of `agent`'s over `descs`, each armed as [`Agent::landed`] marks it.
    fn pending_of(agent: &Agent, descs: &DescList) -> Grant {
        let opts = ExposeOpts {
            pending: true,
            ..ExposeOpts::read(T)
        };
        agent.expose(descs, opts).unwrap()
    }

    fn every() -> Vec<usize> {
        (0..COPIES).collect()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn copies_of_this_process_striped_are_read_in_process_from_agents_that_listen_or_not() {
        let (a1, a2) = (listening("a1"), quiet("a2"));
        let (b1, b2, dst) = (quiet("b1"), listening("b2"), quiet("dst"));
        let want = pattern(COPIES * COPY as usize, 54);
        let (_r1, g1) = stripe_of(&a1, &want, 0..4);
        let (_r2, g2) = stripe_of(&a2, &want, 4..COPIES);
        let (_r3, g3) = stripe_of(&b1, &want, 0..2);
        let (_r4, g4) = stripe_of(&b2, &want, 2..COPIES);
        let into = dst.register_vec(vec![0; want.len()]);
        let near = |x: &Agent| peer_of(&dst, x, false);
        let sources = vec![
            vec![(near(&a1), g1), (near(&a2), g2)],
            vec![(near(&b1), g3), (near(&b2), g4)],
        ];
        let posted = striped_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        let [ra, rb] = &report.sources[..] else {
            panic!("{report:?}")
        };
        assert_eq!(ra.descs + rb.descs, COPIES);
        assert!(ra.failed.is_none() && rb.failed.is_none() && report.corrupt.is_empty());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_grant_of_this_process_revoked_mid_read_fails_its_copy_and_the_other_reads_the_rest()
    {
        let (a, b, dst) = (quiet("a"), quiet("b"), quiet("dst"));
        let want = pattern(COPIES * COPY as usize, 55);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let (ga, gb) = (pending_of(&a, &da), pending_of(&b, &db));
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (peer_of(&dst, &a, false), ga.clone()),
            (peer_of(&dst, &b, false), gb.clone()),
        ];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        a.landed(&ga, &[0, 1]).unwrap();
        until(&posted, |st| st.landed[0] && st.landed[1]).await;
        assert!(a.revoke(&ga));
        let st = until(&posted, |st| st.sources[0].failed.is_some()).await;
        assert!(failed(&st.sources[0]).contains("refused"), "{st:?}");
        b.landed(&gb, &every()).unwrap();
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        let [ra, rb] = &report.sources[..] else {
            panic!("{report:?}")
        };
        assert_eq!((ra.descs, rb.descs), (2, COPIES - 2));
        assert!(rb.failed.is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_corrupt_copy_of_this_process_is_failed_named_and_its_descriptors_read_again() {
        let (a, b, dst) = (quiet("a"), quiet("b"), quiet("dst"));
        let want = pattern(COPIES * COPY as usize, 56);
        let bad = pattern(want.len(), 57);
        let (_ra, da) = copy_of(&a, &bad, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let ga = a.expose(&da, ExposeOpts::read(T)).unwrap();
        let gb = pending_of(&b, &db);
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (peer_of(&dst, &a, false), ga),
            (peer_of(&dst, &b, false), gb.clone()),
        ];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        until(&posted, |st| st.sources[0].failed.is_some()).await;
        b.landed(&gb, &every()).unwrap();
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        let first = (report.corrupt.first()).unwrap_or_else(|| panic!("{report:?}"));
        for c in &report.corrupt {
            let sums = (crc_of(&want, c.desc), crc_of(&bad, c.desc));
            assert_eq!(
                (c.source.as_str(), c.expected, c.got),
                ("a", sums.0, sums.1)
            );
        }
        let reason = format!("corrupt descriptor {}", first.desc);
        assert_eq!(report.sources[0].failed, Some(reason));
        assert_eq!(
            (report.sources[0].descs, report.sources[1].descs),
            (0, COPIES)
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn arms_of_this_process_made_late_of_either_pending_kind_are_waited_for_and_attributed() {
        // `a` marks its descriptors landed; `b` binds each as it lands it, at its data server too.
        let (a, b, dst) = (quiet("a"), listening("b"), quiet("dst"));
        let want = pattern(COPIES * COPY as usize, 58);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (rb, _) = copy_of(&b, &want, &want);
        let ga = pending_of(&a, &da);
        let sizes: Vec<(u64, Option<Sum>)> = (0..COPIES)
            .map(|i| (COPY, Some(crc_of(&want, i))))
            .collect();
        let gb = b.expose_pending(&sizes, ExposeOpts::read(T)).unwrap();
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (peer_of(&dst, &a, false), ga.clone()),
            (peer_of(&dst, &b, false), gb.clone()),
        ];
        let mut opts = ReqOpts::new(T);
        opts.source_stall = Some(Duration::from_millis(200));
        let posted = copies_into(&dst, sources, &into, opts).post().unwrap();
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(matches!(posted.status(), Status::InProgress { .. }));
        // `a` holds the odd descriptors and `b` the even ones, armed last first.
        for i in (0..COPIES).rev() {
            if i % 2 == 1 {
                a.landed(&ga, &[i]).unwrap();
            } else {
                b.land(&gb, i, &rb.desc(i as u64 * COPY, COPY)).unwrap();
            }
        }
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        assert!(
            report.sources.iter().all(|s| s.failed.is_none()),
            "{report:?}"
        );
        let from: Vec<Option<usize>> = (0..COPIES).map(|i| Some(1 - i % 2)).collect();
        assert_eq!(posted.copies().unwrap().from, from);
        assert_eq!(
            (report.sources[0].descs, report.sources[1].descs),
            (COPIES / 2, COPIES / 2)
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_of_copies_mixes_a_copy_of_this_process_and_one_over_tcp() {
        let (a, b, dst) = (quiet("a"), listening("b"), listening("dst"));
        let n = 4 * COPIES;
        let want = pattern(n * COPY as usize, 59);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let ga = a.expose(&da, ExposeOpts::read(T)).unwrap();
        let gb = b.expose(&db, ExposeOpts::read(T)).unwrap();
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (peer_of(&dst, &a, false), ga),
            (peer_of(&dst, &b, true), gb),
        ];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        assert!(
            report.sources.iter().all(|s| s.failed.is_none()),
            "{report:?}"
        );
        let st = posted.copies().unwrap();
        assert!(st.from.iter().all(Option::is_some), "{st:?}");
        for (k, r) in report.sources.iter().enumerate() {
            assert_eq!(st.from.iter().filter(|&&f| f == Some(k)).count(), r.descs);
        }
        assert_eq!(report.sources.iter().map(|s| s.descs).sum::<usize>(), n);
    }

    #[tokio::test(start_paused = true)]
    async fn a_read_of_copies_of_this_process_on_a_paused_clock_completes_and_fails_no_source() {
        let (a, b, dst) = (quiet("a"), quiet("b"), quiet("dst"));
        let want = pattern(COPIES * COPY as usize, 60);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let (ga, gb) = (pending_of(&a, &da), pending_of(&b, &db));
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (peer_of(&dst, &a, false), ga.clone()),
            (peer_of(&dst, &b, false), gb.clone()),
        ];
        let mut opts = ReqOpts::new(T);
        opts.source_stall = Some(Duration::from_secs(1));
        let posted = copies_into(&dst, sources, &into, opts).post().unwrap();
        // Waits for arms, past many stalls of the clock's.
        tokio::time::sleep(Duration::from_secs(10)).await;
        a.landed(&ga, &every()).unwrap();
        b.landed(&gb, &every()).unwrap();
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        assert!(
            report.sources.iter().all(|s| s.failed.is_none()),
            "{report:?}"
        );
        assert_eq!(
            report.sources.iter().map(|s| s.descs).sum::<usize>(),
            COPIES
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_corrupt_part_fails_its_copy_and_is_the_source_named_of_its_corrupt_descriptors() {
        let (a1, a2, b, dst) = (quiet("a1"), quiet("a2"), quiet("b"), quiet("dst"));
        let want = pattern(COPIES * COPY as usize, 61);
        let bad = pattern(want.len(), 62);
        let (_r1, g1) = stripe_of(&a1, &want, 0..4);
        // The second part's bytes are not those its sums are of.
        let at = 4 * COPY as usize;
        let (_r2, d2) = copy_of(&a2, &bad[at..], &want[at..]);
        let g2 = a2.expose(&d2, ExposeOpts::read(T)).unwrap();
        let (_rb, db) = copy_of(&b, &want, &want);
        let gb = pending_of(&b, &db);
        let into = dst.register_vec(vec![0; want.len()]);
        let near = |x: &Agent| peer_of(&dst, x, false);
        let sources = vec![
            vec![(near(&a1), g1), (near(&a2), g2)],
            vec![(near(&b), gb.clone())],
        ];
        let posted = striped_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        until(&posted, |st| st.sources[0].failed.is_some()).await;
        b.landed(&gb, &every()).unwrap();
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        let first = (report.corrupt.first()).unwrap_or_else(|| panic!("{report:?}"));
        assert!(
            (report.corrupt.iter()).all(|c| c.source == "a2" && c.desc >= 4),
            "{report:?}"
        );
        let reason = format!("a2: corrupt descriptor {}", first.desc);
        let [ra, rb] = &report.sources[..] else {
            panic!("{report:?}")
        };
        assert_eq!(ra.failed, Some(reason));
        assert!(ra.descs <= 4, "{report:?}");
        assert_eq!(ra.descs + rb.descs, COPIES);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_part_that_stalls_fails_its_copy_and_is_named_and_the_other_copy_reads_the_rest() {
        let (a1, a2) = (listening("a1"), listening("a2"));
        let (b, dst) = (listening("b"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 63);
        let (_r1, g1) = stripe_of(&a1, &want, 0..4);
        let (_r2, g2) = stripe_of(&a2, &want, 4..COPIES);
        let (_rb, db) = copy_of(&b, &want, &want);
        let link = Link::to(&a1, Flow::Hold).await;
        let late = Late::new(&b, &db);
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            vec![(link.peer(&dst, &a1), g1), (peer_of(&dst, &a2, true), g2)],
            vec![(peer_of(&dst, &b, true), late.grant.clone())],
        ];
        let stall = Duration::from_millis(500);
        let mut opts = ReqOpts::new(T);
        opts.source_stall = Some(stall);
        let posted = striped_into(&dst, sources, &into, opts).post().unwrap();
        let st = until(&posted, |st| st.sources[0].failed.is_some()).await;
        let reason = failed(&st.sources[0]);
        assert!(reason.starts_with("a1: landed nothing in"), "{st:?}");
        late.arm_all();
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        let [ra, rb] = &report.sources[..] else {
            panic!("{report:?}")
        };
        assert!(ra.descs <= 4 && rb.failed.is_none(), "{report:?}");
        assert_eq!(ra.descs + rb.descs, COPIES);
        link.set(Flow::Cut);
    }

    /// Once the other source fails with its reads in flight, the request's only live source is
    /// not failed for a stall: its reads, held three times past `source_stall`, land once let go,
    /// and the request completes from it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_only_live_source_is_not_failed_for_a_stall_once_the_other_fails() {
        let (r, a, dst) = (listening("r"), listening("a"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 65);
        let (_rr, dr) = copy_of(&r, &want, &want);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (lr, la) = (Late::new(&r, &dr), Late::new(&a, &da));
        let link_r = Link::to(&r, Flow::Hold).await;
        let link_a = Link::to(&a, Flow::Stall).await;
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            vec![(link_r.peer(&dst, &r), lr.grant.clone())],
            vec![(link_a.peer(&dst, &a), la.grant.clone())],
        ];
        let stall = Duration::from_millis(500);
        let mut opts = ReqOpts::new(T);
        opts.source_stall = Some(stall);
        let posted = striped_into(&dst, sources, &into, opts).post().unwrap();
        // Each source arms half the descriptors, and has a read of them in flight, held, when
        // the first is cut; the second then arms the first's half too.
        let half = COPIES / 2;
        (0..half).for_each(|i| lr.arm(i));
        (half..COPIES).for_each(|i| la.arm(i));
        link_r.holding(1).await;
        link_a.holding(1).await;
        link_r.set(Flow::Cut);
        let st = until(&posted, |st| st.sources[0].failed.is_some()).await;
        assert!(st.sources[1].failed.is_none(), "{st:?}");
        (0..half).for_each(|i| la.arm(i));
        tokio::time::sleep(3 * stall).await;
        let st = posted.copies_watch().unwrap().state();
        assert!(st.sources[1].failed.is_none(), "{st:?}");
        link_a.set(Flow::Open);
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        let [rr, ra] = &report.sources[..] else {
            panic!("{report:?}")
        };
        assert!(rr.failed.is_some() && ra.failed.is_none(), "{report:?}");
        assert_eq!((rr.descs, ra.descs), (0, COPIES), "{report:?}");
    }

    /// A source's stall bound grows with the load the failed sources leave it: of three sources,
    /// once one fails, the two left hold reads past `source_stall` but within its 3/2 and are not
    /// failed.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_sources_left_by_a_failed_one_take_its_load_into_their_stall_bound() {
        let (r, a, b) = (listening("r"), listening("a"), listening("b"));
        let dst = listening("dst");
        let want = pattern(COPIES * COPY as usize, 66);
        let (_rr, dr) = copy_of(&r, &want, &want);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let (lr, la, lb) = (Late::new(&r, &dr), Late::new(&a, &da), Late::new(&b, &db));
        let link_r = Link::to(&r, Flow::Hold).await;
        let link_a = Link::to(&a, Flow::Stall).await;
        let link_b = Link::to(&b, Flow::Stall).await;
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            vec![(link_r.peer(&dst, &r), lr.grant.clone())],
            vec![(link_a.peer(&dst, &a), la.grant.clone())],
            vec![(link_b.peer(&dst, &b), lb.grant.clone())],
        ];
        let stall = Duration::from_secs(1);
        let mut opts = ReqOpts::new(T);
        opts.source_stall = Some(stall);
        let posted = striped_into(&dst, sources, &into, opts).post().unwrap();
        // Each source arms a third of the descriptors and has a read of them in flight, held;
        // once the first fails, the second arms the first's third too.
        let third = COPIES / 3;
        (0..third).for_each(|i| lr.arm(i));
        (third..2 * third).for_each(|i| la.arm(i));
        (2 * third..COPIES).for_each(|i| lb.arm(i));
        link_r.holding(1).await;
        link_a.holding(1).await;
        link_b.holding(1).await;
        let held = Instant::now();
        link_r.set(Flow::Cut);
        until(&posted, |st| st.sources[0].failed.is_some()).await;
        (0..third).for_each(|i| la.arm(i));
        // Past the bound, a quarter short of its 3/2.
        tokio::time::sleep_until(held + stall * 5 / 4).await;
        let st = posted.copies_watch().unwrap().state();
        assert!(st.sources[1..].iter().all(|s| s.failed.is_none()), "{st:?}");
        link_a.set(Flow::Open);
        link_b.set(Flow::Open);
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        assert!(
            report.sources[1..].iter().all(|s| s.failed.is_none()),
            "{report:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_part_whose_grant_is_refused_fails_its_copy_and_is_named() {
        for tcp in [false, true] {
            let (a1, a2) = (listening("a1"), listening("a2"));
            let (b, dst) = (listening("b"), listening("dst"));
            let want = pattern(COPIES * COPY as usize, 64);
            let (_r1, g1) = stripe_of(&a1, &want, 0..4);
            let (_r2, g2) = stripe_of(&a2, &want, 4..COPIES);
            assert!(a2.revoke(&g2));
            let (_rb, db) = copy_of(&b, &want, &want);
            // The other copy arms its descriptors once the first has failed.
            let gb = pending_of(&b, &db);
            let into = dst.register_vec(vec![0; want.len()]);
            let peer = |x: &Agent| peer_of(&dst, x, tcp);
            let sources = vec![
                vec![(peer(&a1), g1), (peer(&a2), g2)],
                vec![(peer(&b), gb.clone())],
            ];
            let posted = striped_into(&dst, sources, &into, ReqOpts::new(T))
                .post()
                .unwrap();
            until(&posted, |st| st.sources[0].failed.is_some()).await;
            b.landed(&gb, &every()).unwrap();
            let report = posted.done().await.unwrap();
            assert!(bytes_of(&into) == want, "tcp {tcp}");
            let [ra, rb] = &report.sources[..] else {
                panic!("{report:?}")
            };
            let reason = failed(ra);
            assert!(reason.starts_with("a2: the grant was refused"), "{ra:?}");
            assert!(ra.descs <= 4 && rb.failed.is_none(), "{report:?}");
            assert_eq!(ra.descs + rb.descs, COPIES);
        }
    }

    /// A grant of `agent`'s of [`Agent::expose_pending`] over `n` descriptors of [`COPY`] bytes
    /// with no sums.
    fn unsummed(agent: &Agent, n: usize) -> Grant {
        let sizes = vec![(COPY, None); n];
        agent.expose_pending(&sizes, ExposeOpts::read(T)).unwrap()
    }

    /// Lands each descriptor `i` of `grant` at its part of `region`, with sum `sum(i)`.
    fn land_all(agent: &Agent, grant: &Grant, region: &Region, sum: impl Fn(usize) -> Sum) {
        for i in 0..grant.descs.len() {
            let at = region.desc(i as u64 * COPY, COPY);
            agent.land_summed(grant, i, &at, sum(i)).unwrap();
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_of_a_pending_grant_checks_each_descriptor_against_the_sum_it_was_armed_with() {
        for tcp in [true, false] {
            let (src, dst) = (listening("src"), listening("dst"));
            let n = 4;
            let want = pattern(n * COPY as usize, 65);
            let bad = pattern(want.len(), 66);
            let (good, _) = copy_of(&src, &want, &want);
            let (wrong, _) = copy_of(&src, &bad, &bad);
            let into = dst.register_vec(vec![0; want.len()]);
            let read = |g: Grant| {
                let from = Side::Remote(peer_of(&dst, &src, tcp), g);
                let req = dst.request(from, Side::Local(cut(&into, COPY, false)), ReqOpts::new(T));
                req.unwrap().post().unwrap()
            };
            let g = unsummed(&src, n);
            land_all(&src, &g, &good, |i| crc_of(&want, i));
            read(g).done().await.unwrap();
            assert!(bytes_of(&into) == want, "tcp {tcp}");
            // Descriptor 2's bytes are not those its sum is of.
            let g = unsummed(&src, n);
            for i in 0..n {
                let region = if i == 2 { &wrong } else { &good };
                let at = region.desc(i as u64 * COPY, COPY);
                src.land_summed(&g, i, &at, crc_of(&want, i)).unwrap();
            }
            let got = read(g).done().await;
            let sums = (crc_of(&want, 2), crc_of(&bad, 2));
            assert!(
                matches!(got, Err(Error::Integrity { desc: 2, expected, got })
                    if (expected, got) == sums),
                "tcp {tcp}: {got:?}"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_sum_given_at_arm_time_that_is_not_the_descriptors_own_is_refused() {
        let a = listening("a");
        let want = pattern(2 * COPY as usize, 67);
        let (region, descs) = copy_of(&a, &want, &want);
        let at = |i: usize| region.desc(i as u64 * COPY, COPY);
        let (sum0, sum1, other) = (crc_of(&want, 0), crc_of(&want, 1), Sum::Crc32c(7));
        let invalid = |got: Result<()>| {
            assert!(
                matches!(&got, Err(Error::Invalid(m)) if m.contains("is armed with")),
                "{got:?}"
            )
        };
        // Of grants with sums of their own, of either pending kind.
        let sizes = vec![(COPY, Some(sum0)), (COPY, Some(sum1))];
        let g = a.expose_pending(&sizes, ExposeOpts::read(T)).unwrap();
        invalid(a.land_summed(&g, 0, &at(0), other));
        a.land_summed(&g, 0, &at(0), sum0).unwrap();
        let marked = pending_of(&a, &descs);
        invalid(a.landed_summed(&marked, &[(0, other)]));
        a.landed_summed(&marked, &[(0, sum0)]).unwrap();
        // Of a grant without: a descriptor armed with a sum takes no other, and a refused call
        // arms none of its descriptors.
        let bare = pending_of(&a, &cut(&region, COPY, false));
        a.landed_summed(&bare, &[(0, sum0)]).unwrap();
        invalid(a.landed_summed(&bare, &[(1, sum1), (0, other)]));
        a.landed_summed(&bare, &[(1, other), (0, sum0)]).unwrap();
        invalid(a.landed_summed(&bare, &[(1, sum1)]));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_device_sum_given_at_arm_time_is_reported_not_checked_on_a_host_destination() {
        let (a, b, dst) = (listening("a"), quiet("b"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 68);
        let (ra, _) = copy_of(&a, &want, &want);
        let (rb, _) = copy_of(&b, &want, &want);
        let device = |i: usize| Sum::Device([i as u32, 1]);
        let (ga, gb) = (unsummed(&a, COPIES), unsummed(&b, COPIES));
        land_all(&a, &ga, &ra, device);
        land_all(&b, &gb, &rb, device);
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (peer_of(&dst, &a, true), ga),
            (peer_of(&dst, &b, false), gb),
        ];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        assert!(report.corrupt.is_empty(), "{report:?}");
        let sums: Vec<Option<Sum>> = (0..COPIES).map(|i| Some(device(i))).collect();
        assert_eq!(posted.copies().unwrap().armed_sums, sums);
        // A plain read of such a grant, into host memory, does not check it either.
        let g = unsummed(&a, COPIES);
        land_all(&a, &g, &ra, device);
        let from = Side::Remote(peer_of(&dst, &a, true), g);
        let req = dst.request(from, Side::Local(cut(&into, COPY, false)), ReqOpts::new(T));
        req.unwrap().post().unwrap().done().await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_of_copies_reports_the_crc_each_descriptor_landed_with_over_tcp_and_in_process()
    {
        for tcp in [true, false] {
            // Descriptors of a device checksum each, and one long one of no sum.
            let (a, dst) = (listening("a"), listening("dst"));
            let want = pattern(COPIES * COPY as usize, 72);
            let (ra, _) = copy_of(&a, &want, &want);
            let g = unsummed(&a, COPIES);
            land_all(&a, &g, &ra, |i| Sum::Device([i as u32, 2]));
            let into = dst.register_vec(vec![0; want.len()]);
            let mut opts = ReqOpts::new(T);
            opts.have = vec![5];
            let sources = vec![(peer_of(&dst, &a, tcp), g)];
            let posted = copies_into(&dst, sources, &into, opts).post().unwrap();
            posted.done().await.unwrap();
            let crc = |b: &[u8]| crc32c::crc32c(b);
            let crcs: Vec<Option<u32>> = (0..COPIES)
                .map(|i| (i != 5).then(|| crc(part(&want, i))))
                .collect();
            assert_eq!(posted.copies().unwrap().landed_crcs, crcs, "tcp {tcp}");
            let long = pattern((5 << 20) + 3, 73);
            let region = a.register_vec(long.clone());
            let g = a.expose(&region.descs(), ExposeOpts::read(T)).unwrap();
            let into = dst.register_vec(vec![0; long.len()]);
            let copies = Side::Copies(vec![vec![(peer_of(&dst, &a, tcp), g)]]);
            let req = dst.request(copies, Side::Local(into.descs()), ReqOpts::new(T));
            let posted = req.unwrap().post().unwrap();
            posted.done().await.unwrap();
            assert!(bytes_of(&into) == long, "tcp {tcp}");
            let landed = posted.copies().unwrap().landed_crcs;
            assert_eq!(landed, vec![Some(crc(&long))], "tcp {tcp}");
        }
    }

    /// An agent of `name` listening on localhost that takes the CRC-32Cs at land if `crc`
    /// ([`AgentConfig::chunk_crc`]).
    fn crc_at_land(name: &str, crc: bool) -> Agent {
        let cfg = AgentConfig {
            listen: Some("127.0.0.1:0".into()),
            threads_per_node: 2,
            chunk_crc: crc,
            ..AgentConfig::default()
        };
        Agent::new(name, cfg).unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn reads_from_peers_land_whole_and_take_crcs_at_land_only_if_the_agent_does() {
        for crc in [true, false] {
            let (a, b, dst) = (listening("a"), listening("b"), crc_at_land("dst", crc));
            let n = 3 * MIN_STRIPE_BYTES + 5;
            assert_eq!(read_over_tcp(&dst, &a, n).await.bytes, n as u64);
            // A read of copies from two sources, one over tcp and one in process.
            let want = pattern(COPIES * COPY as usize, 74);
            let (_ra, da) = copy_of(&a, &want, &want);
            let (_rb, db) = copy_of(&b, &want, &want);
            let ga = a.expose(&da, ExposeOpts::read(T)).unwrap();
            let gb = b.expose(&db, ExposeOpts::read(T)).unwrap();
            let into = dst.register_vec(vec![0; want.len()]);
            let sources = vec![
                (peer_of(&dst, &a, true), ga),
                (peer_of(&dst, &b, false), gb),
            ];
            let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
                .post()
                .unwrap();
            posted.done().await.unwrap();
            assert!(bytes_of(&into) == want, "crc {crc}");
            let crcs: Vec<Option<u32>> = (0..COPIES)
                .map(|i| crc.then(|| crc32c::crc32c(part(&want, i))))
                .collect();
            assert_eq!(posted.copies().unwrap().landed_crcs, crcs, "crc {crc}");
            let crc_s = dst.stats().crc_s;
            if crc {
                assert!(crc_s > 0.0, "{crc_s}");
            } else {
                assert_eq!(crc_s, 0.0);
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn copies_armed_with_sums_that_agree_are_read_checked_against_them() {
        let (a, b, dst) = (listening("a"), quiet("b"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 69);
        let (ra, _) = copy_of(&a, &want, &want);
        let (rb, _) = copy_of(&b, &want, &want);
        let (ga, gb) = (unsummed(&a, COPIES), unsummed(&b, COPIES));
        land_all(&a, &ga, &ra, |i| crc_of(&want, i));
        land_all(&b, &gb, &rb, |i| crc_of(&want, i));
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (peer_of(&dst, &a, true), ga),
            (peer_of(&dst, &b, false), gb),
        ];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        assert!(
            report.corrupt.is_empty() && report.sources.iter().all(|s| s.failed.is_none()),
            "{report:?}"
        );
        let sums: Vec<Option<Sum>> = (0..COPIES).map(|i| Some(crc_of(&want, i))).collect();
        assert_eq!(posted.copies().unwrap().armed_sums, sums);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_copy_armed_with_wrong_sums_is_dropped_as_corrupt_and_the_other_reads_all() {
        let (a, b, dst) = (listening("a"), quiet("b"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 70);
        let (ra, _) = copy_of(&a, &want, &want);
        let (rb, _) = copy_of(&b, &want, &want);
        let (ga, gb) = (unsummed(&a, COPIES), unsummed(&b, COPIES));
        // The first source's bytes are right, the sums it arms them with wrong.
        let wrong = |i: usize| {
            let Sum::Crc32c(c) = crc_of(&want, i) else {
                unreachable!()
            };
            Sum::Crc32c(c ^ 1)
        };
        land_all(&a, &ga, &ra, wrong);
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (peer_of(&dst, &a, true), ga),
            (peer_of(&dst, &b, false), gb.clone()),
        ];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        until(&posted, |st| st.sources[0].failed.is_some()).await;
        land_all(&b, &gb, &rb, |i| crc_of(&want, i));
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        let first = (report.corrupt.first()).unwrap_or_else(|| panic!("{report:?}"));
        for c in &report.corrupt {
            let named = (c.source.as_str(), c.expected, c.got);
            assert_eq!(named, ("a", wrong(c.desc), crc_of(&want, c.desc)));
        }
        let reason = format!("corrupt descriptor {}", first.desc);
        assert_eq!(report.sources[0].failed, Some(reason));
        assert_eq!(report.sources[1].descs, COPIES);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn of_two_copies_whose_arm_time_sums_disagree_the_later_is_failed_and_recorded() {
        let (a, b, dst) = (quiet("a"), listening("b"), listening("dst"));
        // Descriptors 0 and 1 together are the bytes a source has in flight at most; zeroed, and
        // never read, so that their pages are never touched. The other six are of `COPY` bytes.
        const BIG: u64 = copies::COPIES_IN_FLIGHT_BYTES / 2;
        let len = |i: usize| if i < 2 { BIG } else { COPY };
        let off = |i: usize| (0..i).map(len).sum::<u64>();
        let total = off(COPIES) as usize;
        let small = pattern(total - 2 * BIG as usize, 71);
        let mut bytes = vec![0; total];
        bytes[2 * BIG as usize..].copy_from_slice(&small);
        let ours = |i: usize| {
            let at = (off(i) - 2 * BIG) as usize;
            Sum::Crc32c(crc32c::crc32c(&small[at..at + COPY as usize]))
        };
        let (ra, rb) = (a.register_vec(bytes), b.register_vec(vec![0; total]));
        let sizes: Vec<(u64, Option<Sum>)> = (0..COPIES).map(|i| (len(i), None)).collect();
        let ga = a.expose_pending(&sizes, ExposeOpts::read(T)).unwrap();
        let gb = b.expose_pending(&sizes, ExposeOpts::read(T)).unwrap();
        let at = |r: &Region, i: usize| r.desc(off(i), len(i));
        // The second source's reads are held. It arms descriptors 0 and 1, which leave it no room
        // for more in flight, then descriptor 3 with a sum other than the first source's, so that
        // the first source reads descriptor 3 once it arms its own.
        for i in [0, 1] {
            b.land_summed(&gb, i, &at(&rb, i), Sum::Crc32c(0)).unwrap();
        }
        let link = Link::to(&b, Flow::Hold).await;
        let into = dst.register_vec(vec![0; total]);
        let sources = vec![
            (peer_of(&dst, &a, false), ga.clone()),
            (link.peer(&dst, &b), gb.clone()),
        ];
        let to = Side::Local(DescList((0..COPIES).map(|i| at(&into, i)).collect()));
        let posted = dst
            .request(Side::Copies(whole(sources)), to, ReqOpts::new(T))
            .unwrap()
            .post()
            .unwrap();
        link.holding(1).await;
        let Sum::Crc32c(crc) = ours(3) else {
            unreachable!()
        };
        let theirs = Sum::Crc32c(crc ^ 1);
        b.land_summed(&gb, 3, &at(&rb, 3), theirs).unwrap();
        // Time for the reader to see the arm; a sum seen late is not compared.
        tokio::time::sleep(Duration::from_millis(300)).await;
        for i in 2..COPIES {
            a.land_summed(&ga, i, &at(&ra, i), ours(i)).unwrap();
        }
        // Descriptors 0 and 1, armed only at the failed source, wait for an arm.
        let st = until(&posted, |st| (2..COPIES).all(|i| st.landed[i])).await;
        let disagreed = Corrupt {
            source: "b".into(),
            desc: 3,
            expected: ours(3),
            got: theirs,
        };
        assert_eq!(st.corrupt, vec![disagreed], "{st:?}");
        let reason = failed(&st.sources[1]);
        assert!(reason.starts_with("descriptor 3 armed with"), "{reason}");
        let from: Vec<Option<usize>> = (0..COPIES).map(|i| (i >= 2).then_some(0)).collect();
        assert_eq!(st.from, from, "{st:?}");
        posted.cancel();
        link.set(Flow::Cut);
        let got = posted.done().await;
        assert!(matches!(got, Err(Error::Cancelled)), "{got:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_of_copies_from_a_relay_lands_what_the_relay_marks_and_the_rest_once_it_dies() {
        // A relay (`a`) lends its copy as its own pull lands it, through a pending grant; a
        // source with every descriptor (`b`) arms them once the relay has served some.
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 34);
        let (_ra, da) = copy_of(&a, &want, &want);
        let (_rb, db) = copy_of(&b, &want, &want);
        let pending = ExposeOpts {
            pending: true,
            ..ExposeOpts::read(T)
        };
        let ga = a.expose(&da, pending).unwrap();
        let late = Late::new(&b, &db);
        let to_a = Link::to(&a, Flow::Open).await;
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (to_a.peer(&dst, &a), ga.clone()),
            (peer_of(&dst, &b, true), late.grant.clone()),
        ];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        for i in 0..COPIES / 2 {
            a.landed(&ga, &[i]).unwrap();
        }
        let st = until(&posted, |st| st.landed.iter().filter(|&&l| l).count() >= 2).await;
        assert!(st.sources[0].descs >= 2, "{st:?}");
        // The relay dies with half its copy lent; the other source serves the rest, armed once
        // the relay has failed, so that the rest cannot land before the read sees it die.
        to_a.set(Flow::Cut);
        until(&posted, |st| st.sources[0].failed.is_some()).await;
        late.arm_all();
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        let [ra, rb] = &report.sources[..] else {
            panic!("{report:?}")
        };
        assert!(
            ra.descs <= COPIES / 2 && rb.descs >= COPIES / 2,
            "{report:?}"
        );
        assert_eq!(ra.descs + rb.descs, COPIES);
        assert!(!failed(ra).is_empty() && rb.failed.is_none(), "{report:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_relay_withdraws_from_a_read_of_copies_what_the_reader_has_and_keeps_none_of_it() {
        // Sources whose memory is bound as each descriptor lands: `a` lands every descriptor,
        // `b`, a relay, the even ones, and takes each back once the reader has it.
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let want = pattern(COPIES * COPY as usize, 49);
        let (ra, _) = copy_of(&a, &want, &want);
        let (rb, _) = copy_of(&b, &want, &want);
        let held = holders(&rb);
        let sizes: Vec<(u64, Option<Sum>)> = (0..COPIES)
            .map(|i| (COPY, Some(crc_of(&want, i))))
            .collect();
        let ga = a.expose_pending(&sizes, ExposeOpts::read(T)).unwrap();
        let gb = b.expose_pending(&sizes, ExposeOpts::read(T)).unwrap();
        let at = |r: &Region, i: usize| r.desc(i as u64 * COPY, COPY);
        for i in 0..COPIES {
            a.land(&ga, i, &at(&ra, i)).unwrap();
            if i % 2 == 0 {
                b.land(&gb, i, &at(&rb, i)).unwrap();
            }
        }
        let into = dst.register_vec(vec![0; want.len()]);
        let sources = vec![
            (peer_of(&dst, &a, true), ga),
            (peer_of(&dst, &b, true), gb.clone()),
        ];
        let posted = copies_into(&dst, sources, &into, ReqOpts::new(T))
            .post()
            .unwrap();
        let mut watch = posted.copies_watch().unwrap();
        let mut taken = [false; COPIES];
        loop {
            let st = watch.state();
            for i in (0..COPIES).step_by(2) {
                if st.landed[i] && !taken[i] {
                    b.withdraw(&gb, &[i]).await.unwrap();
                    taken[i] = true;
                }
            }
            if !tokio::time::timeout(T, watch.changed()).await.unwrap() {
                break;
            }
        }
        let report = posted.done().await.unwrap();
        assert!(bytes_of(&into) == want);
        assert!(
            report.sources.iter().all(|s| s.failed.is_none()) && report.corrupt.is_empty(),
            "{report:?}"
        );
        let read: usize = report.sources.iter().map(|s| s.descs).sum();
        assert_eq!(read, COPIES);
        assert!(taken.iter().step_by(2).all(|&t| t));
        assert_eq!(holders(&rb), held);
        assert_eq!(b.0.data.as_ref().unwrap().armed(), 0);
    }

    fn nic(name: &str, addr: &str) -> Nic {
        Nic {
            name: name.into(),
            addrs: vec![addr.parse().unwrap()],
            ..Nic::default()
        }
    }

    /// `dst`'s read of `n` bytes of a grant of `src`'s, over tcp.
    async fn read_over_tcp(dst: &Agent, src: &Agent, n: usize) -> Report {
        let from = src.register_vec(pattern(n, n as u64));
        let grant = src.expose(&from.descs(), ExposeOpts::read(T)).unwrap();
        let into = dst.register_vec(vec![0; n]);
        let read = Side::Remote(peer_of(dst, src, true), grant);
        let req = dst.request(read, Side::Local(into.descs()), ReqOpts::new(T));
        let report = req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&into) == pattern(n, n as u64));
        report
    }

    /// The bytes of `r` by NIC.
    fn by_nic(r: &Report) -> Vec<(String, u64)> {
        (r.nics.iter()).map(|n| (n.nic.clone(), n.bytes)).collect()
    }

    /// Waits until `agent`'s stats give `want` received and sent by NIC: a server counts a stripe
    /// once its write returns, which may be after the reader has it.
    async fn nic_stats_eventually(agent: &Agent, want: &[(&str, u64, u64)]) {
        let t0 = Instant::now();
        loop {
            let stats = agent.stats();
            let got: Vec<(&str, u64, u64)> = (stats.nics.iter())
                .map(|n| (n.nic.as_str(), n.received, n.sent))
                .collect();
            if got == want {
                return;
            }
            assert!(t0.elapsed() < Duration::from_secs(5), "{got:?}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn agents_of_one_nic_each_count_each_reads_bytes_on_the_nic_of_its_address() {
        let on = |name: &str, nic: Nic| {
            let cfg = AgentConfig {
                listen: Some(format!("{}:0", nic.addrs[0])),
                nics: Some(vec![nic]),
                ..AgentConfig::default()
            };
            Agent::new(name, cfg).unwrap()
        };
        let a = on("a", nic("lo-a", "127.0.0.1"));
        let b = on("b", nic("lo-b", "127.0.0.2"));
        let (to_a, to_b) = (3 * MIN_STRIPE_BYTES + 5, MIN_STRIPE_BYTES + 7);
        let got = read_over_tcp(&a, &b, to_a).await;
        assert_eq!(by_nic(&got), [("lo-a".into(), to_a as u64)]);
        assert!(got.nics[0].rate > 0.0, "{got:?}");
        let got = read_over_tcp(&b, &a, to_b).await;
        assert_eq!(by_nic(&got), [("lo-b".into(), to_b as u64)]);
        // Each agent received on its own address's NIC, and its server sent from it.
        let (to_a, to_b) = (to_a as u64, to_b as u64);
        nic_stats_eventually(&a, &[("lo-a", to_a, to_b)]).await;
        nic_stats_eventually(&b, &[("lo-b", to_b, to_a)]).await;
        let devices = a.topology().devices().len();
        let streams = crate::tcp::default_streams(&[nic("lo-a", "127.0.0.1")], devices);
        assert_eq!(a.stats().tcp_streams, streams);
        // A's metadata lists its NIC's address.
        let lo_a = LocalAddr {
            addr: "127.0.0.1".parse().unwrap(),
            nic: "lo-a".into(),
        };
        assert_eq!(peer_of(&b, &a, true).addrs(), [lo_a]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_between_agents_of_two_nics_each_splits_its_bytes_over_both_nics() {
        let nics = vec![nic("lo-a", "127.0.0.2"), nic("lo-b", "127.0.0.3")];
        let on = |name: &str| {
            let cfg = AgentConfig {
                listen: Some("127.0.0.2:0".into()),
                nics: Some(nics.clone()),
                ..AgentConfig::default()
            };
            Agent::new(name, cfg).unwrap()
        };
        let (a, b) = (on("a"), on("b"));
        let n = 4 * MIN_STRIPE_BYTES;
        let half = (n / 2) as u64;
        let got = read_over_tcp(&a, &b, n).await;
        assert_eq!(
            by_nic(&got),
            vec![("lo-a".to_string(), half), ("lo-b".to_string(), half)]
        );
        nic_stats_eventually(&a, &[("lo-a", half, 0), ("lo-b", half, 0)]).await;
        nic_stats_eventually(&b, &[("lo-a", 0, half), ("lo-b", 0, half)]).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_nics_are_the_hosts_unless_overridden_and_the_streams_follow_them() {
        let a = Agent::new("a", AgentConfig::default()).unwrap();
        let stats = a.stats();
        let names: Vec<&str> = (stats.nics.iter()).map(|n| n.nic.as_str()).collect();
        let host: Vec<&str> = (a.topology().nics()).map(|n| n.name.as_str()).collect();
        assert_eq!(names, host);
        let host: Vec<Nic> = a.topology().nics().cloned().collect();
        let devices = a.topology().devices().len();
        assert_eq!(stats.tcp_streams, default_streams(&host, devices));
        // Two 200 Gb/s NICs named in the config.
        let fast = Nic {
            kind: crate::topology::NicKind::Physical,
            speed_mbps: Some(200_000),
            ..nic("ens5", "10.0.0.2")
        };
        let two = vec![
            fast.clone(),
            Nic {
                name: "ens6".into(),
                ..fast
            },
        ];
        let cfg = AgentConfig {
            nics: Some(two.clone()),
            ..AgentConfig::default()
        };
        let a = Agent::new("a", cfg.clone()).unwrap();
        let names: Vec<String> = (a.stats().nics.into_iter()).map(|n| n.nic).collect();
        let streams = default_streams(&two, a.topology().devices().len());
        assert_eq!(
            (names, a.stats().tcp_streams),
            (vec!["ens5".into(), "ens6".into()], streams)
        );
        let cfg = AgentConfig {
            tcp_streams: Some(4),
            ..cfg
        };
        let stats = Agent::new("a", cfg).unwrap().stats();
        assert_eq!((stats.tcp_streams, stats.tcp_sources), (4, 8));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn connecting_opens_a_peers_streams_and_fails_once_the_peer_is_gone() {
        let (src, dst) = (listening("src"), listening("dst"));
        let peer = peer_of(&dst, &src, true);
        dst.connect(&peer).await.unwrap();
        // A peer of this process needs no streams.
        dst.connect(&peer_of(&dst, &src, false)).await.unwrap();
        drop(src);
        tokio::time::sleep(Duration::from_millis(100)).await;
        let fresh = listening("fresh");
        let e = fresh.connect(&peer).await.err().unwrap();
        assert!(matches!(e, Error::PeerFailed(_)), "{e:?}");
    }

    /// `body`, JSON of a message that carries a wire version, with its version `wire`, or with
    /// none.
    fn of_wire(body: &[u8], wire: Option<u32>) -> Vec<u8> {
        let mut v: serde_json::Value = serde_json::from_slice(body).unwrap();
        let fields = v.as_object_mut().unwrap();
        match wire {
            Some(w) => fields.insert("wire".into(), w.into()),
            None => fields.remove("wire"),
        };
        serde_json::to_vec(&v).unwrap()
    }

    /// Checks that `e` is the refusal of `peer`, of wire version `theirs`, naming both versions
    /// and the peer.
    fn refused_as_wire(e: Option<Error>, theirs: u32, peer: &str) {
        assert!(
            matches!(e, Some(Error::Wire { ours: WIRE_VERSION, theirs: t, .. }) if t == theirs),
            "{e:?}"
        );
        let want =
            format!("wire version mismatch with {peer}: ours {WIRE_VERSION}, theirs {theirs}");
        assert_eq!(e.unwrap().to_string(), want);
    }

    /// Wire versions of a peer other than this library's: the next one, and none.
    const OTHER_WIRES: [(Option<u32>, u32); 2] =
        [(Some(WIRE_VERSION + 1), WIRE_VERSION + 1), (None, 0)];

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn metadata_of_another_wire_version_is_refused_by_load_remote_and_connect() {
        let (src, dst) = (listening("src"), listening("dst"));
        for (wire, theirs) in OTHER_WIRES {
            let meta = of_wire(&src.local_meta(), wire);
            refused_as_wire(dst.load_remote(&meta).err(), theirs, "src");
            // A peer decoded from its serde form rather than loaded.
            let mut peer: Peer = serde_json::from_slice(&meta).unwrap();
            peer.process = !process();
            refused_as_wire(dst.connect(&peer).await.err(), theirs, "src");
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_grant_of_another_wire_version_is_refused_by_a_request() {
        let (src, dst) = (listening("src"), listening("dst"));
        let region = src.register_vec(pattern(4096, 1));
        let grant = src.expose(&region.descs(), ExposeOpts::read(T)).unwrap();
        let into = dst.register_vec(vec![0; 4096]);
        for (wire, theirs) in OTHER_WIRES {
            let body = of_wire(&serde_json::to_vec(&grant).unwrap(), wire);
            let g: Grant = serde_json::from_slice(&body).unwrap();
            let read = Side::Remote(peer_of(&dst, &src, true), g);
            let r = dst.request(read, Side::Local(into.descs()), ReqOpts::new(T));
            refused_as_wire(r.err(), theirs, "src");
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_control_connection_of_another_wire_version_is_answered_the_agents_and_closed() {
        let a = listening("a");
        let ctl = a.0.ctl.as_ref().unwrap().0;
        let notify = Ctl::Notify {
            from: "b".into(),
            bytes: b"x".to_vec(),
        };
        for (wire, _) in OTHER_WIRES {
            let mut conn = TcpStream::connect(ctl).await.unwrap();
            let hello = of_wire(b"{}", wire);
            send_frame(&mut conn, &hello).await.unwrap();
            send_frame(&mut conn, &serde_json::to_vec(&notify).unwrap())
                .await
                .unwrap();
            let answer = tokio::time::timeout(T, read_frame(&mut conn))
                .await
                .unwrap();
            let answer: serde_json::Value = serde_json::from_slice(&answer.unwrap()).unwrap();
            assert_eq!(answer, serde_json::json!({ "wire": WIRE_VERSION }));
            let mut rest = Vec::new();
            let closed = tokio::time::timeout(T, conn.read_to_end(&mut rest)).await;
            closed.unwrap().unwrap();
            assert!(rest.is_empty());
        }
        assert!(a.notifications().try_recv().is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_control_call_to_an_agent_of_another_wire_version_fails_naming_both_versions() {
        let theirs = WIRE_VERSION + 1;
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(async move {
            let (mut conn, _) = listener.accept().await.unwrap();
            let _ = read_frame(&mut conn).await;
            let hello = of_wire(b"{}", Some(theirs));
            if send_frame(&mut conn, &hello).await.is_ok() {
                let _ = tokio::io::copy(&mut conn, &mut tokio::io::sink()).await;
            }
        });
        let notify = Ctl::Notify {
            from: "b".into(),
            bytes: b"x".to_vec(),
        };
        let r = tokio::time::timeout(T, call(&addr, &notify)).await.unwrap();
        refused_as_wire(r.err(), theirs, &addr);
    }

    /// `descs` of another region, as `of` cuts it.
    fn as_of(of: &Region, descs: &DescList) -> DescList {
        let at = |d: &Desc| Desc {
            region: of.id(),
            ..*d
        };
        DescList(descs.0.iter().map(at).collect())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_file_is_written_and_read_back_in_ops_checked_by_the_crcs_their_io_took() {
        let a = small("a");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.bin");
        let n = (10 << 20) + 4096;
        let want = pattern(n, 13);
        let src = a.register_vec(want.clone());
        let write = FileMode {
            write: true,
            ..FileMode::default()
        };
        let file = a.register_file(&path, n as u64, write).unwrap();
        assert_eq!(file.kind(), MemKind::File);
        let summed = cut(&src, 4 << 20, true);
        let in_file = as_of(&file, &summed);
        let req = a.request(
            Side::Local(summed.clone()),
            Side::Local(in_file.clone()),
            ReqOpts::new(T),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(std::fs::read(&path).unwrap() == want);
        // Read back, each descriptor checked by the CRC its reads took.
        let back = a.register_vec(vec![0; n]);
        let into = as_of(&back, &cut(&src, 4 << 20, false));
        let req = a.request(
            Side::Local(in_file.clone()),
            Side::Local(into.clone()),
            ReqOpts::new(T),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&back) == want);
        let mut bad = in_file.clone();
        bad.0[1].sum = Some(Sum::Crc32c(0));
        let req = a.request(Side::Local(bad), Side::Local(into), ReqOpts::new(T));
        let got = req.unwrap().post().unwrap().done().await;
        assert!(
            matches!(got, Err(Error::Integrity { desc: 1, .. })),
            "{got:?}"
        );
        // A file shorter than its region is refused, and a file is no grant's.
        let e = a
            .register_file(&path, n as u64 + 1, FileMode::default())
            .err()
            .unwrap();
        assert!(
            matches!(&e, Error::Invalid(m) if m.contains("holds")),
            "{e:?}"
        );
        let e = a.expose(&file.descs(), ExposeOpts::read(T)).err().unwrap();
        assert!(
            matches!(&e, Error::Invalid(m) if m.contains("file")),
            "{e:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn direct_io_moves_aligned_descriptors_and_refuses_the_rest() {
        let a = small("a");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("d.bin");
        let n = 8u64 << 20;
        let direct = FileMode {
            direct: true,
            write: true,
        };
        let file = match a.register_file(&path, n, direct) {
            // A filesystem without direct I/O (tmpfs) names why it refuses it.
            Err(Error::Invalid(m)) if m.contains("does no direct I/O") => return,
            r => r.unwrap(),
        };
        let pinned = a.alloc_pinned(n, 4 << 20, None, None).unwrap();
        let want = pattern(n as usize, 14);
        let src = a.register_vec(want.clone());
        let from = cut(&src, 4 << 20, true);
        let req = a.request(
            Side::Local(from.clone()),
            Side::Local(cut(&pinned, 4 << 20, false)),
            ReqOpts::new(T),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        let pieces = as_of(&file, &from);
        let req = a.request(
            Side::Local(as_of(&pinned, &from)),
            Side::Local(pieces),
            ReqOpts::new(T),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(std::fs::read(&path).unwrap() == want);
        let local = |d: Desc| Side::Local(DescList(vec![d]));
        let r = a.request(
            local(pinned.desc(0, 4096)),
            local(file.desc(1, 4096)),
            ReqOpts::new(T),
        );
        assert!(matches!(r, Err(Error::Invalid(m)) if m.contains("alignment")));
        let r = a.request(
            local(src.desc(1, 4096)),
            local(file.desc(0, 4096)),
            ReqOpts::new(T),
        );
        let aligned = (src.0.mem.addr + 1).is_multiple_of(4096);
        assert!(aligned || matches!(r, Err(Error::Invalid(m)) if m.contains("alignment")));
        // The file cut unlike its source: each move within one descriptor of each, aligned.
        let unlike = DescList(vec![file.desc(0, 6 << 20), file.desc(6 << 20, 2 << 20)]);
        let req = a.request(
            Side::Local(unlike.clone()),
            Side::Local(as_of(&pinned, &from)),
            ReqOpts::new(T),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&pinned) == want);
        // A cut of the other side is a cut of the file's I/O: one that breaks its alignment is
        // refused.
        let split = DescList(vec![pinned.desc(0, 1000), pinned.desc(1000, 3096)]);
        let r = a.request(
            Side::Local(split),
            local(file.desc(0, 4096)),
            ReqOpts::new(T),
        );
        assert!(matches!(r, Err(Error::Invalid(m)) if m.contains("alignment")));
    }

    /// An agent of one worker thread a node, which listens on nothing, whose objects of
    /// `gs://b/...` are `fake`'s.
    #[cfg(feature = "gcs")]
    fn with_fake_gcs(fake: &Arc<crate::object::fake::FakeGcs>) -> Agent {
        let cfg = AgentConfig {
            threads_per_node: 1,
            ..AgentConfig::default()
        };
        let a = Agent::new("a", cfg).unwrap();
        let objects = Arc::new(crate::object::fake::objects(fake, "", 0));
        let stores = &a.0.stores.0;
        stores.lock().unwrap().insert("gs://b".into(), objects);
        a
    }

    #[cfg(feature = "gcs")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_object_is_written_in_parts_and_read_back_in_ranges_checked_by_their_crcs() {
        let a = small("a");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("o.bin");
        let url = path.to_str().unwrap();
        // More than an upload's part, and in two descriptors of several ranges each.
        let n = crate::object::PART_BYTES + (3 << 20);
        let want = pattern(n, 21);
        let src = a.register_vec(want.clone());
        let object = a.register_object(url, Some(n as u64)).await.unwrap();
        assert_eq!(object.kind(), MemKind::Object);
        let summed = cut(&src, 40 << 20, true);
        let into = as_of(&object, &summed);
        let req = a.request(
            Side::Local(summed.clone()),
            Side::Local(into.clone()),
            ReqOpts::new(T),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(std::fs::read(&path).unwrap() == want);
        // Read back as the object is, each descriptor checked by the CRC its ranges took.
        let object = a.register_object(url, None).await.unwrap();
        assert_eq!(object.len(), n as u64);
        let back = a.register_vec(vec![0; n]);
        let from = as_of(&object, &summed);
        let to = as_of(&back, &cut(&src, 40 << 20, false));
        let req = a.request(
            Side::Local(from.clone()),
            Side::Local(to.clone()),
            ReqOpts::new(T),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&back) == want);
        let mut bad = from.clone();
        bad.0[1].sum = Some(Sum::Crc32c(0));
        let req = a.request(Side::Local(bad), Side::Local(to), ReqOpts::new(T));
        let got = req.unwrap().post().unwrap().done().await;
        assert!(
            matches!(got, Err(Error::Integrity { desc: 1, .. })),
            "{got:?}"
        );
        // A write makes each object up whole, in order; a device checksum is checked where bytes
        // land in device memory; an object is no grant's; and a missing object is refused.
        let local = |d: Desc| Side::Local(DescList(vec![d]));
        let r = a.request(
            local(src.desc(0, 4096)),
            local(object.desc(0, 4096)),
            ReqOpts::new(T),
        );
        assert!(matches!(r, Err(Error::Invalid(m)) if m.contains("whole")));
        let mut device = into.clone();
        device.0[0].sum = Some(Sum::Device([1, 2]));
        let r = a.request(Side::Local(summed), Side::Local(device), ReqOpts::new(T));
        assert!(matches!(r, Err(Error::Invalid(m)) if m.contains("device")));
        let e = a
            .expose(&object.descs(), ExposeOpts::read(T))
            .err()
            .unwrap();
        assert!(
            matches!(&e, Error::Invalid(m) if m.contains("object")),
            "{e:?}"
        );
        let nope = dir.path().join("nope");
        let e = a.register_object(nope.to_str().unwrap(), None).await;
        let e = e.err().unwrap();
        assert!(
            matches!(&e, Error::Io(io) if io.kind() == std::io::ErrorKind::NotFound),
            "{e:?}"
        );
    }

    #[cfg(feature = "gcs")]
    #[tokio::test(start_paused = true)]
    async fn a_read_of_a_whole_object_is_checked_against_the_crc_its_store_reports() {
        use crate::object::fake::FakeGcs;
        let data = pattern(1000, 22);
        let objects = HashMap::from([("p/a".to_string(), data.clone().into())]);
        let fake = FakeGcs::new(objects, |_: &str, _: usize, _: Duration| None);
        let a = with_fake_gcs(&fake);
        let into = a.register_vec(vec![0; 1000]);
        let agent = &a;
        let read = |from: Desc, to: Desc| async move {
            let local = |d: Desc| Side::Local(DescList(vec![d]));
            let req = agent.request(local(from), local(to), ReqOpts::new(T));
            req.unwrap().post().unwrap().done().await
        };
        let object = a.register_object("gs://b/p/a", None).await.unwrap();
        assert_eq!(object.len(), 1000);
        read(object.desc(0, 1000), into.desc(0, 1000))
            .await
            .unwrap();
        assert!(bytes_of(&into) == data);
        // Once the store reports another CRC, a read of the whole object fails by it, and a read
        // of part of it is not checked against it.
        fake.crc32cs.lock().unwrap().insert("p/a".into(), 7);
        let object = a.register_object("gs://b/p/a", None).await.unwrap();
        let got = read(object.desc(0, 1000), into.desc(0, 1000)).await;
        let want = Sum::Crc32c(7);
        assert!(
            matches!(got, Err(Error::Integrity { desc: 0, expected, .. }) if expected == want),
            "{got:?}"
        );
        read(object.desc(0, 999), into.desc(0, 999)).await.unwrap();
        // An object of a size given is not looked up, nor checked against the store's CRC.
        let sized = a.register_object("gs://b/p/a", Some(1000)).await.unwrap();
        read(sized.desc(0, 1000), into.desc(0, 1000)).await.unwrap();
        let e = a
            .register_object("gs://b/p/nope", None)
            .await
            .err()
            .unwrap();
        assert!(
            matches!(&e, Error::Io(io) if io.kind() == std::io::ErrorKind::NotFound),
            "{e:?}"
        );
    }

    #[cfg(feature = "gcs")]
    #[tokio::test(start_paused = true)]
    async fn a_read_of_an_object_replaced_since_its_lookup_fails_as_not_found() {
        use crate::object::fake::FakeGcs;
        // Two ranges, so that a read of either object is two GETs.
        let n = crate::object::RANGE_BYTES as usize + 1000;
        let (old, new) = (pattern(n, 25), pattern(n, 26));
        let objects = HashMap::from([
            ("p/a".to_string(), old.clone().into()),
            ("p/b".to_string(), old.into()),
        ]);
        // p/b's second GET is throttled once: its first range lands before the object is
        // replaced, and its second is asked for again after.
        let b_requests = AtomicUsize::new(0);
        let fake = FakeGcs::new(objects, move |key: &str, _: usize, _: Duration| {
            (key == "p/b" && b_requests.fetch_add(1, Ordering::SeqCst) == 2).then_some(429)
        });
        let a = with_fake_gcs(&fake);
        let into = a.register_vec(vec![0; n]);
        let read = |object: &Region| {
            let req = a.request(
                Side::Local(object.descs()),
                Side::Local(into.descs()),
                ReqOpts::new(T),
            );
            req.unwrap().post().unwrap()
        };
        let not_found = |got: &Result<Report>| match got {
            Err(Error::Io(io)) => io.kind() == std::io::ErrorKind::NotFound,
            _ => false,
        };
        // Replaced between its lookup and its read.
        let object = a.register_object("gs://b/p/a", None).await.unwrap();
        fake.replace("p/a", new.clone().into());
        let got = read(&object).done().await;
        assert!(not_found(&got), "{got:?}");
        // Replaced between its read's ranges.
        let object = a.register_object("gs://b/p/b", None).await.unwrap();
        let posted = read(&object);
        tokio::time::sleep(Duration::from_millis(100)).await;
        fake.replace("p/b", new.clone().into());
        let got = posted.done().await;
        assert!(not_found(&got), "{got:?}");
        // Looked up again, the object reads whole as it is now.
        let object = a.register_object("gs://b/p/b", None).await.unwrap();
        read(&object).done().await.unwrap();
        assert!(bytes_of(&into) == new);
    }

    #[cfg(feature = "gcs")]
    #[tokio::test(start_paused = true)]
    async fn a_cancelled_or_late_object_read_ends_its_requests_before_it_ends() {
        use crate::object::fake::FakeGcs;
        let objects = HashMap::from([("p/a".to_string(), pattern(1000, 23).into())]);
        // The object's lookup is answered, and every request after it throttled.
        let fake = FakeGcs::new(objects, |_: &str, n: usize, _: Duration| {
            (n > 0).then_some(429)
        });
        let a = with_fake_gcs(&fake);
        let object = a.register_object("gs://b/p/a", None).await.unwrap();
        let into = a.register_vec(vec![0; 1000]);
        let req = |timeout| {
            let req = a.request(
                Side::Local(object.descs()),
                Side::Local(into.descs()),
                ReqOpts::new(timeout),
            );
            req.unwrap().post().unwrap()
        };
        let posted = req(T);
        tokio::time::sleep(Duration::from_secs(5)).await;
        posted.cancel();
        let got = posted.done().await;
        assert!(matches!(got, Err(Error::Cancelled)), "{got:?}");
        let sent = fake.sent().len();
        assert!(sent > 2, "{sent}");
        tokio::time::sleep(Duration::from_secs(60)).await;
        assert_eq!(fake.sent().len(), sent);
        let got = req(Duration::from_secs(10)).done().await;
        assert!(matches!(got, Err(Error::Deadline)), "{got:?}");
        let sent = fake.sent().len();
        tokio::time::sleep(Duration::from_secs(60)).await;
        assert_eq!(fake.sent().len(), sent);
    }

    #[tokio::test]
    async fn a_host_region_lends_its_bytes_in_place_and_nothing_else_lends() {
        let a = small("a");
        let region = a.register_vec(pattern(4096, 3));
        let addr = region.0.mem.addr;
        // SAFETY: nothing writes the region meanwhile.
        let lent = unsafe { region.lend(100, 50) }.unwrap();
        assert_eq!(lent.as_ptr() as usize, addr + 100);
        assert_eq!(lent, pattern(4096, 3)[100..150]);
        // The bytes keep the region's memory alive.
        drop(region);
        assert_eq!(lent, pattern(4096, 3)[100..150]);
        let region = a.register_vec(vec![0; 10]);
        for (at, len) in [(0, 11), (10, 1), (u64::MAX, 2)] {
            let got = unsafe { region.lend(at, len) };
            assert!(matches!(got, Err(Error::Invalid(_))), "{at}+{len}");
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f");
        std::fs::write(&path, [0; 10]).unwrap();
        let file = a.register_file(&path, 10, FileMode::default()).unwrap();
        assert!(matches!(unsafe { file.lend(0, 1) }, Err(Error::Invalid(_))));
    }

    #[cfg(feature = "gcs")]
    #[tokio::test]
    async fn a_write_cancelled_before_it_starts_leaves_no_object() {
        let cfg = AgentConfig {
            threads_per_node: 1,
            ..AgentConfig::default()
        };
        let a = Agent::new("a", cfg).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("o.bin");
        let src = a.register_vec(pattern(4096, 24));
        let object = a.register_object(path.to_str().unwrap(), Some(4096));
        let object = object.await.unwrap();
        let req = a.request(
            Side::Local(src.descs()),
            Side::Local(object.descs()),
            ReqOpts::new(T),
        );
        // On this thread's runtime the request does not start before it is cancelled.
        let posted = req.unwrap().post().unwrap();
        posted.cancel();
        let got = posted.done().await;
        assert!(matches!(got, Err(Error::Cancelled)), "{got:?}");
        assert!(!path.exists());
    }

    #[test]
    fn an_agent_is_made_within_a_tokio_runtime() {
        let e = Agent::new("a", AgentConfig::default()).err().unwrap();
        assert!(matches!(e, Error::Invalid(_)), "{e:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_null_backend_moves_nothing_and_completes_each_request_at_once() {
        let a = Agent::new("a", AgentConfig::default()).unwrap();
        a.add_backend(Arc::new(NullBackend::new(vec![HOST])));
        let (s, d) = (
            a.register_vec(pattern(4096, 7)),
            a.register_vec(vec![0; 4096]),
        );
        let req = a.request(
            Side::Local(cut(&s, 1024, false)),
            Side::Local(cut(&d, 1024, false)),
            ReqOpts::new(T),
        );
        let req = req.unwrap();
        for _ in 0..3 {
            let report = req.post().unwrap().done().await.unwrap();
            assert_eq!(report.bytes, 4096);
        }
        assert!(bytes_of(&d) == vec![0; 4096]);
    }

    /// Writes its moves' destinations over and over until its batch is cancelled, then ends the
    /// batch once its writer has stopped.
    #[derive(Default)]
    struct Scribbler {
        stops: Mutex<HashMap<BatchId, Arc<AtomicBool>>>,
    }

    impl Backend for Scribbler {
        fn name(&self) -> &str {
            "scribbler"
        }

        fn pairs(&self) -> &[Pair] {
            &[HOST]
        }

        fn post(&self, batch: Batch, done: Completion) {
            let stop = Arc::new(AtomicBool::new(false));
            self.stops.lock().unwrap().insert(batch.id, stop.clone());
            std::thread::spawn(move || {
                let mut k = 0u8;
                while !stop.load(Ordering::Acquire) {
                    for m in &batch.moves {
                        // SAFETY: the batch's destination, which only this thread writes.
                        unsafe { m.dst.bytes_mut() }.fill(k);
                    }
                    k = k.wrapping_add(1);
                    std::thread::sleep(Duration::from_millis(1));
                }
                done.done(Err(Error::Cancelled));
            });
        }

        fn cancel(&self, batch: BatchId) {
            let stop = self.stops.lock().unwrap().remove(&batch);
            stop.expect("a batch posted").store(true, Ordering::Release);
        }
    }

    fn scribbled(max_posted: usize) -> (Agent, Region, Region) {
        let cfg = AgentConfig {
            max_posted,
            ..AgentConfig::default()
        };
        let a = Agent::new("a", cfg).unwrap();
        a.add_backend(Arc::new(Scribbler::default()));
        let (s, d) = (a.register_vec(vec![1; 4096]), a.register_vec(vec![0; 4096]));
        (a, s, d)
    }

    /// Nothing writes `region` for a while after its request ended.
    async fn left_alone(region: &Region) {
        let at_end = bytes_of(region);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            bytes_of(region) == at_end,
            "a byte landed after the request ended"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_cancelled_or_late_request_ends_once_its_backend_stopped_and_nothing_lands_after() {
        let (a, s, d) = scribbled(8);
        let req = a.request(
            Side::Local(s.descs()),
            Side::Local(d.descs()),
            ReqOpts::new(T),
        );
        let posted = req.unwrap().post().unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(matches!(posted.status(), Status::InProgress { .. }));
        posted.cancel();
        let got = posted.done().await;
        assert!(matches!(got, Err(Error::Cancelled)), "{got:?}");
        assert!(matches!(posted.status(), Status::Failed(Error::Cancelled)));
        left_alone(&d).await;
        let late = ReqOpts::new(Duration::from_millis(50));
        let req = a.request(Side::Local(s.descs()), Side::Local(d.descs()), late);
        let got = req.unwrap().post().unwrap().done().await;
        assert!(matches!(got, Err(Error::Deadline)), "{got:?}");
        left_alone(&d).await;
    }

    fn small(name: &str) -> Agent {
        let cfg = AgentConfig {
            listen: Some("127.0.0.1:0".into()),
            threads_per_node: 2,
            ..AgentConfig::default()
        };
        Agent::new(name, cfg).unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pinned_pool_is_placed_on_its_node_and_a_read_lands_in_it_piece_by_piece() {
        let (src, dst) = (small("src"), small("dst"));
        let node = dst.topology().nodes()[0].id;
        let pinned = dst
            .alloc_pinned(8 << 20, 2 << 20, Some(node), None)
            .unwrap();
        assert_eq!((pinned.kind(), pinned.len()), (MemKind::Pinned, 8 << 20));
        // Faulted in on its node before it was handed out.
        assert_eq!(pinned.numa_node(), Some(node));
        let want = pattern(6 << 20, 8);
        let from = src.register_vec(want.clone());
        let grant = src
            .expose(&cut(&from, 2 << 20, true), ExposeOpts::read(T))
            .unwrap();
        let peer = dst.load_remote(&src.local_meta()).unwrap();
        let into = DescList(
            (0..3)
                .map(|i| pinned.desc(i * (2 << 20), 2 << 20))
                .collect(),
        );
        let req = dst.request(
            Side::Remote(peer, grant),
            Side::Local(into),
            ReqOpts::new(T),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&pinned)[..6 << 20] == want[..]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn moves_within_the_process_are_copied_in_parts_in_any_order_and_checked() {
        let a = small("a");
        let n = 20 << 20;
        let want = pattern(n, 9);
        let src = a.register_vec(want.clone());
        let pinned = a.alloc_pinned(n as u64, 4 << 20, None, None).unwrap();
        // Adjacent descriptors, one run, checked by their CRCs.
        let local = |r: &Region, crcs| Side::Local(cut(r, 4 << 20, crcs));
        let req = a.request(local(&src, true), local(&pinned, false), ReqOpts::new(T));
        let posted = req.unwrap().post().unwrap();
        assert_eq!(posted.done().await.unwrap().bytes, n as u64);
        assert!(matches!(posted.status(), Status::Done(_)));
        assert!(bytes_of(&pinned) == want);
        // In a part per worker of the source's node, 2, each part's copy timed.
        let parts = a.stats().memcpy_parts;
        let sum = |f: fn(&PartTimes) -> u64| parts.iter().map(|(_, t)| f(t)).sum::<u64>();
        assert_eq!(
            (sum(|t| t.parts), sum(|t| t.bytes)),
            (2, n as u64),
            "{parts:?}"
        );
        assert!(parts.iter().all(|(_, t)| t.seconds > 0.0), "{parts:?}");
        // Back into pageable memory, the descriptors in reverse.
        let back = a.register_vec(vec![0; n]);
        let rev = |r: &Region| {
            Side::Local(DescList(
                cut(r, 4 << 20, false).0.into_iter().rev().collect(),
            ))
        };
        let req = a.request(rev(&pinned), rev(&back), ReqOpts::new(T));
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&back) == want);
        // A corrupt sum fails the move.
        let mut bad = cut(&src, 4 << 20, true);
        bad.0[2].sum = Some(Sum::Crc32c(0));
        let req = a.request(Side::Local(bad), local(&back, false), ReqOpts::new(T));
        let got = req.unwrap().post().unwrap().done().await;
        assert!(
            matches!(got, Err(Error::Integrity { desc: 2, .. })),
            "{got:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn no_descriptor_crosses_a_pinned_piece() {
        let a = small("a");
        let pinned = a.alloc_pinned(4 << 20, 1 << 20, None, None).unwrap();
        let expose = |d: Desc| a.expose(&DescList(vec![d]), ExposeOpts::read(T));
        expose(pinned.desc(1 << 20, 1 << 20)).unwrap();
        let e = expose(pinned.desc((1 << 20) - 1, 2)).err().unwrap();
        assert!(
            matches!(&e, Error::Invalid(m) if m.contains("crosses")),
            "{e:?}"
        );
        // A foreign pinned buffer is one piece, or as many as it says.
        let mut buf = vec![0u8; 8192];
        let piece = HostKind::Pinned { piece: 4096 };
        // SAFETY: `buf` outlives the region, which no request uses.
        let foreign = unsafe { a.register_host(buf.as_mut_ptr(), 8192, piece, Box::new(())) };
        let foreign = foreign.unwrap();
        assert_eq!(foreign.kind(), MemKind::Pinned);
        assert!(expose(foreign.desc(4000, 200)).is_err());
        expose(foreign.desc(4096, 4096)).unwrap();
        let none = HostKind::Pinned { piece: 0 };
        // SAFETY: as above.
        let e = unsafe { a.register_host(buf.as_mut_ptr(), 8192, none, Box::new(())) };
        assert!(matches!(e, Err(Error::Invalid(_))));
        drop(foreign);
        // Sizes a pool cannot serve.
        let e = a.alloc_pinned(3 << 20, 2 << 20, None, None).err().unwrap();
        assert!(matches!(e, Error::Invalid(_)), "{e:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_post_past_the_agents_admission_is_busy_until_one_ends() {
        let (a, s, d) = scribbled(1);
        let plan = || {
            let req = a.request(
                Side::Local(s.descs()),
                Side::Local(d.descs()),
                ReqOpts::new(T),
            );
            req.unwrap()
        };
        let (req, other) = (plan(), plan());
        let first = req.post().unwrap();
        let Err(e) = other.post() else {
            panic!("a post past admission is refused");
        };
        assert!(matches!(&e, Error::Busy(m) if m == TOO_MANY_POSTED), "{e}");
        first.cancel();
        let _ = first.done().await;
        let second = other.post().unwrap();
        second.cancel();
        let _ = second.done().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_repost_of_a_request_in_flight_is_busy_until_its_post_ends() {
        let (a, s, d) = scribbled(8);
        let req = a.request(
            Side::Local(s.descs()),
            Side::Local(d.descs()),
            ReqOpts::new(T),
        );
        let req = req.unwrap();
        let first = req.post().unwrap();
        let Err(e) = req.post() else {
            panic!("a repost while a post is in flight is refused");
        };
        assert_eq!(e.kind(), "busy", "{e}");
        assert!(e.to_string().contains("has a post in flight"), "{e}");
        first.cancel();
        let _ = first.done().await;
        let second = req.post().unwrap();
        second.cancel();
        let _ = second.done().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn read_only_memory_is_a_source_and_never_a_destination() {
        let a = small("a");
        let want = pattern(8192, 15);
        // SAFETY: `want` outlives the region, and nothing writes it.
        let ro = unsafe { a.register_host_readonly(want.as_ptr(), 8192, Box::new(())) };
        let into = a.register_vec(vec![0; 8192]);
        let req = a.request(
            Side::Local(ro.descs()),
            Side::Local(into.descs()),
            ReqOpts::new(T),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&into) == want);
        let back = a.request(
            Side::Local(into.descs()),
            Side::Local(ro.descs()),
            ReqOpts::new(T),
        );
        assert!(matches!(back, Err(Error::Invalid(m)) if m.contains("read-only")));
        let write = a.expose(&ro.descs(), ExposeOpts::write(T));
        assert!(matches!(write, Err(Error::Invalid(m)) if m.contains("read-only")));
        a.expose(&ro.descs(), ExposeOpts::read(T)).unwrap();
    }

    /// A device's memory in a test: bytes a [`FakeDevice`] backend alone moves.
    struct DeviceMem(Mutex<Vec<u8>>);

    fn device_mem(s: &Span) -> Option<&Mutex<Vec<u8>>> {
        s.owner().downcast_ref::<DeviceMem>().map(|d| &d.0)
    }

    /// Moves between pinned memory and [`DeviceMem`], summing what lands in it as the device
    /// checksum of its uint32 words, and records the regions it is told of and the moves it
    /// makes. One made `allocating` allocates the agent's pinned memory for each device, and
    /// records each allocation.
    #[derive(Default)]
    struct FakeDevice {
        told: Mutex<Vec<(&'static str, u64, MemKind)>>,
        /// Reports no device sums.
        unsummed: AtomicBool,
        /// Each move's source and destination region, in the order made.
        moved: Mutex<Vec<(u64, u64)>>,
        /// The address and bytes of each move's pinned side and the device of its device side,
        /// in the order made.
        pinned: Mutex<Vec<(usize, u64, Option<u32>)>>,
        allocating: bool,
        /// The address and bytes of each allocation of pinned memory, and the device it is for.
        allocated: Mutex<Vec<(usize, u64, Option<u32>)>>,
    }

    const DEVICE_PAIRS: [Pair; 2] = [
        Pair::Local(MemKind::Pinned, MemKind::Device),
        Pair::Local(MemKind::Device, MemKind::Pinned),
    ];

    impl Backend for FakeDevice {
        fn name(&self) -> &str {
            "fake-device"
        }

        fn pairs(&self) -> &[Pair] {
            &DEVICE_PAIRS
        }

        fn allocates(&self) -> bool {
            self.allocating
        }

        fn alloc_pinned(
            &self,
            bytes: u64,
            node: Option<u32>,
            device: u32,
        ) -> Result<(usize, Box<dyn std::any::Any + Send + Sync>)> {
            let pool = Pool::new(bytes as usize, bytes as usize, node)?;
            let allocation = (pool.addr(), bytes, Some(device));
            self.allocated.lock().unwrap().push(allocation);
            Ok((pool.addr(), Box::new(pool)))
        }

        fn register(&self, r: &RegionInfo, _owner: &(dyn std::any::Any + Send + Sync)) {
            self.told.lock().unwrap().push(("register", r.id, r.kind));
        }

        fn deregister(&self, r: &RegionInfo) {
            self.told.lock().unwrap().push(("deregister", r.id, r.kind));
        }

        fn post(&self, batch: Batch, done: Completion) {
            for (i, m) in batch.moves.iter().enumerate() {
                let Source::Local(src) = &m.src else {
                    unreachable!()
                };
                (self.moved.lock().unwrap()).push((src.region(), m.dst.region()));
                let (pinned, device) = if src.kind() == MemKind::Pinned {
                    (src, &m.dst)
                } else {
                    (&m.dst, src)
                };
                let moved = (pinned.ptr() as usize, pinned.len(), device.device());
                self.pinned.lock().unwrap().push(moved);
                let at = |s: &Span| s.offset() as usize..(s.offset() + s.len()) as usize;
                if let Some(device) = device_mem(&m.dst) {
                    // SAFETY: the move's source, which nothing writes meanwhile.
                    let bytes = unsafe { src.bytes() };
                    device.lock().unwrap()[at(&m.dst)].copy_from_slice(bytes);
                    if !self.unsummed.load(Ordering::Relaxed) {
                        let word = m.dst.offset() / 4;
                        done.device_summed(i, crate::sums::run_sum(bytes, 4, &[word]));
                    }
                } else {
                    let device = device_mem(src).expect("one side is the device's");
                    let device = device.lock().unwrap();
                    // SAFETY: the move's destination, which only this batch writes.
                    unsafe { m.dst.bytes_mut() }.copy_from_slice(&device[at(src)]);
                }
                done.landed(m.dst.len());
            }
            done.done(Ok(()));
        }

        fn cancel(&self, _batch: BatchId) {}
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn device_memory_moves_through_its_backend_checked_by_the_sums_it_takes_where_bytes_land()
    {
        let a = small("a");
        let before = a.alloc_pinned(1 << 20, 1 << 20, None, None).unwrap();
        let device = Arc::new(FakeDevice::default());
        a.add_backend(device.clone());
        let n = 64 << 10;
        let mem = Box::new(DeviceMem(Mutex::new(vec![0; n])));
        let hbm = a.register_device(n as u64, 0, None, mem);
        assert_eq!(hbm.kind(), MemKind::Device);
        let want = pattern(n, 14);
        let pinned = a.alloc_pinned(n as u64, n as u64, None, None).unwrap();
        // SAFETY: the pool's memory, which no request uses yet.
        unsafe { std::slice::from_raw_parts_mut(pinned.0.mem.addr as *mut u8, n) }
            .copy_from_slice(&want);
        // Up in two descriptors, each with the device checksum of its words where they land.
        let half = (n / 2) as u64;
        let halves = |r: &Region| DescList(vec![r.desc(0, half), r.desc(half, half)]);
        let summed = || {
            let mut d = halves(&hbm);
            for x in &mut d.0 {
                let words = &want[x.offset as usize..(x.offset + half) as usize];
                x.sum = Some(Sum::Device(crate::sums::run_sum(words, 4, &[x.offset / 4])));
            }
            d
        };
        let up = |dst: DescList| {
            let src = Side::Local(halves(&pinned));
            a.request(src, Side::Local(dst), ReqOpts::new(T))
        };
        up(summed()).unwrap().post().unwrap().done().await.unwrap();
        // Back down into another pool.
        let down = a.alloc_pinned(n as u64, n as u64, None, None).unwrap();
        let req = a.request(
            Side::Local(hbm.descs()),
            Side::Local(down.descs()),
            ReqOpts::new(T),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&down) == want);
        // A device sum other than the one taken where the bytes landed fails the move.
        let mut bad = summed();
        bad.0[1].sum = Some(Sum::Device([1, 2]));
        let got = up(bad).unwrap().post().unwrap().done().await;
        assert!(
            matches!(
                got,
                Err(Error::Integrity {
                    desc: 1,
                    expected: Sum::Device([1, 2]),
                    ..
                })
            ),
            "{got:?}"
        );
        // So does a landing the backend did not sum.
        device.unsummed.store(true, Ordering::Relaxed);
        let got = up(summed()).unwrap().post().unwrap().done().await;
        assert!(matches!(got, Err(Error::Backend { .. })), "{got:?}");
        // A CRC-32C is not checked in device memory, and device memory is granted for one read
        // only.
        let mut crc = halves(&hbm);
        crc.0[0].sum = Some(Sum::Crc32c(0));
        let got = up(crc);
        assert!(matches!(got, Err(Error::Invalid(m)) if m.contains("CRC-32C")));
        let mut twice = ExposeOpts::read(T);
        twice.uses = 2;
        let got = a.expose(&hbm.descs(), twice);
        assert!(matches!(got, Err(Error::Invalid(m)) if m.contains("device memory")));
        // The backend was told of each region of a kind it moves, the ones registered before it
        // too, and is told again of each once its memory goes.
        let ids = [before.id().0, hbm.id().0, pinned.id().0, down.id().0];
        let host = a.register_vec(vec![0; 16]);
        drop((before, hbm, pinned, down, host));
        // A request's task lets its plan go just after the request ends.
        let deadline = Instant::now() + T;
        while device.told.lock().unwrap().len() < 2 * ids.len() {
            assert!(
                Instant::now() < deadline,
                "{:?}",
                device.told.lock().unwrap()
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let told = device.told.lock().unwrap().clone();
        let kinds = [
            MemKind::Pinned,
            MemKind::Device,
            MemKind::Pinned,
            MemKind::Pinned,
        ];
        let registered: Vec<_> = ids
            .iter()
            .zip(kinds)
            .map(|(&id, k)| ("register", id, k))
            .collect();
        assert_eq!(told[..4], registered[..]);
        let mut gone: Vec<_> = told[4..].to_vec();
        gone.sort_by_key(|t| t.1);
        let deregistered: Vec<_> = ids
            .iter()
            .zip(kinds)
            .map(|(&id, k)| ("deregister", id, k))
            .collect();
        assert_eq!(gone, deregistered);
    }

    /// The backends of a request's hops, in order.
    fn hop_backends(report: &Report) -> Vec<String> {
        report.hops.iter().map(|h| h.backend.clone()).collect()
    }

    /// Whether `nbytes` at `at`, moved to or from device `device`, lie in one of `ranges`, each an
    /// address, its bytes and the device it was allocated for.
    fn within(ranges: &[(usize, u64, Option<u32>)], moved: (usize, u64, Option<u32>)) -> bool {
        let (at, nbytes, device) = moved;
        let end = at + nbytes as usize;
        let holds = |&(a, n, d): &(usize, u64, Option<u32>)| {
            a <= at && end <= a + n as usize && d == device
        };
        ranges.iter().any(holds)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pinned_memory_a_backend_did_not_allocate_for_a_device_moves_through_one_it_did() {
        let a = small("a");
        let n = 1 << 16;
        let early = a.alloc_pinned(n as u64, n as u64, None, None).unwrap();
        let device = Arc::new(FakeDevice {
            allocating: true,
            ..FakeDevice::default()
        });
        a.add_backend(device.clone());
        // From the backend's adding, a pool for a device is the backend's memory for it, and a
        // pool for none the agent's own.
        let pool = a.alloc_pinned(n as u64, n as u64, None, Some(0)).unwrap();
        let own = a.alloc_pinned(n as u64, n as u64, None, None).unwrap();
        assert_eq!(
            *device.allocated.lock().unwrap(),
            [(pool.0.mem.addr, n as u64, Some(0))]
        );
        let mut buf = vec![0u8; n];
        let piece = HostKind::Pinned { piece: n as u64 };
        // SAFETY: `buf` outlives the region, which only this test's requests use.
        let foreign = unsafe { a.register_host(buf.as_mut_ptr(), n as u64, piece, Box::new(())) };
        let foreign = foreign.unwrap();
        let mem = || Box::new(DeviceMem(Mutex::new(vec![0; n])));
        let hbm = [
            a.register_device(n as u64, 0, None, mem()),
            a.register_device(n as u64, 1, None, mem()),
        ];
        let zeros = vec![0; n];
        // Each case's device, and whether it moves through a ring: all but the pool to and from
        // the device it was allocated for.
        let cases = [
            (&pool, 0, false),
            (&pool, 1, true),
            (&own, 0, true),
            (&early, 0, true),
            (&foreign, 0, true),
        ];
        for (i, (pinned, d, ring)) in cases.into_iter().enumerate() {
            let hbm = &hbm[d];
            let want = pattern(n, 40 + i as u64);
            write_at(pinned, 0, &want);
            let up = a.request(
                Side::Local(pinned.descs()),
                Side::Local(device_summed(hbm.descs(), &want)),
                chunked(T, 1 << 14),
            );
            let report = up.unwrap().post().unwrap().done().await.unwrap();
            let hops = if ring {
                vec!["memcpy", "fake-device"]
            } else {
                vec!["fake-device"]
            };
            assert_eq!(hop_backends(&report), hops, "{i}");
            assert!(device_bytes(hbm) == want, "{i}");
            write_at(pinned, 0, &zeros);
            let down = a.request(
                Side::Local(hbm.descs()),
                Side::Local(pinned.descs()),
                chunked(T, 1 << 14),
            );
            let report = down.unwrap().post().unwrap().done().await.unwrap();
            let hops: Vec<&str> = hops.into_iter().rev().collect();
            assert_eq!(hop_backends(&report), hops, "{i}");
            assert!(bytes_of(pinned) == want, "{i}");
        }
        // Every move of a device touched memory the backend allocated for that device: the pool,
        // or the device's one ring.
        let allocated = device.allocated.lock().unwrap().clone();
        let pinned = device.pinned.lock().unwrap().clone();
        assert!(
            !pinned.is_empty() && pinned.iter().all(|&s| within(&allocated, s)),
            "{pinned:?} {allocated:?}"
        );
        let rings: Vec<Option<u32>> = allocated[1..].iter().map(|&(_, _, d)| d).collect();
        assert_eq!(rings, [Some(1), Some(0)]);
        // A ring named for a device's moves is memory the backend allocated for that device.
        let named = |ring: &Region, d: usize| {
            let mut opts = chunked(T, 1 << 14);
            opts.ring = Some(ring.id());
            let to = Side::Local(hbm[d].descs());
            a.request(Side::Local(foreign.descs()), to, opts)
        };
        for (ring, d) in [(&early, 0), (&own, 0), (&pool, 1)] {
            let got = named(ring, d).err();
            assert!(
                matches!(&got, Some(Error::Invalid(m)) if m.contains("ring")),
                "{got:?}"
            );
        }
        let req = named(&pool, 0).unwrap();
        req.post().unwrap().done().await.unwrap();
        drop((req, foreign));
    }

    /// An agent of `name` listening on localhost, with a [`FakeDevice`] backend, and a device
    /// region of `n` bytes of zeros.
    fn with_device(name: &str, n: usize) -> (Agent, Region) {
        let a = small(name);
        a.add_backend(Arc::new(FakeDevice::default()));
        let mem = Box::new(DeviceMem(Mutex::new(vec![0; n])));
        let hbm = a.register_device(n as u64, 0, None, mem);
        (a, hbm)
    }

    /// `region`'s bytes, if it is a [`FakeDevice`]'s.
    fn device_bytes(region: &Region) -> Vec<u8> {
        let mem = region.0.mem.owner.downcast_ref::<DeviceMem>().unwrap();
        mem.0.lock().unwrap().clone()
    }

    /// `descs` with the device checksum of `bytes` at each, its words at their index.
    fn device_summed(descs: DescList, bytes: &[u8]) -> DescList {
        let at = |d: &Desc| &bytes[d.offset as usize..(d.offset + d.len) as usize];
        let summed = |d: Desc| Desc {
            sum: Some(Sum::Device(crate::sums::run_sum(
                at(&d),
                4,
                &[d.offset / 4],
            ))),
            ..d
        };
        DescList(descs.0.into_iter().map(summed).collect())
    }

    fn chunked(timeout: Duration, chunk: u64) -> ReqOpts {
        let mut opts = ReqOpts::new(timeout);
        opts.chunk_bytes = Some(chunk);
        opts
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pair_no_backend_moves_runs_through_a_ring_checked_where_each_descriptor_lands() {
        let n = (5 << 16) + (3 << 14);
        let (a, hbm) = with_device("a", n);
        let want = pattern(n, 16);
        let src = a.register_vec(want.clone());
        // Two descriptors of several chunks each, the last chunk of each shorter.
        let half = (n / 2) as u64;
        let two = |r: &Region| DescList(vec![r.desc(0, half), r.desc(half, half)]);
        let up = a.request(
            Side::Local(two(&src)),
            Side::Local(device_summed(two(&hbm), &want)),
            chunked(T, 1 << 16),
        );
        let report = up.unwrap().post().unwrap().done().await.unwrap();
        assert_eq!(report.bytes, n as u64);
        assert!(device_bytes(&hbm) == want);
        // Back into pageable memory through the ring, checked by CRCs where it lands.
        let back = a.register_vec(vec![0; n]);
        let to = DescList(
            two(&back)
                .0
                .into_iter()
                .zip(cut(&src, half, true).0)
                .map(|(d, s)| Desc { sum: s.sum, ..d })
                .collect(),
        );
        let down = a.request(Side::Local(two(&hbm)), Side::Local(to), chunked(T, 1 << 16));
        down.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&back) == want);
        // A file into device memory.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.bin");
        std::fs::write(&path, pattern(n, 17)).unwrap();
        let file = a
            .register_file(&path, n as u64, FileMode::default())
            .unwrap();
        let req = a.request(
            Side::Local(file.descs()),
            Side::Local(hbm.descs()),
            chunked(T, 1 << 16),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(device_bytes(&hbm) == pattern(n, 17));
        // A device sum other than the one of its descriptor's chunks fails the request by it.
        let mut bad = device_summed(two(&hbm), &want);
        bad.0[1].sum = Some(Sum::Device([3, 4]));
        let req = a.request(
            Side::Local(two(&src)),
            Side::Local(bad),
            chunked(T, 1 << 16),
        );
        let got = req.unwrap().post().unwrap().done().await;
        assert!(
            matches!(got, Err(Error::Integrity { desc: 1, .. })),
            "{got:?}"
        );
        // A CRC-32C of a descriptor bound for device memory is checked where its chunks land in
        // their slots.
        let mut crc = cut(&src, half, true);
        let req = a.request(
            Side::Local(crc.clone()),
            Side::Local(two(&hbm)),
            chunked(T, 1 << 16),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(device_bytes(&hbm) == want);
        let Some(Sum::Crc32c(c)) = crc.0[0].sum else {
            unreachable!()
        };
        crc.0[0].sum = Some(Sum::Crc32c(c ^ 1));
        let req = a.request(
            Side::Local(crc),
            Side::Local(two(&hbm)),
            chunked(T, 1 << 16),
        );
        let got = req.unwrap().post().unwrap().done().await;
        assert!(
            matches!(got, Err(Error::Integrity { desc: 0, .. })),
            "{got:?}"
        );
        // A chunk is a multiple of 4 KiB.
        let refused = |r: Result<Req>, what: &str| match r {
            Err(Error::Invalid(m)) => assert!(m.contains(what), "{m}"),
            r => panic!("{:?}", r.err()),
        };
        refused(
            a.request(
                Side::Local(src.descs()),
                Side::Local(hbm.descs()),
                chunked(T, 1000),
            ),
            "4 KiB",
        );
        let none = a.request(
            Side::Local(src.descs()),
            Side::Local(src.descs()),
            ReqOpts::new(T),
        );
        assert!(none.is_ok(), "a pair a backend moves needs no ring");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_report_gives_each_hops_batches_bytes_and_seconds_and_the_rings_waits() {
        let n = 4 << 16;
        let (a, hbm) = with_device("a", n);
        let src = a.register_vec(pattern(n, 21));
        let host = a.register_vec(vec![0; n]);
        // One backend's batch, and no ring.
        let req = a.request(
            Side::Local(src.descs()),
            Side::Local(host.descs()),
            ReqOpts::new(T),
        );
        let report = req.unwrap().post().unwrap().done().await.unwrap();
        assert_eq!(report.hops.len(), 1, "{:?}", report.hops);
        let hop = &report.hops[0];
        assert_eq!(
            (hop.backend.as_str(), hop.batches, hop.bytes),
            ("memcpy", 1, n as u64)
        );
        assert!(hop.seconds > 0.0 && report.ring_wait_s == 0.0, "{report:?}");
        // Four chunks through a ring of one slot: a batch of each hop a chunk, and every chunk
        // after the first waits for the slot.
        let ring = a.alloc_pinned(1 << 16, 1 << 16, None, None).unwrap();
        let mut opts = chunked(T, 1 << 16);
        opts.ring = Some(ring.id());
        let req = a.request(Side::Local(src.descs()), Side::Local(hbm.descs()), opts);
        let report = req.unwrap().post().unwrap().done().await.unwrap();
        let hops: Vec<_> = (report.hops.iter())
            .map(|h| (h.backend.as_str(), h.batches, h.bytes))
            .collect();
        assert_eq!(
            hops,
            [("memcpy", 4, n as u64), ("fake-device", 4, n as u64)]
        );
        assert!(report.hops.iter().all(|h| h.seconds > 0.0), "{report:?}");
        assert!(report.ring_wait_s > 0.0, "{report:?}");
        // A read of a peer's grant over tcp: its one hop is tcp's.
        let remote = small("remote");
        let from = remote.register_vec(pattern(n, 22));
        let grant = remote.expose(&from.descs(), ExposeOpts::read(T)).unwrap();
        let read = Side::Remote(peer_of(&a, &remote, true), grant);
        let req = a.request(read, Side::Local(host.descs()), ReqOpts::new(T));
        let report = req.unwrap().post().unwrap().done().await.unwrap();
        let hops: Vec<_> = report.hops.iter().map(|h| h.backend.as_str()).collect();
        assert_eq!(hops, ["tcp"]);
        assert!(bytes_of(&host) == pattern(n, 22));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn moves_into_device_memory_shorter_than_the_gather_bound_share_slots_up_to_it() {
        let (blocks, block) = (600usize, 4096usize);
        let (a, hbm) = with_device("a", blocks * block);
        // Blocks at twice their length apart: no two follow on, so each is a move of its own.
        let all = pattern(2 * blocks * block, 31);
        let src = a.register_vec(all.clone());
        let apart = |len: usize, count: usize| {
            let descs = (0..count).map(|i| src.desc((2 * i * len) as u64, len as u64));
            DescList(descs.collect())
        };
        let want: Vec<u8> = (0..blocks)
            .flat_map(|i| all[2 * i * block..(2 * i + 1) * block].to_vec())
            .collect();
        let dst = cut(&hbm, block as u64, false);
        let req = a.request(
            Side::Local(apart(block, blocks)),
            Side::Local(dst),
            ReqOpts::new(T),
        );
        let report = req.unwrap().post().unwrap().done().await.unwrap();
        assert!(device_bytes(&hbm) == want);
        // 600 blocks of 4 KiB, 256 to a slot of the bound: three batches of each hop, not 600.
        let hops: Vec<_> = (report.hops.iter())
            .map(|h| (h.backend.as_str(), h.batches, h.bytes))
            .collect();
        let bytes = (blocks * block) as u64;
        assert_eq!(hops, [("memcpy", 3, bytes), ("fake-device", 3, bytes)]);
        // Moves of the bound or more are a chunk each.
        let big = GATHER_BYTES as usize;
        let (a, hbm) = with_device("b", 4 * big);
        let src = a.register_vec(pattern(8 * big, 32));
        let spread = DescList(
            (0..4)
                .map(|i| src.desc((2 * i * big) as u64, big as u64))
                .collect(),
        );
        let dst = cut(&hbm, big as u64, false);
        let req = a.request(Side::Local(spread), Side::Local(dst), ReqOpts::new(T));
        let report = req.unwrap().post().unwrap().done().await.unwrap();
        let hops: Vec<_> = (report.hops.iter())
            .map(|h| (h.backend.as_str(), h.batches))
            .collect();
        assert_eq!(hops, [("memcpy", 4), ("fake-device", 4)]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_named_ring_of_one_slot_carries_every_chunk_in_turn() {
        let n = 4 << 16;
        let (a, hbm) = with_device("a", n);
        let want = pattern(n, 18);
        let src = a.register_vec(want.clone());
        let ring = a.alloc_pinned(1 << 16, 1 << 16, None, None).unwrap();
        let mut opts = chunked(T, 1 << 16);
        opts.ring = Some(ring.id());
        let req = a.request(Side::Local(src.descs()), Side::Local(hbm.descs()), opts);
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(device_bytes(&hbm) == want);
        // The ring's one slot holds the last chunk it carried.
        assert!(bytes_of(&ring) == want[(3 << 16)..]);
        // A ring is pinned memory with a slot of a chunk.
        let mut opts = chunked(T, 2 << 16);
        opts.ring = Some(ring.id());
        let got = a.request(Side::Local(src.descs()), Side::Local(hbm.descs()), opts);
        assert!(matches!(got, Err(Error::Invalid(m)) if m.contains("no slot")));
    }

    /// The CRC-32C of piece `i` of `bytes`, in pieces of `piece` bytes.
    fn crc_of_piece(bytes: &[u8], piece: u64, i: usize) -> Sum {
        let at = i * piece as usize;
        Sum::Crc32c(crc32c::crc32c(&bytes[at..at + piece as usize]))
    }

    /// A peer's host memory in descriptors of `piece` bytes with no sums, granted pending and
    /// armed with `sums`, one a descriptor, as a stage arms its pieces.
    fn armed_with(remote: &Agent, bytes: &[u8], piece: u64, sums: &[Sum]) -> (Region, Grant) {
        let from = remote.register_vec(bytes.to_vec());
        let grant = remote
            .expose(&cut(&from, piece, false), pending(T))
            .unwrap();
        let armed: Vec<(usize, Sum)> = sums.iter().copied().enumerate().collect();
        remote.landed_summed(&grant, &armed).unwrap();
        (from, grant)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_piece_armed_with_another_crc_read_through_a_ring_fails_the_read_and_never_lands() {
        let piece = 1u64 << 16;
        let n = 3 * piece as usize;
        let (local, hbm) = with_device("local", n);
        let remote = small("remote");
        let want = pattern(n, 49);
        let crc = |i: usize| crc_of_piece(&want, piece, i);
        let bad = Sum::Crc32c(7);
        let (_from, grant) = armed_with(&remote, &want, piece, &[crc(0), bad, crc(2)]);
        let peer = peer_of(&local, &remote, true);
        let into = cut(&hbm, piece, false);
        let read = Side::Remote(peer.clone(), grant);
        let req = local.request(read, Side::Local(into), chunked(T, piece));
        let got = req.unwrap().post().unwrap().done().await;
        let want_err = Error::Integrity {
            desc: 1,
            expected: bad,
            got: crc(1),
        };
        let failed = got.as_ref().err().map(ToString::to_string);
        assert_eq!(failed, Some(want_err.to_string()), "{got:?}");
        // The corrupt piece was checked in its slot, before it was put on the device.
        let landed = device_bytes(&hbm);
        let second = &landed[piece as usize..2 * piece as usize];
        assert!(second.iter().all(|&b| b == 0), "the corrupt piece landed");
        // A piece of two chunks, armed with another CRC, fails the read once both have passed
        // their slots.
        let two = &want[..2 * piece as usize];
        let (_from, whole) = armed_with(&remote, two, 2 * piece, &[bad]);
        let into = cut(&hbm, 2 * piece, false);
        let into = DescList(into.0[..1].to_vec());
        let read = Side::Remote(peer, whole);
        let req = local.request(read, Side::Local(into), chunked(T, piece));
        let got = req.unwrap().post().unwrap().done().await;
        assert!(
            matches!(got, Err(Error::Integrity { desc: 0, .. })),
            "{got:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_of_pieces_through_a_ring_lands_them_and_reports_their_armed_sums() {
        let piece = 1u64 << 16;
        let n = 3 * piece as usize;
        let (local, hbm) = with_device("local", n);
        let remote = small("remote");
        let want = pattern(n, 50);
        let crc = |i: usize| crc_of_piece(&want, piece, i);
        // The last piece is armed with a device checksum alone, as with CRCs off: reported for
        // the caller to check on its device.
        let dsum = Sum::Device([5, 6]);
        let (_from, grant) = armed_with(&remote, &want, piece, &[crc(0), crc(1), dsum]);
        let peer = peer_of(&local, &remote, true);
        let into = cut(&hbm, piece, false);
        let read = Side::Remote(peer, grant);
        let req = local.request(read, Side::Local(into), chunked(T, piece));
        let report = req.unwrap().post().unwrap().done().await.unwrap();
        assert!(device_bytes(&hbm) == want);
        assert_eq!(
            report.armed_sums,
            vec![Some(crc(0)), Some(crc(1)), Some(dsum)]
        );
        // A read of a grant whose arms carry no sums reports none.
        let from = remote.register_vec(want.clone());
        let plain = remote.expose(&cut(&from, piece, false), ExposeOpts::read(T));
        let plain = plain.unwrap();
        let peer = peer_of(&local, &remote, true);
        let into = cut(&hbm, piece, false);
        let read = Side::Remote(peer, plain);
        let req = local.request(read, Side::Local(into), chunked(T, piece));
        let report = req.unwrap().post().unwrap().done().await.unwrap();
        assert_eq!(report.armed_sums, vec![None; 3]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_peers_host_memory_lands_in_device_memory_and_device_memory_is_lent_to_peers() {
        let n = 3 << 16;
        let (local, hbm) = with_device("local", n);
        let (remote, far) = with_device("remote", n);
        // A peer's host memory, read over tcp into local device memory through the ring.
        let want = pattern(n, 19);
        let from = remote.register_vec(want.clone());
        let grant = remote
            .expose(&cut(&from, 1 << 16, true), ExposeOpts::read(T))
            .unwrap();
        let peer = peer_of(&local, &remote, true);
        let read = Side::Remote(peer.clone(), grant);
        let into = device_summed(cut(&hbm, 1 << 16, false), &want);
        let req = local.request(read, Side::Local(into), chunked(T, 1 << 16));
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(device_bytes(&hbm) == want);
        // The peer's device memory, lent over tcp chunk by chunk, into local pageable memory and
        // into local device memory.
        let theirs = pattern(n, 20);
        far.0
            .mem
            .owner
            .downcast_ref::<DeviceMem>()
            .unwrap()
            .0
            .lock()
            .unwrap()
            .copy_from_slice(&theirs);
        let host = local.register_vec(vec![0; n]);
        for dst in [&host, &hbm] {
            let lent = remote
                .expose(&cut(&far, 1 << 16, false), ExposeOpts::read(T))
                .unwrap();
            let read = Side::Remote(peer.clone(), lent);
            let req = local.request(
                read,
                Side::Local(cut(dst, 1 << 16, false)),
                chunked(T, 1 << 16),
            );
            req.unwrap().post().unwrap().done().await.unwrap();
        }
        assert!(bytes_of(&host) == theirs);
        assert!(device_bytes(&hbm) == theirs);
        // A write of local device memory into a peer's grant of its host memory.
        let target = remote.register_vec(vec![0; n]);
        let wgrant = remote
            .expose(&cut(&target, 1 << 16, false), ExposeOpts::write(T))
            .unwrap();
        let write = Side::Remote(peer_of(&local, &remote, true), wgrant);
        let req = local.request(
            Side::Local(cut(&hbm, 1 << 16, false)),
            write,
            ReqOpts::new(T),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&target) == theirs);
        // A grant of device memory is one read over tcp, revoked as any other.
        let mut twice = ExposeOpts::read(T);
        twice.uses = 2;
        assert!(remote.expose(&far.descs(), twice).is_err());
        let revoked = remote
            .expose(&cut(&far, 1 << 16, false), ExposeOpts::read(T))
            .unwrap();
        assert!(remote.revoke(&revoked));
        let read = Side::Remote(peer.clone(), revoked);
        let req = local.request(
            read,
            Side::Local(cut(&host, 1 << 16, false)),
            ReqOpts::new(T),
        );
        let got = req.unwrap().post().unwrap().done().await;
        assert!(matches!(got, Err(Error::Revoked)), "{got:?}");
        let near = peer_of(&local, &remote, false);
        let lent = remote.expose(&far.descs(), ExposeOpts::read(T)).unwrap();
        let req = local.request(
            Side::Remote(near, lent),
            Side::Local(host.descs()),
            ReqOpts::new(T),
        );
        let got = req.unwrap().post().unwrap().done().await;
        assert!(
            matches!(&got, Err(Error::Invalid(m)) if m.contains("over tcp")),
            "{got:?}"
        );
    }

    /// Bytes of a ring request into a file: a whole number of chunks and a shorter last one.
    const INTO_FILE: usize = (3 << 16) + (5 << 12);

    /// A file of `INTO_FILE` bytes at `path`, registered for writes, that a ring request lands in.
    fn file_to_write(a: &Agent, path: &Path) -> Region {
        let write = FileMode {
            write: true,
            ..FileMode::default()
        };
        a.register_file(path, INTO_FILE as u64, write).unwrap()
    }

    /// `src` read into `dst`, a file, through a ring of 64 KiB chunks: each backend its hops ran
    /// on, and the bytes it moved.
    async fn into_file(a: &Agent, src: Side, dst: &Region) -> Vec<(String, usize)> {
        let req = a.request(src, Side::Local(dst.descs()), chunked(T, 1 << 16));
        let report = req.unwrap().post().unwrap().done().await.unwrap();
        assert_eq!(report.bytes, INTO_FILE as u64);
        let hops = report.hops.into_iter();
        hops.map(|h| (h.backend, h.bytes as usize)).collect()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_file_lands_in_another_file_through_a_ring() {
        let a = small("a");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("src.bin");
        let want = pattern(INTO_FILE, 40);
        std::fs::write(&path, &want).unwrap();
        let src = a.register_file(&path, INTO_FILE as u64, FileMode::default());
        let src = src.unwrap();
        let dst = file_to_write(&a, &dir.path().join("dst.bin"));
        let hops = into_file(&a, Side::Local(src.descs()), &dst).await;
        // Both hops ran on the disk backend.
        assert_eq!(hops, [("disk".into(), 2 * INTO_FILE)]);
        assert!(std::fs::read(dir.path().join("dst.bin")).unwrap() == want);
    }

    #[cfg(feature = "gcs")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_object_of_gcs_lands_in_a_file_through_a_ring() {
        use crate::object::fake::FakeGcs;
        let want = pattern(INTO_FILE, 41);
        let objects = HashMap::from([("p/o".to_string(), want.clone().into())]);
        let fake = FakeGcs::new(objects, |_: &str, _: usize, _: Duration| None);
        let a = with_fake_gcs(&fake);
        let object = a.register_object("gs://b/p/o", None).await.unwrap();
        let dir = tempfile::tempdir().unwrap();
        let dst = file_to_write(&a, &dir.path().join("dst.bin"));
        let hops = into_file(&a, Side::Local(object.descs()), &dst).await;
        let moved = |b: &str| (b.to_string(), INTO_FILE);
        assert_eq!(hops, [moved("object"), moved("disk")]);
        assert!(std::fs::read(dir.path().join("dst.bin")).unwrap() == want);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn without_crcs_at_land_wrong_crcs_land_from_peers_but_a_wrong_device_sum_fails() {
        let n = 3 << 16;
        let (local, remote) = (crc_at_land("local", false), listening("remote"));
        local.add_backend(Arc::new(FakeDevice::default()));
        let device = Box::new(DeviceMem(Mutex::new(vec![0; n])));
        let hbm = local.register_device(n as u64, 0, None, device);
        let want = pattern(n, 75);
        let from = remote.register_vec(want.clone());
        let peer = peer_of(&local, &remote, true);
        let read = |grant: Grant, into: DescList| {
            let from = Side::Remote(peer.clone(), grant);
            let req = local.request(from, Side::Local(into), chunked(T, 1 << 16));
            req.unwrap().post().unwrap()
        };
        // Descriptors whose CRC-32Cs are of other bytes, read over tcp into host memory, and
        // into device memory through the ring.
        let wrong = || {
            let descs = crcs_of(cut(&from, 1 << 16, false), &pattern(n, 76), 0);
            remote.expose(&descs, ExposeOpts::read(T)).unwrap()
        };
        let host = local.register_vec(vec![0; n]);
        let posted = read(wrong(), cut(&host, 1 << 16, false));
        posted.done().await.unwrap();
        assert!(bytes_of(&host) == want);
        let posted = read(wrong(), cut(&hbm, 1 << 16, false));
        posted.done().await.unwrap();
        assert!(device_bytes(&hbm) == want);
        // A read of copies whose grant's CRC-32Cs are of other bytes, over tcp and in process.
        let copied = pattern(COPIES * COPY as usize, 77);
        let (_rc, dc) = copy_of(&remote, &copied, &pattern(copied.len(), 78));
        for tcp in [true, false] {
            let g = remote.expose(&dc, ExposeOpts::read(T)).unwrap();
            let into = local.register_vec(vec![0; copied.len()]);
            let sources = vec![(peer_of(&local, &remote, tcp), g)];
            let posted = copies_into(&local, sources, &into, ReqOpts::new(T))
                .post()
                .unwrap();
            let report = posted.done().await.unwrap();
            assert!(bytes_of(&into) == copied, "tcp {tcp}");
            assert!(report.corrupt.is_empty(), "tcp {tcp}: {report:?}");
        }
        // A device checksum is checked where the bytes land in device memory.
        let mut descs = device_summed(cut(&from, 1 << 16, false), &want);
        descs.0[1].sum = Some(Sum::Device([1, 2]));
        let g = remote.expose(&descs, ExposeOpts::read(T)).unwrap();
        let got = read(g, cut(&hbm, 1 << 16, false)).done().await;
        assert!(
            matches!(
                got,
                Err(Error::Integrity {
                    desc: 1,
                    expected: Sum::Device([1, 2]),
                    ..
                })
            ),
            "{got:?}"
        );
        assert_eq!(local.stats().crc_s, 0.0);
    }

    /// An agent of `name` on a host of the sysfs tree at `sys`, with this host's CPUs.
    fn on_host(name: &str, sys: &Path) -> Agent {
        let cpus: Vec<usize> = (Topology::read().nodes().iter())
            .flat_map(|n| n.cpus.clone())
            .collect();
        let cfg = AgentConfig {
            threads_per_node: 2,
            ..AgentConfig::default()
        };
        Agent::with_topology(name, cfg, Topology::read_from(sys, &cpus)).unwrap()
    }

    /// This host's NUMA nodes, as a sysfs tree at `sys` gives them.
    fn this_hosts_nodes(sys: &Path) {
        for n in Topology::read().nodes() {
            let list: Vec<String> = n.cpus.iter().map(usize::to_string).collect();
            let at = sys.join(format!("devices/system/node/node{}/cpulist", n.id));
            crate::topology::fake::write(&at, &list.join(","));
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pool_defaults_to_the_tpus_node_and_is_refused_one_where_they_span_nodes() {
        let sys = tempfile::tempdir().unwrap();
        crate::topology::fake::v5p(sys.path());
        let a = on_host("a", sys.path());
        let e = a.alloc_pinned(1 << 20, 1 << 20, None, None).err().unwrap();
        assert!(
            matches!(&e, Error::Invalid(m) if m.contains("2 on node 0, 2 on node 1")),
            "{e:?}"
        );
        // A node named is the pool's.
        let p = a.alloc_pinned(1 << 20, 1 << 20, Some(0), None).unwrap();
        assert_eq!(p.0.mem.node.get(), Some(&0));
        // A device region is on the node it is registered on, else on none known.
        let owner = || Box::new(DeviceMem(Mutex::new(vec![0; 4096])));
        assert_eq!(
            a.register_device(4096, 0, Some(1), owner()).numa_node(),
            Some(1)
        );
        assert_eq!(a.register_device(4096, 1, None, owner()).numa_node(), None);
        // Where every TPU is on one node, a pool and a device region are on it by default.
        let one = tempfile::tempdir().unwrap();
        this_hosts_nodes(one.path());
        let node = Topology::read().nodes()[0].id as i32;
        crate::topology::fake::tpu(one.path(), "0000:00:03.0", node);
        crate::topology::fake::tpu(one.path(), "0000:00:04.0", node);
        let a = on_host("a", one.path());
        let p = a.alloc_pinned(1 << 20, 1 << 20, None, None).unwrap();
        assert_eq!(p.0.mem.node.get(), Some(&(node as u32)));
        let d = a.register_device(4096, 0, None, owner());
        assert_eq!(d.numa_node(), Some(node as u32));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn each_chunk_moves_through_the_ring_on_its_devices_node() {
        let sys = tempfile::tempdir().unwrap();
        this_hosts_nodes(sys.path());
        let a = on_host("a", sys.path());
        let device = Arc::new(FakeDevice::default());
        a.add_backend(device.clone());
        let node = a.topology().nodes()[0].id;
        let n = 4 << 16;
        let owner = || Box::new(DeviceMem(Mutex::new(vec![0; n])));
        let (on, unknown) = (
            a.register_device(n as u64, 0, Some(node), owner()),
            a.register_device(n as u64, 1, None, owner()),
        );
        let want = pattern(2 * n, 21);
        let src = a.register_vec(want.clone());
        let dst = DescList(vec![on.desc(0, n as u64), unknown.desc(0, n as u64)]);
        let req = a.request(
            Side::Local(src.descs()),
            Side::Local(dst),
            chunked(T, 1 << 16),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(device_bytes(&on) == want[..n] && device_bytes(&unknown) == want[n..]);
        // Two rings: one bound to the node, the other, of a device of no node known on a host
        // without TPU functions, bound to none.
        let rings: HashMap<Option<u32>, (u64, Option<u32>)> = (a.0.own_rings.lock().unwrap())
            .iter()
            .map(|(&(n, _, _), r)| (n, (r.mem.id, r.mem.node.get().copied())))
            .collect();
        assert_eq!(a.topology().device_node().unwrap(), None);
        assert_eq!(rings.len(), 2, "{rings:?}");
        assert_eq!(rings[&Some(node)].1, Some(node));
        assert_eq!(rings[&None].1, None);
        let moved = device.moved.lock().unwrap().clone();
        let from = |region: &Region| -> HashSet<u64> {
            (moved.iter())
                .filter(|(_, d)| *d == region.id().0)
                .map(|&(s, _)| s)
                .collect()
        };
        assert_eq!(from(&on), HashSet::from([rings[&Some(node)].0]));
        assert_eq!(from(&unknown), HashSet::from([rings[&None].0]));
    }

    #[test]
    fn items_interleave_one_per_key_in_turn_in_each_keys_order() {
        let items = vec![(1, 'a'), (1, 'b'), (2, 'c'), (1, 'd'), (2, 'e'), (3, 'f')];
        let got: String = interleaved(items, |&(k, _)| k)
            .into_iter()
            .map(|(_, c)| c)
            .collect();
        assert_eq!(got, "acfbed");
    }

    /// The chunks of a request's plan through rings: each one's destination region and length.
    fn planned(req: &Req) -> (&Hops, Vec<(u64, u64)>) {
        let Plan::Batch {
            route: Route::Hops(h),
            ..
        } = &req.0.plan
        else {
            panic!("not through rings")
        };
        let chunks = h
            .chunks
            .iter()
            .map(|c| (c.dst.mem.id, c.dst.len()))
            .collect();
        (h, chunks)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn chunks_take_slots_a_device_region_in_turn_in_slots_of_the_chunks_cut() {
        let sys = tempfile::tempdir().unwrap();
        this_hosts_nodes(sys.path());
        let a = on_host("a", sys.path());
        a.add_backend(Arc::new(FakeDevice::default()));
        let n = (2 << 16) + (1 << 14);
        let owner = || Box::new(DeviceMem(Mutex::new(vec![0; n])));
        let (r0, r1) = (
            a.register_device(n as u64, 0, None, owner()),
            a.register_device(n as u64, 1, None, owner()),
        );
        let want = pattern(2 * n, 22);
        let src = a.register_vec(want.clone());
        let dst = || DescList(vec![r0.desc(0, n as u64), r1.desc(0, n as u64)]);
        let req = a.request(
            Side::Local(src.descs()),
            Side::Local(dst()),
            chunked(T, 1 << 16),
        );
        let req = req.unwrap();
        let (h, chunks) = planned(&req);
        let (i0, i1) = (r0.id().0, r1.id().0);
        let (full, tail) = (1 << 16, 1 << 14);
        let turns = [
            (i0, full),
            (i1, full),
            (i0, full),
            (i1, full),
            (i0, tail),
            (i1, tail),
        ];
        assert_eq!(chunks, turns);
        // A ring of 64 KiB slots, 2 per device (one, on a host without TPU functions) and 4 more.
        assert_eq!((h.rings.len(), h.rings[0].slot), (1, 1 << 16));
        assert_eq!(h.rings[0].permits.available_permits(), 6);
        req.post().unwrap().done().await.unwrap();
        assert!(device_bytes(&r0) == want[..n] && device_bytes(&r1) == want[n..]);
        // Chunks of 1 MiB cut each move whole, into slots of its bytes rounded up to a power of 2.
        let req = a.request(
            Side::Local(src.descs()),
            Side::Local(dst()),
            chunked(T, 1 << 20),
        );
        let req = req.unwrap();
        let (h, chunks) = planned(&req);
        assert_eq!(chunks, [(i0, n as u64), (i1, n as u64)]);
        assert_eq!(h.rings[0].slot, 1 << 18);
        // A peer's grant is read in its order: all of the first region's chunks, then the
        // second's.
        let remote = small("remote");
        let from = remote.register_vec(want.clone());
        let grant = remote
            .expose(&cut(&from, 1 << 16, false), ExposeOpts::read(T))
            .unwrap();
        let read = Side::Remote(peer_of(&a, &remote, true), grant);
        let req = a.request(read, Side::Local(dst()), chunked(T, 1 << 16));
        let req = req.unwrap();
        let regions: Vec<u64> = planned(&req).1.iter().map(|&(r, _)| r).collect();
        assert_eq!(regions, [i0, i0, i0, i1, i1, i1]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_ring_holds_enough_slots_beyond_its_devices_for_a_memcpy_part_on_each_worker() {
        let sys = tempfile::tempdir().unwrap();
        this_hosts_nodes(sys.path());
        let cpus: Vec<usize> = (Topology::read().nodes().iter())
            .flat_map(|n| n.cpus.clone())
            .collect();
        let ring = |threads: usize, part: u64| {
            let cfg = AgentConfig {
                threads_per_node: threads,
                memcpy_part_bytes: part,
                ..AgentConfig::default()
            };
            let a = Agent::with_topology("a", cfg, Topology::read_from(sys.path(), &cpus)).unwrap();
            a.add_backend(Arc::new(FakeDevice::default()));
            let n = 1 << 18;
            let r = a.register_device(
                n,
                0,
                None,
                Box::new(DeviceMem(Mutex::new(vec![0; n as usize]))),
            );
            let src = a.register_vec(pattern(n as usize, 24));
            let req = a.request(
                Side::Local(src.descs()),
                Side::Local(r.descs()),
                chunked(T, 1 << 16),
            );
            let req = req.unwrap();
            let h = planned(&req).0;
            h.rings[0].permits.available_permits()
        };
        // 2 slots for the host's one device, and at least 4 more. A 64 KiB chunk is one part at
        // the default floor, so 4 workers take 4 slots and 8 workers 8.
        assert_eq!(ring(4, crate::memcpy::PART_BYTES), 2 + 4);
        assert_eq!(ring(8, crate::memcpy::PART_BYTES), 2 + 8);
        // At a 16 KiB floor a chunk is 4 parts: 2 chunks keep 8 workers busy, within the 4.
        assert_eq!(ring(8, 1 << 14), 2 + 4);
    }

    #[test]
    fn a_memcpy_part_of_no_bytes_or_not_of_whole_pages_is_refused() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let _in = rt.enter();
        for part in [0, 4096 + 1] {
            let cfg = AgentConfig {
                memcpy_part_bytes: part,
                ..AgentConfig::default()
            };
            let err = Agent::new("a", cfg).err().unwrap().to_string();
            assert!(err.contains("memcpy part"), "{err}");
        }
    }

    /// The chunks of a request's plan through rings: each one's destination offset and length.
    fn cut_at(req: &Req) -> Vec<(u64, u64)> {
        let (h, _) = planned(req);
        h.chunks
            .iter()
            .map(|c| (c.dst.offset, c.dst.len()))
            .collect()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn moves_that_follow_on_coalesce_into_chunks_that_no_summed_descriptor_crosses() {
        let k = 16 << 10;
        let n = 8 * k as usize;
        let (a, hbm) = with_device("a", n);
        let want = pattern(n, 23);
        let src = a.register_vec(want.clone());
        let go = |src: DescList, dst: DescList| {
            let req = a.request(Side::Local(src), Side::Local(dst), chunked(T, 4 * k));
            req.unwrap()
        };
        // Descriptors of 16 KiB into one of the whole region: one run of the 8 moves, in chunks
        // of 64 KiB, in slots of 64 KiB, each chunk's hops one move.
        let req = go(cut(&src, k, false), hbm.descs());
        assert_eq!(cut_at(&req), [(0, 4 * k), (4 * k, 4 * k)]);
        let (h, _) = planned(&req);
        assert_eq!((h.held.clone(), h.rings[0].slot), (vec![8], 4 * k));
        req.post().unwrap().done().await.unwrap();
        assert!(device_bytes(&hbm) == want);
        // Device sums of 48 and 80 KiB: a run per summed descriptor, no chunk across the two.
        let summed = |bad: Option<usize>| {
            let mut d = device_summed(
                DescList(vec![hbm.desc(0, 3 * k), hbm.desc(3 * k, 5 * k)]),
                &want,
            );
            if let Some(i) = bad {
                d.0[i].sum = Some(Sum::Device([5, 6]));
            }
            d
        };
        let req = go(cut(&src, k, false), summed(None));
        assert_eq!(cut_at(&req), [(0, 3 * k), (3 * k, 4 * k), (7 * k, k)]);
        req.post().unwrap().done().await.unwrap();
        // A sum that is not its descriptor's fails the request by that descriptor.
        for bad in [0, 1] {
            let got = go(cut(&src, k, false), summed(Some(bad)))
                .post()
                .unwrap()
                .done()
                .await;
            assert!(
                matches!(got, Err(Error::Integrity { desc, .. }) if desc == bad),
                "{got:?}"
            );
        }
        // CRC-32Cs of two 64 KiB source descriptors, each taken where its chunk lands in its slot,
        // into descriptors of 16 KiB: a run per source descriptor, of 4 moves each.
        let crc = |bad: Option<usize>| {
            let mut d = cut(&src, 4 * k, true);
            if let Some(i) = bad {
                let Some(Sum::Crc32c(c)) = d.0[i].sum else {
                    unreachable!()
                };
                d.0[i].sum = Some(Sum::Crc32c(c ^ 1));
            }
            d
        };
        let req = go(crc(None), cut(&hbm, k, false));
        assert_eq!(cut_at(&req), [(0, 4 * k), (4 * k, 4 * k)]);
        assert_eq!(planned(&req).0.held, [4, 4]);
        req.post().unwrap().done().await.unwrap();
        for bad in [0, 1] {
            let got = go(crc(Some(bad)), cut(&hbm, k, false))
                .post()
                .unwrap()
                .done()
                .await;
            assert!(
                matches!(got, Err(Error::Integrity { desc, .. }) if desc == bad),
                "{got:?}"
            );
        }
        // Runs of two device regions still take their slots a region in turn.
        let mem = Box::new(DeviceMem(Mutex::new(vec![0; n])));
        let other = a.register_device(n as u64, 0, None, mem);
        let wide = a.register_vec(pattern(2 * n, 24));
        let req = go(
            cut(&wide, k, false),
            DescList(vec![hbm.desc(0, n as u64), other.desc(0, n as u64)]),
        );
        let (i0, i1) = (hbm.id().0, other.id().0);
        let turns = [(i0, 4 * k), (i1, 4 * k), (i0, 4 * k), (i1, 4 * k)];
        assert_eq!(planned(&req).1, turns);
        req.post().unwrap().done().await.unwrap();
        assert!(
            device_bytes(&hbm) == bytes_of(&wide)[..n]
                && device_bytes(&other) == bytes_of(&wide)[n..]
        );
        // A peer's arm read in several moves is one run, read in its order; arms are not joined.
        let remote = small("remote");
        let from = remote.register_vec(want.clone());
        let grant = remote
            .expose(&cut(&from, 4 * k, false), ExposeOpts::read(T))
            .unwrap();
        let read = Side::Remote(peer_of(&a, &remote, true), grant);
        let req = a.request(read, Side::Local(cut(&hbm, k, false)), chunked(T, 8 * k));
        let req = req.unwrap();
        assert_eq!(cut_at(&req), [(0, 4 * k), (4 * k, 4 * k)]);
        req.post().unwrap().done().await.unwrap();
        assert!(device_bytes(&hbm) == want);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn spans_of_pinned_memory_follow_on_within_a_piece_only() {
        let a = small("a");
        let pinned = a.alloc_pinned(4 << 12, 2 << 12, None, None).unwrap();
        let host = a.register_vec(vec![0; 4 << 12]);
        let span = |r: &Region, page: u64| Span {
            mem: r.0.mem.clone(),
            offset: page << 12,
            len: 1 << 12,
        };
        let mv = |page: u64| Move {
            src: Source::Local(span(&pinned, page)),
            dst: span(&host, page),
        };
        let (runs, _, held) = coalesced((0..4).map(mv).collect(), Vec::new(), &mut []);
        let got: Vec<(u64, u64)> = runs.iter().map(|m| (m.dst.offset, m.dst.len)).collect();
        assert_eq!(got, [(0, 2 << 12), (2 << 12, 2 << 12)]);
        assert_eq!(held, [2, 2]);
    }

    /// A [`FakeDevice`] that holds the batches posted to it until it is opened.
    struct Gated {
        device: FakeDevice,
        /// The batches held; None once opened.
        held: Mutex<Option<Vec<(Batch, Completion)>>>,
    }

    impl Gated {
        fn new() -> Self {
            Self {
                device: FakeDevice::default(),
                held: Mutex::new(Some(Vec::new())),
            }
        }

        fn held(&self) -> usize {
            self.held.lock().unwrap().as_ref().map_or(0, Vec::len)
        }

        fn open(&self) {
            let held = self.held.lock().unwrap().take().unwrap_or_default();
            for (batch, done) in held {
                self.device.post(batch, done);
            }
        }
    }

    impl Backend for Gated {
        fn name(&self) -> &str {
            "gated"
        }

        fn pairs(&self) -> &[Pair] {
            &DEVICE_PAIRS
        }

        fn post(&self, batch: Batch, done: Completion) {
            let mut held = self.held.lock().unwrap();
            match &mut *held {
                Some(v) => v.push((batch, done)),
                None => {
                    drop(held);
                    self.device.post(batch, done);
                }
            }
        }

        fn cancel(&self, batch: BatchId) {
            let mut held = self.held.lock().unwrap();
            let Some(v) = held.as_mut() else { return };
            if let Some(i) = v.iter().position(|(b, _)| b.id == batch) {
                v.remove(i).1.done(Err(Error::Cancelled));
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn device_memory_is_lent_several_spans_at_once_and_read_whole() {
        let n = 4 << 16;
        let remote = small("remote");
        let gated = Arc::new(Gated::new());
        remote.add_backend(gated.clone());
        let theirs = pattern(n, 23);
        let far = remote.register_device(
            n as u64,
            0,
            None,
            Box::new(DeviceMem(Mutex::new(theirs.clone()))),
        );
        let lent = remote
            .expose(&cut(&far, 1 << 16, false), ExposeOpts::read(T))
            .unwrap();
        // Every span's move to the host is posted before any has landed.
        let deadline = Instant::now() + T;
        while gated.held() < 4 {
            assert!(Instant::now() < deadline, "{} posted", gated.held());
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        gated.open();
        let local = small("local");
        let host = local.register_vec(vec![0; n]);
        let read = Side::Remote(peer_of(&local, &remote, true), lent);
        let req = local.request(
            read,
            Side::Local(cut(&host, 1 << 16, false)),
            ReqOpts::new(T),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&host) == theirs);
        // A revoke stops the spans not yet lent: their moves are cancelled.
        let held = Arc::new(Gated::new());
        remote.add_backend(held.clone());
        let revoked = remote
            .expose(&cut(&far, 1 << 16, false), ExposeOpts::read(T))
            .unwrap();
        while held.held() < 4 {
            assert!(Instant::now() < deadline, "{} posted", held.held());
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(remote.revoke(&revoked));
        while held.held() > 0 {
            assert!(Instant::now() < deadline, "{} held", held.held());
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// Descriptor lengths of `total` bytes in all: `every - 1` of `CUT` then one of `odd`, over
    /// and over, the last cut short. Cut as a TPU host's device regions are, a shard's short tail
    /// every 68 ([`as_shards`]), or as the descriptors of its pinned pool's pieces, a piece's last
    /// one shorter every 17 ([`as_pool`]).
    fn lens_every(total: u64, every: usize, odd: u64) -> Vec<u64> {
        let mut out = Vec::new();
        let mut at = 0;
        while at < total {
            let len = if out.len() % every == every - 1 {
                odd
            } else {
                CUT
            };
            out.push(len.min(total - at));
            at += len.min(total - at);
        }
        out
    }

    const CUT: u64 = 3 << 12;
    /// A shard: 67 descriptors of `CUT` and its tail of a page.
    const SHARD: u64 = 67 * CUT + (1 << 12);
    /// A pool's piece: 16 descriptors of `CUT` and one of two pages.
    const PIECE: u64 = 16 * CUT + (2 << 12);

    fn as_shards(total: u64) -> Vec<u64> {
        lens_every(total, 68, 1 << 12)
    }

    fn as_pool(total: u64) -> Vec<u64> {
        lens_every(total, 17, 2 << 12)
    }

    /// `region` from `at` in descriptors of `lens`.
    fn descs_of(region: &Region, at: u64, lens: &[u64]) -> DescList {
        let mut off = at;
        let descs = lens.iter().map(|&len| {
            off += len;
            region.desc(off - len, len)
        });
        DescList(descs.collect())
    }

    /// `descs` with the CRC-32C of `bytes` at each, `bytes` its region's from `at`.
    fn crcs_of(descs: DescList, bytes: &[u8], at: u64) -> DescList {
        let summed = |d: Desc| {
            let part = &bytes[(d.offset - at) as usize..(d.offset - at + d.len) as usize];
            Desc {
                sum: Some(Sum::Crc32c(crc32c::crc32c(part))),
                ..d
            }
        };
        DescList(descs.0.into_iter().map(summed).collect())
    }

    fn joined(a: DescList, b: DescList) -> DescList {
        DescList([a.0, b.0].concat())
    }

    /// `got` is an integrity failure of descriptor `desc` of the list that carried `expected`.
    fn failed_by(got: Result<Report>, desc: usize, expected: Sum) {
        match got {
            Err(Error::Integrity {
                desc: d,
                expected: e,
                ..
            }) if (d, e) == (desc, expected) => {}
            other => panic!("{other:?}, not descriptor {desc}'s {expected:?}"),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn lists_cut_unlike_each_other_move_whole_and_each_sum_is_checked_over_its_own_bytes() {
        let a = small("a");
        let n = 2 * SHARD;
        let want = pattern(n as usize, 30);
        let src = a.register_vec(want.clone());
        let pinned = a
            .alloc_pinned(n.div_ceil(PIECE) * PIECE, PIECE, None, None)
            .unwrap();
        // Cut as shards into pinned memory cut as its pieces, both sides' CRCs checked.
        let from = crcs_of(descs_of(&src, 0, &as_shards(n)), &want, 0);
        let into = crcs_of(descs_of(&pinned, 0, &as_pool(n)), &want, 0);
        assert_ne!(lens_of(&from), lens_of(&into));
        let req = a.request(
            Side::Local(from.clone()),
            Side::Local(into.clone()),
            ReqOpts::new(T),
        );
        let report = req.unwrap().post().unwrap().done().await.unwrap();
        assert_eq!(report.bytes, n);
        assert!(bytes_of(&pinned)[..n as usize] == want[..]);
        // And back, each side cut as the other was.
        let back = a.register_vec(vec![0; n as usize]);
        let req = a.request(
            Side::Local(descs_of(&pinned, 0, &as_pool(n))),
            Side::Local(descs_of(&back, 0, &as_shards(n))),
            ReqOpts::new(T),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&back) == want);
        // A sum not of its descriptor's bytes fails the request by that descriptor, of the list
        // that carried it: descriptor 70 of the source and 20 of the destination each cross a
        // cut of the other list.
        let (mut bad_src, mut bad_dst) = (from.clone(), into.clone());
        bad_src.0[70].sum = Some(Sum::Crc32c(7));
        bad_dst.0[20].sum = Some(Sum::Crc32c(7));
        let plain = |d: &DescList| DescList(d.0.iter().map(|x| Desc { sum: None, ..*x }).collect());
        for (s, d, desc) in [(bad_src, plain(&into), 70), (plain(&from), bad_dst, 20)] {
            let req = a.request(Side::Local(s), Side::Local(d), ReqOpts::new(T));
            failed_by(
                req.unwrap().post().unwrap().done().await,
                desc,
                Sum::Crc32c(7),
            );
        }
        // Lists of other bytes in all are refused.
        let short = descs_of(&back, 0, &as_shards(n - 4096));
        let r = a.request(Side::Local(from), Side::Local(short), ReqOpts::new(T));
        assert!(matches!(r, Err(Error::Invalid(m)) if m.contains("bytes in all")));
    }

    fn lens_of(d: &DescList) -> Vec<u64> {
        d.0.iter().map(|x| x.len).collect()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn device_regions_cut_as_shards_move_to_and_from_a_pool_cut_as_its_pieces() {
        let (a, h0) = with_device("a", SHARD as usize);
        let h1 = a.register_device(
            SHARD,
            0,
            None,
            Box::new(DeviceMem(Mutex::new(vec![0; SHARD as usize]))),
        );
        let n = 2 * SHARD;
        let want = pattern(n as usize, 31);
        let (first, second) = want.split_at(SHARD as usize);
        let pool = a
            .alloc_pinned(n.div_ceil(PIECE) * PIECE, PIECE, None, None)
            .unwrap();
        // SAFETY: the pool's memory, which no request uses yet.
        unsafe { std::slice::from_raw_parts_mut(pool.0.mem.addr as *mut u8, n as usize) }
            .copy_from_slice(&want);
        let shards = || {
            let at = |r: &Region| descs_of(r, 0, &as_shards(SHARD));
            joined(at(&h0), at(&h1))
        };
        let summed = || {
            let at =
                |r: &Region, bytes: &[u8]| device_summed(descs_of(r, 0, &as_shards(SHARD)), bytes);
            joined(at(&h0, first), at(&h1, second))
        };
        let up = |dst: DescList| {
            let src = Side::Local(descs_of(&pool, 0, &as_pool(n)));
            a.request(src, Side::Local(dst), ReqOpts::new(T))
        };
        up(summed()).unwrap().post().unwrap().done().await.unwrap();
        assert!(device_bytes(&h0) == first && device_bytes(&h1) == second);
        // Back down into another pool, cut as its pieces.
        let down = a
            .alloc_pinned(n.div_ceil(PIECE) * PIECE, PIECE, None, None)
            .unwrap();
        let req = a.request(
            Side::Local(shards()),
            Side::Local(descs_of(&down, 0, &as_pool(n))),
            ReqOpts::new(T),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&down)[..n as usize] == want[..]);
        // A device sum is checked over its descriptor's moves, and fails the request by it.
        let mut bad = summed();
        bad.0[70].sum = Some(Sum::Device([1, 2]));
        failed_by(
            up(bad).unwrap().post().unwrap().done().await,
            70,
            Sum::Device([1, 2]),
        );
        // Through the ring, from pageable memory cut as the pool, in chunks shorter than a
        // descriptor: device sums where they land, and the source's CRCs in the slots.
        let src = a.register_vec(want.clone());
        let through = |from: DescList, to: DescList| {
            a.request(Side::Local(from), Side::Local(to), chunked(T, 1 << 13))
        };
        let pooled = || descs_of(&src, 0, &as_pool(n));
        through(pooled(), summed())
            .unwrap()
            .post()
            .unwrap()
            .done()
            .await
            .unwrap();
        assert!(device_bytes(&h0) == first && device_bytes(&h1) == second);
        let mut crcs = crcs_of(pooled(), &want, 0);
        through(crcs.clone(), shards())
            .unwrap()
            .post()
            .unwrap()
            .done()
            .await
            .unwrap();
        crcs.0[20].sum = Some(Sum::Crc32c(7));
        let got = through(crcs, shards())
            .unwrap()
            .post()
            .unwrap()
            .done()
            .await;
        failed_by(got, 20, Sum::Crc32c(7));
        let mut bad = summed();
        bad.0[3].sum = Some(Sum::Device([1, 2]));
        let got = through(pooled(), bad).unwrap().post().unwrap().done().await;
        failed_by(got, 3, Sum::Device([1, 2]));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_peers_grant_cut_unlike_its_reader_is_read_and_written_in_parts() {
        for tcp in [false, true] {
            a_peers_grant_cut_unlike_its_reader_is_read_and_written_in_parts_by(tcp).await;
        }
    }

    /// Over tcp, or within the process.
    async fn a_peers_grant_cut_unlike_its_reader_is_read_and_written_in_parts_by(tcp: bool) {
        let (src, dst) = (listening("src"), listening("dst"));
        let n = 2 * SHARD;
        let want = pattern(n as usize, 32);
        let from = src.register_vec(want.clone());
        let summed = crcs_of(descs_of(&from, 0, &as_shards(n)), &want, 0);
        let peer = peer_of(&dst, &src, tcp);
        let into = dst.register_vec(vec![0; n as usize]);
        let read = |descs: &DescList| {
            let grant = src.expose(descs, ExposeOpts::read(T)).unwrap();
            let side = Side::Remote(peer.clone(), grant);
            let to = Side::Local(descs_of(&into, 0, &as_pool(n)));
            dst.request(side, to, ReqOpts::new(T)).unwrap()
        };
        read(&summed).post().unwrap().done().await.unwrap();
        assert!(bytes_of(&into) == want);
        // A grant's sum is checked over its descriptor's bytes, and fails the read by it.
        let mut bad = summed.clone();
        bad.0[70].sum = Some(Sum::Crc32c(7));
        failed_by(read(&bad).post().unwrap().done().await, 70, Sum::Crc32c(7));
        // A write into a peer's grant cut unlike the source, checked by the source's sums.
        let target = src.register_vec(vec![0; n as usize]);
        let back = dst.register_vec(want.clone());
        let write = |descs: DescList| {
            let grant = src.expose(&descs_of(&target, 0, &as_shards(n)), ExposeOpts::write(T));
            let side = Side::Remote(peer_of(&dst, &src, tcp), grant.unwrap());
            dst.request(Side::Local(descs), side, ReqOpts::new(T))
                .unwrap()
        };
        let pooled = crcs_of(descs_of(&back, 0, &as_pool(n)), &want, 0);
        write(pooled.clone()).post().unwrap().done().await.unwrap();
        assert!(bytes_of(&target) == want);
        let mut bad = pooled;
        bad.0[20].sum = Some(Sum::Crc32c(7));
        failed_by(write(bad).post().unwrap().done().await, 20, Sum::Crc32c(7));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_striped_across_peers_cut_unlike_its_destination_lands_each_part() {
        let (a, b, dst) = (listening("a"), listening("b"), listening("dst"));
        let (wa, wb) = (pattern(SHARD as usize, 33), pattern(SHARD as usize, 34));
        let (ra, rb) = (a.register_vec(wa.clone()), b.register_vec(wb.clone()));
        let grant = |p: &Agent, r: &Region, w: &[u8]| {
            let descs = crcs_of(descs_of(r, 0, &as_shards(SHARD)), w, 0);
            p.expose(&descs, ExposeOpts::read(T)).unwrap()
        };
        let parts = vec![
            (peer_of(&dst, &a, true), grant(&a, &ra, &wa)),
            (peer_of(&dst, &b, true), grant(&b, &rb, &wb)),
        ];
        let into = dst.register_vec(vec![0; 2 * SHARD as usize]);
        let to = Side::Local(descs_of(&into, 0, &as_pool(2 * SHARD)));
        let req = dst.request(Side::Remotes(parts), to, ReqOpts::new(T));
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&into) == [wa, wb].concat());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_peers_descriptors_land_in_device_memory_in_chunks_shorter_than_each() {
        let (local, h0) = with_device("local", SHARD as usize);
        let (remote, far) = with_device("remote", SHARD as usize);
        let want = pattern(SHARD as usize, 35);
        let from = remote.register_vec(want.clone());
        // The peer's descriptors are of three pages, cut into chunks of one.
        let pooled = crcs_of(descs_of(&from, 0, &as_pool(SHARD)), &want, 0);
        let grant = remote.expose(&pooled, ExposeOpts::read(T)).unwrap();
        let peer = peer_of(&local, &remote, true);
        let into = device_summed(descs_of(&h0, 0, &as_shards(SHARD)), &want);
        let req = local.request(
            Side::Remote(peer.clone(), grant),
            Side::Local(into),
            chunked(T, 1 << 12),
        );
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(device_bytes(&h0) == want);
        // The peer's device memory, lent descriptor by descriptor, into host memory cut unlike it.
        let theirs = pattern(SHARD as usize, 36);
        far.0
            .mem
            .owner
            .downcast_ref::<DeviceMem>()
            .unwrap()
            .0
            .lock()
            .unwrap()
            .copy_from_slice(&theirs);
        let lent = remote
            .expose(&descs_of(&far, 0, &as_shards(SHARD)), ExposeOpts::read(T))
            .unwrap();
        let host = local.register_vec(vec![0; SHARD as usize]);
        let to = Side::Local(crcs_of(descs_of(&host, 0, &as_pool(SHARD)), &theirs, 0));
        let req = local.request(Side::Remote(peer, lent), to, chunked(T, 1 << 12));
        req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&host) == theirs);
    }

    /// What [`FakeDcn`] backends hold lent: each lend's bytes, by the backend's address and the
    /// lend's uuid, as a peer's transfer server holds its arms.
    static LENT: Mutex<Vec<(String, u64, Vec<u8>)>> = Mutex::new(Vec::new());

    /// The lends of `address` held now, by uuid.
    fn lent_at(address: &str) -> Vec<u64> {
        let lent = LENT.lock().unwrap();
        (lent.iter().filter(|(a, _, _)| a == address))
            .map(|&(_, u, _)| u)
            .collect()
    }

    /// A backend that lends device memory ([`DeviceMem`]) to peers' backends of its name and reads
    /// theirs into its own, its address its agent's name: a stand-in for a device runtime's
    /// transfer server between hosts.
    struct FakeDcn {
        address: String,
    }

    const DCN: &str = "fake-dcn";
    const DCN_PAIRS: [Pair; 1] = [Pair::Read(MemKind::Device, MemKind::Device)];

    fn with_dcn(agent: &Agent) -> Arc<FakeDcn> {
        let dcn = Arc::new(FakeDcn {
            address: format!("{DCN}://{}", agent.name()),
        });
        agent.add_backend(dcn.clone());
        dcn
    }

    impl Backend for FakeDcn {
        fn name(&self) -> &str {
            DCN
        }

        fn pairs(&self) -> &[Pair] {
            &DCN_PAIRS
        }

        fn address(&self) -> Option<String> {
            Some(self.address.clone())
        }

        fn lend(&self, uuid: u64, span: &Span, _deadline: Instant) -> Result<()> {
            let device = device_mem(span).ok_or_else(|| Error::Invalid("not a device's".into()))?;
            let at = span.offset() as usize..(span.offset() + span.len()) as usize;
            let bytes = device.lock().unwrap()[at].to_vec();
            LENT.lock()
                .unwrap()
                .push((self.address.clone(), uuid, bytes));
            Ok(())
        }

        fn unlend(&self, uuid: u64) {
            (LENT.lock().unwrap()).retain(|(a, u, _)| !(*a == self.address && *u == uuid));
        }

        /// Each move waits for its lend, takes it, and lands its bytes, summed where they land.
        fn post(&self, batch: Batch, done: Completion) {
            std::thread::spawn(move || {
                for (i, m) in batch.moves.iter().enumerate() {
                    let Source::Remote {
                        addr,
                        uuid,
                        at,
                        len,
                        ..
                    } = &m.src
                    else {
                        unreachable!("a read of a peer's lend")
                    };
                    let bytes = loop {
                        let mut lent = LENT.lock().unwrap();
                        let k = lent.iter().position(|(a, u, _)| a == addr && u == uuid);
                        if let Some(k) = k {
                            break lent.remove(k).2;
                        }
                        drop(lent);
                        if Instant::now() >= batch.deadline {
                            return done.done(Err(Error::Deadline));
                        }
                        std::thread::sleep(Duration::from_millis(1));
                    };
                    let part = &bytes[*at as usize..(at + len) as usize];
                    let dst = device_mem(&m.dst).expect("a device's");
                    let into = m.dst.offset() as usize..(m.dst.offset() + m.dst.len()) as usize;
                    dst.lock().unwrap()[into].copy_from_slice(part);
                    done.device_summed(i, crate::sums::run_sum(part, 4, &[m.dst.offset() / 4]));
                    done.landed(*len);
                }
                done.done(Ok(()));
            });
        }

        fn cancel(&self, _batch: BatchId) {}
    }

    fn device_region(agent: &Agent, bytes: &[u8]) -> Region {
        let mem = Box::new(DeviceMem(Mutex::new(bytes.to_vec())));
        agent.register_device_for(DCN, bytes.len() as u64, 0, None, mem)
    }

    fn device_bytes_of(region: &Region) -> Vec<u8> {
        let mem = region.0.mem.owner.downcast_ref::<DeviceMem>().unwrap();
        mem.0.lock().unwrap().clone()
    }

    fn via_dcn(timeout: Duration) -> ExposeOpts {
        ExposeOpts::read(timeout).via(DCN)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_grant_lent_through_a_backend_is_read_by_the_readers_backend_of_its_name_in_one_batch(
    ) {
        let (src, dst) = (small("src"), small("dst"));
        with_dcn(&src);
        with_dcn(&dst);
        // The HBM backend's kind of pairs, which is told of no region bound to another backend.
        let hbm = Arc::new(FakeDevice::default());
        dst.add_backend(hbm.clone());
        let n = 64 << 10;
        let (a, b) = (pattern(n, 41), pattern(n, 42));
        let (from_a, from_b) = (device_region(&src, &a), device_region(&src, &b));
        let sized = [(n as u64, None), (n as u64, None)];
        let grant = src.expose_pending(&sized, via_dcn(T)).unwrap();
        let into = device_region(&dst, &vec![0; 2 * n]);
        // Checked by the device checksum the reader's backend takes where the bytes land.
        let whole = [a.clone(), b.clone()].concat();
        let mut descs = into.descs();
        descs.0[0].sum = Some(Sum::Device(crate::sums::run_sum(&whole, 4, &[0])));
        // A peer of another process, which a grant of no backend's is read from over tcp.
        let peer = peer_of(&dst, &src, true);
        let req = dst.request(
            Side::Remote(peer, grant.clone()),
            Side::Local(descs),
            ReqOpts::new(T),
        );
        let posted = req.unwrap().post().unwrap();
        // The read waits for each descriptor's lend, made as it lands at the source.
        src.land(&grant, 1, &from_b.desc(0, n as u64)).unwrap();
        src.land(&grant, 0, &from_a.desc(0, n as u64)).unwrap();
        let report = posted.done().await.unwrap();
        assert_eq!(report.bytes, 2 * n as u64);
        assert!(device_bytes_of(&into) == whole);
        let hop = HopReport {
            backend: DCN.into(),
            batches: 1,
            bytes: 2 * n as u64,
            seconds: report.hops[0].seconds,
        };
        assert_eq!(report.hops, vec![hop]);
        assert!(
            report.nics.iter().all(|x| x.bytes == 0),
            "{:?}",
            report.nics
        );
        let told = hbm.told.lock().unwrap();
        assert!(told.iter().all(|&(_, r, _)| r != into.id().0), "{told:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_grant_of_a_peer_with_no_lending_backend_is_read_over_tcp_as_before() {
        let (src, dst) = (listening("src"), listening("dst"));
        with_dcn(&dst);
        // Metadata and grants of an agent with no lending backend are as they were: a reader
        // that knows nothing of lends parses them.
        let meta: serde_json::Value = serde_json::from_slice(&src.local_meta()).unwrap();
        assert!(meta.get("backends").is_none(), "{meta}");
        let theirs: serde_json::Value = serde_json::from_slice(&dst.local_meta()).unwrap();
        assert_eq!(theirs["backends"][DCN], format!("{DCN}://dst"), "{theirs}");
        let n = 3 * MIN_STRIPE_BYTES + 5;
        let want = pattern(n, 43);
        let from = src.register_vec(want.clone());
        let grant = src
            .expose(&cut(&from, 1 << 20, true), ExposeOpts::read(T))
            .unwrap();
        let wire: serde_json::Value = serde_json::to_value(&grant).unwrap();
        assert!(wire.get("via").is_none(), "{wire}");
        let parsed: Grant = serde_json::from_value(wire).unwrap();
        assert_eq!(parsed.via, None);
        let into = dst.register_vec(vec![0; n]);
        let peer = peer_of(&dst, &src, true);
        let req = dst.request(
            Side::Remote(peer, grant),
            Side::Local(into.descs()),
            ReqOpts::new(T),
        );
        let report = req.unwrap().post().unwrap().done().await.unwrap();
        assert!(bytes_of(&into) == want);
        let backends: Vec<&str> = report.hops.iter().map(|h| h.backend.as_str()).collect();
        assert_eq!(backends, ["tcp"]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_lent_descriptor_withdrawn_or_of_a_revoked_grant_is_taken_back_from_its_backend() {
        // LENT holds the lends of every test running at once, by address: an agent of a name no
        // other test's has counts only its own.
        let src = small("taken-back");
        with_dcn(&src);
        let n = 4096;
        let from = device_region(&src, &pattern(n, 44));
        let grant = src.expose_pending(&[(n as u64, None)], via_dcn(T)).unwrap();
        src.land(&grant, 0, &from.desc(0, n as u64)).unwrap();
        let address = format!("{DCN}://taken-back");
        assert_eq!(lent_at(&address).len(), 1);
        src.withdraw(&grant, &[0]).await.unwrap();
        assert!(lent_at(&address).is_empty());
        src.land(&grant, 0, &from.desc(0, n as u64)).unwrap();
        assert!(src.revoke(&grant));
        assert!(lent_at(&address).is_empty());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn lends_and_regions_bound_to_a_backend_refuse_what_they_cannot_serve() {
        let (src, dst) = (small("src"), small("dst"));
        // A peer's metadata from before its backend was added names no address for it.
        let early = peer_of(&dst, &src, true);
        with_dcn(&src);
        let n = 4096u64;
        let invalid = |got: Result<Grant>, what: &str| {
            assert!(
                matches!(&got, Err(Error::Invalid(m)) if m.contains(what)),
                "{got:?}"
            );
        };
        let from = device_region(&src, &pattern(n as usize, 45));
        invalid(src.expose(&from.descs(), via_dcn(T)), "pending");
        invalid(
            src.expose_pending(&[(n, None)], ExposeOpts::read(T).via("nope")),
            "nope",
        );
        let mut twice = via_dcn(T);
        twice.uses = 2;
        invalid(src.expose_pending(&[(n, None)], twice), "one read");
        let grant = src.expose_pending(&[(n, None)], via_dcn(T)).unwrap();
        let host = src.register_vec(vec![0; n as usize]);
        let landed = src.land(&grant, 0, &host.desc(0, n));
        assert!(
            matches!(&landed, Err(Error::Invalid(m)) if m.contains(DCN)),
            "{landed:?}"
        );
        // A reader without a backend of the grant's name, or of a peer that names no address of
        // it, cannot read it.
        let into = device_region(&dst, &vec![0; n as usize]);
        let read = |peer: Peer| {
            let side = Side::Remote(peer, grant.clone());
            dst.request(side, Side::Local(into.descs()), ReqOpts::new(T))
        };
        let got = read(peer_of(&dst, &src, true));
        assert!(
            matches!(&got, Err(Error::Invalid(m)) if m.contains(DCN)),
            "{:?}",
            got.err()
        );
        with_dcn(&dst);
        let got = read(early);
        assert!(
            matches!(&got, Err(Error::Invalid(m)) if m.contains("lends")),
            "{:?}",
            got.err()
        );
        // A region bound to a backend is moved by no other.
        let hbm = Arc::new(FakeDevice::default());
        dst.add_backend(hbm);
        let pinned = dst.alloc_pinned(n, n, None, None).unwrap();
        let got = dst.request(
            Side::Local(pinned.descs()),
            Side::Local(into.descs()),
            ReqOpts::new(T),
        );
        assert!(
            matches!(&got, Err(Error::Invalid(m)) if m.contains(DCN)),
            "{:?}",
            got.err()
        );
    }
}
