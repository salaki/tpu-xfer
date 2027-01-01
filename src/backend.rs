//! The extension point of the request engine: a [`Backend`] moves the bytes of a batch of moves
//! between the memory kinds it serves ([`Backend::pairs`]), without blocking its caller, and says
//! when every byte has landed or the batch has ended. The engine decides when; only backends
//! touch bytes.

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use tokio::sync::oneshot;
use tokio::time::Instant;

use crate::tcp::Token;
use crate::{Error, Sum};

/// A kind of registered memory.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemKind {
    /// Pageable host memory of this process.
    Host,
    /// Host memory of this process in pieces that no span crosses, the only kind an HBM hop
    /// starts or ends in. A device's DMA engines reach the pinned memory that its backend
    /// allocated for that device ([`Backend::allocates`]), or any where the backend allocates
    /// none.
    Pinned,
    /// A file of a local filesystem.
    File,
    /// An object of an object store: GCS's, or a local directory's (feature `gcs`).
    Object,
    /// Memory of a device (HBM), which only an outside backend reaches, through its region's
    /// owner: the library holds no address of it.
    Device,
}

impl MemKind {
    pub const ALL: [Self; 5] = [
        Self::Host,
        Self::Pinned,
        Self::File,
        Self::Object,
        Self::Device,
    ];

    /// The kind's snake_case name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::Pinned => "pinned",
            Self::File => "file",
            Self::Object => "object",
            Self::Device => "device",
        }
    }

    /// Whether the memory is the host's.
    pub fn is_host(self) -> bool {
        matches!(self, Self::Host | Self::Pinned)
    }
}

/// The kinds of memory a backend moves between: within this process, or read from a peer's
/// memory into this process's (a write to a peer is the peer's read).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pair {
    Local(MemKind, MemKind),
    Read(MemKind, MemKind),
}

/// What a backend is told of a region the agent registers: its id, kind, address (0 for a file,
/// an object or device memory), length, the pieces of pinned memory, and its device: of device
/// memory, the device's; of pinned memory a backend allocated, the device it was allocated for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionInfo {
    pub id: u64,
    pub kind: MemKind,
    pub addr: usize,
    pub len: u64,
    pub piece: Option<u64>,
    pub device: Option<u32>,
}

/// A registered region's memory, kept alive by every span of it.
pub(crate) struct RegionMem {
    pub(crate) id: u64,
    pub(crate) kind: MemKind,
    pub(crate) addr: usize,
    pub(crate) len: u64,
    /// The pieces no span crosses, of pinned memory.
    pub(crate) piece: Option<u64>,
    /// The device the memory is of: of device memory, its device; of pinned memory that a
    /// backend allocated ([`Backend::alloc_pinned`]), the device it was allocated for, whose DMA
    /// alone reaches it.
    pub(crate) device: Option<u32>,
    /// The node the memory is on, once known: of host memory, the node it is bound to or read
    /// back on; of device memory, its device's.
    pub(crate) node: OnceLock<u32>,
    pub(crate) backing: Backing,
    /// The one backend that moves the region, if it is bound to one
    /// ([`crate::Agent::register_device_for`]): no other is told of it or moves it.
    pub(crate) bound: Option<String>,
    /// The backend that allocated the region's pinned memory ([`Backend::alloc_pinned`]), if one
    /// did.
    pub(crate) allocated_by: Option<String>,
    /// The backends told of the region, told again once its memory goes.
    pub(crate) registered: Mutex<Vec<Arc<dyn Backend>>>,
    pub(crate) owner: Box<dyn Any + Send + Sync>,
}

impl Drop for RegionMem {
    fn drop(&mut self) {
        let info = self.info();
        for b in self.registered.get_mut().unwrap().drain(..) {
            b.deregister(&info);
        }
    }
}

/// What holds a region's bytes: memory at its address, or a file or an object, whose region's
/// `addr` is 0 and whose span's offsets are the file's or the object's.
pub(crate) enum Backing {
    Memory,
    /// Memory at its address that nothing writes: a request's source, never its destination.
    ReadOnly,
    /// Memory of a device, which its owner holds.
    Device,
    File(FileMem),
    #[cfg(feature = "gcs")]
    Object(crate::object::ObjectMem),
}

/// A registered file, open for direct I/O or through the page cache.
pub(crate) struct FileMem {
    pub(crate) file: std::fs::File,
    /// The alignment of the offsets, lengths and memory of its I/O: direct I/O's, else 1.
    pub(crate) align: u64,
}

impl RegionMem {
    pub(crate) fn info(&self) -> RegionInfo {
        RegionInfo {
            id: self.id,
            kind: self.kind,
            addr: self.addr,
            len: self.len,
            piece: self.piece,
            device: self.device,
        }
    }

    /// Whether a request may write the region.
    pub(crate) fn writable(&self) -> bool {
        !matches!(self.backing, Backing::ReadOnly)
    }

    /// A file region's file.
    pub(crate) fn file(&self) -> Option<&FileMem> {
        match &self.backing {
            Backing::File(f) => Some(f),
            _ => None,
        }
    }

    /// An object region's object.
    #[cfg(feature = "gcs")]
    pub(crate) fn object(&self) -> Option<&crate::object::ObjectMem> {
        match &self.backing {
            Backing::Object(o) => Some(o),
            _ => None,
        }
    }

    /// The node the region's memory is on: the node it was bound to when allocated, or its
    /// device's; else, of host memory, read back from its resident pages, once any is.
    pub(crate) fn node(&self) -> Option<u32> {
        if let Some(&n) = self.node.get() {
            return Some(n);
        }
        if !self.kind.is_host() {
            return None;
        }
        let n = crate::topology::node_of(self.addr, self.len)?;
        Some(*self.node.get_or_init(|| n))
    }
}

/// A range of a registered region, which it keeps alive.
#[derive(Clone)]
pub struct Span {
    pub(crate) mem: Arc<RegionMem>,
    pub(crate) offset: u64,
    pub(crate) len: u64,
}

impl Span {
    pub fn kind(&self) -> MemKind {
        self.mem.kind
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The span's first byte's offset in its region.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// The id of the span's region.
    pub fn region(&self) -> u64 {
        self.mem.id
    }

    /// The device of the span's region ([`RegionInfo::device`]).
    pub fn device(&self) -> Option<u32> {
        self.mem.device
    }

    /// What keeps the span's region's memory: the owner it was registered with, such as the
    /// object of a device's memory that its backend moves.
    pub fn owner(&self) -> &(dyn Any + Send + Sync) {
        &*self.mem.owner
    }

    /// The CRC-32C of the span's bytes that its region's store reported, if the span is the
    /// whole region: an object's, when it was registered.
    pub(crate) fn known_crc32c(&self) -> Option<u32> {
        #[cfg(feature = "gcs")]
        if let Some(o) = self.mem.object() {
            if self.offset == 0 && self.len == self.mem.len {
                return o.crc32c;
            }
        }
        None
    }

    /// `len` bytes of the span from `at`.
    pub(crate) fn part(&self, at: u64, len: u64) -> Span {
        assert!(at + len <= self.len, "{at}+{len} of a span of {}", self.len);
        Span {
            mem: self.mem.clone(),
            offset: self.offset + at,
            len,
        }
    }

    /// The span's first byte.
    pub fn ptr(&self) -> *mut u8 {
        (self.mem.addr + self.offset as usize) as *mut u8
    }

    /// The span's bytes.
    ///
    /// # Safety
    /// Nothing writes the span meanwhile.
    pub unsafe fn bytes(&self) -> &[u8] {
        std::slice::from_raw_parts(self.ptr(), self.len as usize)
    }

    /// The span's bytes, to write.
    ///
    /// # Safety
    /// Nothing else reads or writes the span meanwhile.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn bytes_mut(&self) -> &mut [u8] {
        std::slice::from_raw_parts_mut(self.ptr(), self.len as usize)
    }
}

/// Where a move's bytes come from.
#[derive(Clone)]
pub enum Source {
    Local(Span),
    /// `len` bytes from `at` of an arm at a peer's data server `addr`, under `uuid` and `token`;
    /// of a read of a peer's lend ([`Backend::lend`]), at the address of the peer's backend.
    Remote {
        addr: String,
        uuid: u64,
        token: Token,
        at: u64,
        len: u64,
    },
}

impl Source {
    pub fn len(&self) -> u64 {
        match self {
            Self::Local(s) => s.len,
            Self::Remote { len, .. } => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `len` bytes of the source from `at`.
    pub(crate) fn part(&self, at: u64, len: u64) -> Source {
        match self {
            Self::Local(s) => Self::Local(s.part(at, len)),
            Self::Remote {
                addr,
                uuid,
                token,
                at: from,
                len: whole,
            } => {
                assert!(at + len <= *whole, "{at}+{len} of an arm's {whole} bytes");
                Self::Remote {
                    addr: addr.clone(),
                    uuid: *uuid,
                    token: *token,
                    at: from + at,
                    len,
                }
            }
        }
    }
}

/// One move of a batch: as many bytes from `src` to `dst`.
#[derive(Clone)]
pub struct Move {
    pub src: Source,
    pub dst: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BatchId(pub u64);

/// The moves a backend makes for one request.
pub struct Batch {
    pub id: BatchId,
    pub moves: Vec<Move>,
    /// When the engine cancels the batch, if it has not ended by then.
    pub deadline: Instant,
    /// Whether the engine compares none of the batch's sums ([`crate::Verify::Deferred`]): a
    /// backend that would check a move's bytes before they land in memory lands them and
    /// reports their sums instead, with the sum their source was armed with
    /// ([`Completion::armed_sum`]).
    pub deferred: bool,
}

/// How far a request's moves have got: the moves landed and their bytes.
#[derive(Default)]
pub struct Progress {
    pub(crate) moves: AtomicUsize,
    pub(crate) bytes: AtomicU64,
    /// The stripes of tcp pulls asked for again, the attempts made again, and the bytes the
    /// failed attempts landed.
    pub(crate) retried_stripes: AtomicU64,
    pub(crate) retries: AtomicU64,
    pub(crate) retried_bytes: AtomicU64,
    /// The CRC-32C a backend took of each move's bytes as it moved them, by move.
    pub(crate) crcs: Mutex<HashMap<usize, u32>>,
    /// The device checksum a backend took of each move's bytes where they landed in device
    /// memory, by move.
    pub(crate) dsums: Mutex<HashMap<usize, [u32; 2]>>,
    /// The sum each move's source was armed with, as its backend learned it, by move.
    pub(crate) arm_sums: Mutex<HashMap<usize, Sum>>,
    /// The sum each source descriptor of a read of peers' grants was armed with, as the request
    /// learned it, by the descriptor's index in the grants.
    pub(crate) desc_arm_sums: Mutex<HashMap<usize, Sum>>,
}

impl Progress {
    pub(crate) fn get(&self) -> (usize, u64) {
        (
            self.moves.load(Ordering::Relaxed),
            self.bytes.load(Ordering::Relaxed),
        )
    }
}

/// How a backend tells the engine of a batch's moves as they land, and of its end.
pub struct Completion {
    pub(crate) tx: oneshot::Sender<Result<(), Error>>,
    pub(crate) progress: Arc<Progress>,
}

impl Completion {
    /// Counts a move of `bytes` landed.
    pub fn landed(&self, bytes: u64) {
        self.progress.moves.fetch_add(1, Ordering::Relaxed);
        self.progress.bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Counts `stripes` of a move asked for again, `retries` times in all, whose failed attempts
    /// landed `bytes` that later attempts overwrote.
    pub fn retried(&self, stripes: u64, retries: u64, bytes: u64) {
        self.progress
            .retried_stripes
            .fetch_add(stripes, Ordering::Relaxed);
        self.progress.retries.fetch_add(retries, Ordering::Relaxed);
        self.progress
            .retried_bytes
            .fetch_add(bytes, Ordering::Relaxed);
    }

    /// Reports the CRC-32C of move `index`'s bytes, taken as they moved: the engine checks the
    /// move's sum against it rather than read its destination again.
    pub fn summed(&self, index: usize, crc32c: u32) {
        self.progress.crcs.lock().unwrap().insert(index, crc32c);
    }

    /// Reports the device checksum (`tpu_xfer.checksum.v1`) of move `index`'s bytes where they
    /// landed in device memory, as uint32 words at their word index in the destination's
    /// region: the engine checks the move's device sum against it.
    pub fn device_summed(&self, index: usize, sum: [u32; 2]) {
        self.progress.dsums.lock().unwrap().insert(index, sum);
    }

    /// Reports the sum move `index`'s source, a peer's arm, was armed with: the engine checks the
    /// source descriptor's bytes against it where the request has no sum of its own for them.
    pub fn armed_sum(&self, index: usize, sum: Sum) {
        self.progress.arm_sums.lock().unwrap().insert(index, sum);
    }

    /// Ends the batch: called once nothing of it writes any destination any more.
    pub fn done(self, result: Result<(), Error>) {
        let _ = self.tx.send(result);
    }
}

pub trait Backend: Send + Sync {
    fn name(&self) -> &str;
    fn pairs(&self) -> &[Pair];
    /// Prepares to move region `r`, of a kind of [`Self::pairs`], whose memory `owner` keeps
    /// ([`Span::owner`]), as the agent registers it or takes the backend. Returns at once; a move
    /// of the region waits for what it needs.
    fn register(&self, _r: &RegionInfo, _owner: &(dyn Any + Send + Sync)) {}
    /// Lets region `r` go, once nothing moves it any more and before its memory goes: returns
    /// once the backend holds nothing of it.
    fn deregister(&self, _r: &RegionInfo) {}
    /// Whether the backend allocates pinned memory for each of its devices
    /// ([`Self::alloc_pinned`]), which only the DMA engines of the device it was allocated for
    /// reach. The agent then allocates a device's pools and rings through the backend that moves
    /// pinned memory into device memory, and a request moves other pinned memory, or memory
    /// allocated for another device, to and from a device through a ring that the backend
    /// allocated for that device.
    fn allocates(&self) -> bool {
        false
    }
    /// `bytes` of pinned host memory that the DMA engines of device `device`
    /// ([`RegionInfo::device`]) reach, for NUMA node `node`, which the agent places its pages on
    /// once it is allocated: the address of its first byte, a multiple of 4 KiB, and the owner
    /// that keeps the memory valid until it is dropped. Called of a backend that
    /// [`Self::allocates`].
    fn alloc_pinned(
        &self,
        _bytes: u64,
        _node: Option<u32>,
        _device: u32,
    ) -> Result<(usize, Box<dyn Any + Send + Sync>), Error> {
        Err(Error::Invalid(format!(
            "backend {} allocates no pinned memory",
            self.name()
        )))
    }
    /// Where peers' backends of this name read what this backend lends ([`Self::lend`]), carried
    /// in the agent's metadata; `None` of a backend that lends nothing. A read of a peer's lend
    /// is a move whose source ([`Source::Remote`]) names the peer backend's address.
    fn address(&self) -> Option<String> {
        None
    }
    /// Lends `span` for one read by a peer's backend of this name under `uuid` until `deadline`,
    /// as the agent arms a descriptor of a grant lent through this backend
    /// ([`crate::ExposeOpts::via`]). The backend keeps what it needs of the span's memory until
    /// the read, the deadline or [`Self::unlend`].
    fn lend(&self, _uuid: u64, _span: &Span, _deadline: Instant) -> Result<(), Error> {
        Err(Error::Invalid(format!(
            "backend {} lends nothing",
            self.name()
        )))
    }
    /// Takes the lend of `uuid` back, if it is not read yet: its descriptor was withdrawn or its
    /// grant ended.
    fn unlend(&self, _uuid: u64) {}
    /// Starts `batch`, without blocking, and calls `done` once it has ended.
    fn post(&self, batch: Batch, done: Completion);
    /// Ends the batch `batch` soon, if it has not ended: its completion then follows once nothing
    /// of it writes any destination any more, as `Error::Cancelled` unless it ended first.
    fn cancel(&self, batch: BatchId);
}

/// A backend that moves nothing: each batch completes at once with its moves counted landed. A
/// request through it costs the engine's own work alone, which is what it measures.
pub struct NullBackend {
    pairs: Vec<Pair>,
}

impl NullBackend {
    pub fn new(pairs: Vec<Pair>) -> Self {
        Self { pairs }
    }
}

impl Backend for NullBackend {
    fn name(&self) -> &str {
        "null"
    }

    fn pairs(&self) -> &[Pair] {
        &self.pairs
    }

    fn post(&self, batch: Batch, done: Completion) {
        for m in &batch.moves {
            done.landed(m.dst.len);
        }
        done.done(Ok(()));
    }

    fn cancel(&self, _batch: BatchId) {}
}
