//! The `memcpy` backend: moves between host memory of this process. Adjacent moves are coalesced
//! into runs, each run is cut into parts, and each part is copied by a worker thread of the node
//! the memory it reads is on ([`read_node`]): a node's parts are its runs' bytes over its workers,
//! of at least the backend's part floor ([`crate::AgentConfig::memcpy_part_bytes`]), so that a
//! batch read from several nodes keeps every worker of each busy. A batch of [`PART_BYTES`] at most
//! is copied on the thread that posts it. Copies of [`STREAM_BYTES`] or more use non-temporal
//! stores ([`copy`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::backend::{Backend, Batch, BatchId, Completion, MemKind, Move, Pair, Source, Span};
use crate::workers::{Job, Workers};
use crate::Error;

/// The default part floor, the smallest part a run is cut into, and the most bytes of a batch
/// copied on the thread that posts it: below it a part's dispatch costs more than its copy.
pub const PART_BYTES: u64 = 4 << 20;

const PAIRS: [Pair; 4] = [
    Pair::Local(MemKind::Host, MemKind::Host),
    Pair::Local(MemKind::Host, MemKind::Pinned),
    Pair::Local(MemKind::Pinned, MemKind::Host),
    Pair::Local(MemKind::Pinned, MemKind::Pinned),
];

/// The smallest copy made with non-temporal stores ([`copy`]): below it, a destination that fits
/// in a core's caches is better written through them, for a reader on the CPU soon after. The
/// copy's rate sets no floor: with 16 threads busy, streamed parts of 64 KiB and up copy at about
/// 5.5 GB/s a thread on a v5p host's CPU, against 3.2-3.3 through glibc.
pub(crate) const STREAM_BYTES: usize = 256 << 10;

/// Copies `len` bytes at `src` to `dst`, as `ptr::copy` does: with non-temporal stores
/// ([`stream`]) where the copy is of [`STREAM_BYTES`] or more and its ranges do not overlap,
/// else `ptr::copy`'s memmove. The stores are visible to other threads once it returns, as a plain
/// copy's are.
///
/// # Safety
/// As `ptr::copy`'s.
pub(crate) unsafe fn copy(src: *const u8, dst: *mut u8, len: usize) {
    if len >= STREAM_BYTES && (src as usize).abs_diff(dst as usize) >= len {
        stream(src, dst, len);
    } else {
        std::ptr::copy(src, dst, len);
    }
}

/// Copies `len` bytes at `src` to `dst` with non-temporal stores, then an `sfence`. A store of
/// glibc's memmove below its non-temporal threshold (53.5 MiB on a v5p host) reads the line it
/// writes for ownership and leaves it in the caches; a non-temporal one does neither, so the
/// copy's memory traffic is its source read and its destination written, without the
/// destination read as well, and the caches keep what they held. The bytes before the
/// destination's first 64-byte line and after its last whole one are copied plainly; each whole
/// line is loaded unaligned and streamed in 4 stores of 16 bytes (SSE2, which every x86_64 CPU
/// has). The `sfence` orders the streamed stores before any store after it, so a thread that
/// sees the copy reported done sees its bytes. Elsewhere than x86_64, `ptr::copy_nonoverlapping`.
///
/// # Safety
/// As `ptr::copy_nonoverlapping`'s: the ranges valid, and apart.
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn stream(src: *const u8, dst: *mut u8, len: usize) {
    use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_sfence, _mm_stream_si128};
    let head = ((dst as usize).wrapping_neg() % 64).min(len);
    std::ptr::copy_nonoverlapping(src, dst, head);
    let lines = (len - head) / 64;
    let (mut s, mut d) = (src.add(head), dst.add(head));
    for _ in 0..lines {
        let x0 = _mm_loadu_si128(s.cast::<__m128i>());
        let x1 = _mm_loadu_si128(s.add(16).cast::<__m128i>());
        let x2 = _mm_loadu_si128(s.add(32).cast::<__m128i>());
        let x3 = _mm_loadu_si128(s.add(48).cast::<__m128i>());
        _mm_stream_si128(d.cast::<__m128i>(), x0);
        _mm_stream_si128(d.add(16).cast::<__m128i>(), x1);
        _mm_stream_si128(d.add(32).cast::<__m128i>(), x2);
        _mm_stream_si128(d.add(48).cast::<__m128i>(), x3);
        (s, d) = (s.add(64), d.add(64));
    }
    std::ptr::copy_nonoverlapping(s, d, len - head - lines * 64);
    _mm_sfence();
}

/// [`stream`] on x86_64; here, a plain copy.
///
/// # Safety
/// As `ptr::copy_nonoverlapping`'s: the ranges valid, and apart.
#[cfg(not(target_arch = "x86_64"))]
pub(crate) unsafe fn stream(src: *const u8, dst: *mut u8, len: usize) {
    std::ptr::copy_nonoverlapping(src, dst, len);
}

/// The stop of each batch running.
type Stops = Arc<Mutex<HashMap<BatchId, Arc<AtomicBool>>>>;

/// What the parts copied by a node's workers took, summed over the backend's life.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PartTimes {
    pub parts: u64,
    pub bytes: u64,
    /// The seconds of the parts' copies, summed over the node's workers.
    pub seconds: f64,
}

/// [`PartTimes`] by the node whose workers copied the parts.
type Times = Arc<Mutex<HashMap<Option<u32>, PartTimes>>>;

pub struct MemcpyBackend {
    workers: Arc<Workers>,
    /// The smallest part a run is cut into.
    part_bytes: u64,
    stops: Stops,
    times: Times,
}

impl MemcpyBackend {
    pub(crate) fn new(workers: Arc<Workers>, part_bytes: u64) -> Self {
        Self {
            workers,
            part_bytes,
            stops: Arc::default(),
            times: Arc::default(),
        }
    }

    /// The smallest part a run is cut into.
    pub(crate) fn part_bytes(&self) -> u64 {
        self.part_bytes
    }

    /// What the parts copied by workers took, by the node of the workers, in node order:
    /// a batch copied on the thread that posts it is not among them.
    pub(crate) fn part_times(&self) -> Vec<(Option<u32>, PartTimes)> {
        let mut times: Vec<_> = (self.times.lock().unwrap().iter())
            .map(|(&n, &t)| (n, t))
            .collect();
        times.sort_by_key(|&(n, _)| n);
        times
    }
}

/// Moves whose sources and destinations each follow on from the one before in the same region:
/// one copy, `src` to `dst`, of the moves' lengths in order.
struct Run {
    src: Span,
    dst: Span,
    lens: Vec<u64>,
}

fn follows(a: &Span, b: &Span) -> bool {
    Arc::ptr_eq(&a.mem, &b.mem) && a.offset + a.len == b.offset
}

/// `moves` coalesced into runs, in order.
fn runs(moves: Vec<Move>) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    for m in moves {
        let Source::Local(src) = m.src else {
            unreachable!("a memcpy move's source is in this process")
        };
        if let Some(r) = runs.last_mut() {
            if follows(&r.src, &src) && follows(&r.dst, &m.dst) {
                r.src.len += src.len;
                r.dst.len += m.dst.len;
                r.lens.push(src.len);
                continue;
            }
        }
        runs.push(Run {
            lens: vec![src.len],
            src,
            dst: m.dst,
        });
    }
    runs
}

/// The node whose workers copy run `r`: the node of the memory it reads, so that every part reads
/// local memory and only its writes cross nodes; the destination's where the source's node is
/// unknown. The first read from another node of lines just written costs the node that holds them
/// more than a local read does: copies of a buffer just filled from another node can run a third
/// slower than once it has been read, and slow the copies on its own node too, where copies by
/// its own node's workers alone run at one rate either way. The node of pageable memory is read
/// back from the run's own pages, which a buffer filled by threads of several nodes holds on each
/// of theirs.
fn read_node(r: &Run) -> Option<u32> {
    let src = match r.src.kind() {
        MemKind::Host => crate::topology::node_of(r.src.ptr() as usize, r.src.len),
        _ => r.src.mem.node(),
    };
    src.or_else(|| r.dst.mem.node())
}

/// Per run, its parts' (offset, length), `nodes[i]` the node run `i` is copied on: each
/// node's runs cut into parts of that node's bytes over its `threads` workers, of at least
/// `floor` bytes.
fn cuts(runs: &[Run], nodes: &[Option<u32>], threads: u64, floor: u64) -> Vec<Vec<(u64, u64)>> {
    let mut bytes: HashMap<Option<u32>, u64> = HashMap::new();
    for (r, n) in runs.iter().zip(nodes) {
        *bytes.entry(*n).or_default() += r.dst.len;
    }
    (runs.iter().zip(nodes))
        .map(|(r, n)| {
            let part = bytes[n].div_ceil(threads).max(floor);
            let at = (0..r.dst.len).step_by(part as usize);
            at.map(|o| (o, part.min(r.dst.len - o))).collect()
        })
        .collect()
}

impl Backend for MemcpyBackend {
    fn name(&self) -> &str {
        "memcpy"
    }

    fn pairs(&self) -> &[Pair] {
        &PAIRS
    }

    fn post(&self, batch: Batch, done: Completion) {
        let runs = runs(batch.moves);
        let total: u64 = runs.iter().map(|r| r.dst.len).sum();
        if total <= PART_BYTES {
            // One part, whose hand-off to a worker would cost more than its copy: copied here.
            for r in &runs {
                // SAFETY: as a worker's part below, the whole run.
                unsafe { copy(r.src.ptr(), r.dst.ptr(), r.dst.len as usize) };
                for &l in &r.lens {
                    done.landed(l);
                }
            }
            done.done(Ok(()));
            return;
        }
        let stop = Arc::new(AtomicBool::new(false));
        self.stops.lock().unwrap().insert(batch.id, stop.clone());
        let nodes: Vec<Option<u32>> = runs.iter().map(read_node).collect();
        let cuts = cuts(
            &runs,
            &nodes,
            self.workers.threads() as u64,
            self.part_bytes,
        );
        let parts: usize = cuts.iter().map(Vec::len).sum();
        let end = Arc::new(End {
            left: AtomicUsize::new(parts),
            done: Mutex::new(Some(done)),
            stop,
            stops: self.stops.clone(),
            id: batch.id,
        });
        for ((run, run_parts), node) in runs.into_iter().zip(cuts).zip(nodes) {
            let run = Arc::new((run, AtomicUsize::new(run_parts.len())));
            for (offset, len) in run_parts {
                let (run, end, times) = (run.clone(), end.clone(), self.times.clone());
                let job: Job = Box::new(move || {
                    if !end.stop.load(Ordering::Acquire) {
                        let (r, _) = &*run;
                        let t = Instant::now();
                        // SAFETY: within the run's spans, which the engine hands to this batch
                        // alone; a move within one region may overlap, which `copy` copies as a
                        // memmove.
                        unsafe {
                            let src = r.src.ptr().add(offset as usize);
                            copy(src, r.dst.ptr().add(offset as usize), len as usize);
                        }
                        let seconds = t.elapsed().as_secs_f64();
                        let mut times = times.lock().unwrap();
                        let at = times.entry(node).or_default();
                        at.parts += 1;
                        at.bytes += len;
                        at.seconds += seconds;
                    }
                    if run.1.fetch_sub(1, Ordering::AcqRel) == 1
                        && !end.stop.load(Ordering::Acquire)
                    {
                        let guard = end.done.lock().unwrap();
                        let done = guard.as_ref().expect("a batch ends once");
                        for &l in &run.0.lens {
                            done.landed(l);
                        }
                    }
                    end.part_done();
                });
                self.workers.spawn(node, job);
            }
        }
    }

    fn cancel(&self, batch: BatchId) {
        if let Some(stop) = self.stops.lock().unwrap().remove(&batch) {
            stop.store(true, Ordering::Release);
        }
    }
}

/// A batch's parts left, and its completion, called once the last part has run.
struct End {
    left: AtomicUsize,
    done: Mutex<Option<Completion>>,
    stop: Arc<AtomicBool>,
    stops: Stops,
    id: BatchId,
}

impl End {
    fn part_done(&self) {
        if self.left.fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        self.stops.lock().unwrap().remove(&self.id);
        let done = self.done.lock().unwrap().take().expect("a batch ends once");
        let stopped = self.stop.load(Ordering::Acquire);
        done.done(if stopped {
            Err(Error::Cancelled)
        } else {
            Ok(())
        });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use super::*;
    use crate::backend::{Backing, RegionMem};

    /// A region of no memory, which only a plan reads, on `node` if it names one.
    fn region(id: u64, node: Option<u32>) -> Arc<RegionMem> {
        region_at(id, MemKind::Host, 4096, 1 << 30, node)
    }

    /// A region of `kind` over the `len` bytes at `addr`, on `node` if it names one.
    fn region_at(
        id: u64,
        kind: MemKind,
        addr: usize,
        len: usize,
        node: Option<u32>,
    ) -> Arc<RegionMem> {
        Arc::new(RegionMem {
            id,
            kind,
            addr,
            len: len as u64,
            piece: None,
            device: None,
            node: node.map_or_else(OnceLock::new, OnceLock::from),
            backing: Backing::Memory,
            bound: None,
            allocated_by: None,
            registered: Mutex::default(),
            owner: Box::new(()),
        })
    }

    /// Copies all of `src` into all of `dst` through `backend`, one move, and returns the nodes
    /// whose workers copied parts of it.
    fn nodes_copied_on(
        backend: &MemcpyBackend,
        src: &Arc<RegionMem>,
        dst: &Arc<RegionMem>,
    ) -> Vec<Option<u32>> {
        let before = backend.part_times();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let batch = Batch {
            id: BatchId(src.id),
            moves: vec![mv(src, 0, dst, 0, dst.len)],
            deadline: tokio::time::Instant::now() + std::time::Duration::from_secs(60),
            deferred: false,
        };
        backend.post(
            batch,
            Completion {
                tx,
                progress: Arc::default(),
            },
        );
        rx.blocking_recv().unwrap().unwrap();
        (backend.part_times().into_iter())
            .filter(|(n, t)| {
                before
                    .iter()
                    .find(|(m, _)| m == n)
                    .map_or(0, |(_, b)| b.parts)
                    < t.parts
            })
            .map(|(n, _)| n)
            .collect()
    }

    fn mv(src: &Arc<RegionMem>, s: u64, dst: &Arc<RegionMem>, d: u64, len: u64) -> Move {
        let span = |mem: &Arc<RegionMem>, offset| Span {
            mem: mem.clone(),
            offset,
            len,
        };
        Move {
            src: Source::Local(span(src, s)),
            dst: span(dst, d),
        }
    }

    /// Bytes that differ from their neighbours' and from those `n` bytes on, for any small `n`.
    fn pattern(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 131 + i / 251) as u8).collect()
    }

    #[test]
    fn streamed_copies_are_byte_exact_at_any_alignment_and_length() {
        for len in [0, 1, 63, 64, 65, 4095, (4 << 20) + 3] {
            for (s, d) in [(0, 0), (1, 0), (0, 1), (3, 61), (17, 33), (63, 63)] {
                let src = pattern(len + 128);
                let mut dst = vec![0xa5u8; len + 128];
                // SAFETY: two vectors' own bytes, `len` from offsets under 64 of `len + 128`.
                unsafe { stream(src.as_ptr().add(s), dst.as_mut_ptr().add(d), len) };
                assert!(
                    dst[d..d + len] == src[s..s + len],
                    "{len} bytes, at {s} into {d}"
                );
                // Nothing written either side.
                assert!(dst[..d].iter().all(|&b| b == 0xa5), "{len} {s} {d}");
                assert!(dst[d + len..].iter().all(|&b| b == 0xa5), "{len} {s} {d}");
                // As `copy` copies them, whichever way it takes for the length.
                let mut by_copy = vec![0xa5u8; len + 128];
                // SAFETY: as above.
                unsafe { copy(src.as_ptr().add(s), by_copy.as_mut_ptr().add(d), len) };
                assert!(by_copy == dst, "{len} bytes, at {s} into {d}");
            }
        }
    }

    #[test]
    fn overlapping_copies_move_as_a_memmove_does() {
        let len = (4 << 20) + 3;
        for shift in [1, 63, 64, 4097, STREAM_BYTES, len - 1, len] {
            // Forward and back, each by `shift` within one buffer: overlapping but for `len`.
            for (from, to) in [(0, shift), (shift, 0)] {
                let mut got = pattern(len + shift);
                let mut want = got.clone();
                want.copy_within(from..from + len, to);
                let at = got.as_mut_ptr();
                // SAFETY: `len` bytes from offsets of at most `shift`, of `len + shift`.
                unsafe { copy(at.add(from), at.add(to), len) };
                assert!(got == want, "{len} bytes from {from} to {to}");
            }
        }
    }

    #[test]
    fn moves_that_follow_on_in_both_regions_coalesce_into_one_run_and_others_do_not() {
        let (a, b) = (region(1, None), region(2, None));
        let got = runs(vec![
            mv(&a, 0, &b, 100, 10),
            mv(&a, 10, &b, 110, 5),
            // Follows on in the source only.
            mv(&a, 15, &b, 200, 5),
            mv(&a, 20, &b, 205, 7),
            // Another source region.
            mv(&b, 27, &b, 212, 1),
        ]);
        let shape: Vec<_> = (got.iter())
            .map(|r| (r.src.offset, r.dst.offset, r.dst.len, r.lens.clone()))
            .collect();
        let want = [
            (0, 100, 15, vec![10, 5]),
            (15, 200, 12, vec![5, 7]),
            (27, 212, 1, vec![1]),
        ];
        assert_eq!(shape, want);
    }

    #[test]
    fn each_nodes_runs_are_cut_into_a_part_per_worker_of_that_node_of_a_part_at_least() {
        let (src, n0, n1) = (region(1, None), region(2, Some(0)), region(3, Some(1)));
        let mib = 1 << 20;
        // 64 MiB onto each of two nodes, 4 workers each: 4 parts of 16 MiB on each node, not 2
        // of 32 MiB, as a part of the whole batch over one node's workers would be.
        let two = runs(vec![
            mv(&src, 0, &n0, 0, 64 * mib),
            mv(&src, 64 * mib, &n1, 0, 64 * mib),
        ]);
        let got = cuts(&two, &[Some(0), Some(1)], 4, PART_BYTES);
        let quarters: Vec<(u64, u64)> = (0..4).map(|i| (i * 16 * mib, 16 * mib)).collect();
        assert_eq!(got, [quarters.clone(), quarters]);
        // A node's bytes over its workers, whichever of its runs they are in; and no part under
        // PART_BYTES, the last of a run shorter.
        let uneven = runs(vec![
            mv(&src, 0, &n0, 0, 24 * mib),
            mv(&src, 24 * mib, &n1, 0, 6 * mib),
            mv(&src, 30 * mib, &n0, 32 * mib, 8 * mib),
        ]);
        let got = cuts(&uneven, &[Some(0), Some(1), Some(0)], 4, PART_BYTES);
        let want = [
            vec![(0, 8 * mib), (8 * mib, 8 * mib), (16 * mib, 8 * mib)],
            vec![(0, 4 * mib), (4 * mib, 2 * mib)],
            vec![(0, 8 * mib)],
        ];
        assert_eq!(got, want);
        // A floor above a node's bytes over its workers: a ring's 64 MiB chunk onto one node of
        // 16 workers is 4 parts of a 16 MiB floor, not 16 of 4 MiB.
        let chunk = runs(vec![mv(&src, 0, &n0, 0, 64 * mib)]);
        let got = cuts(&chunk, &[Some(0)], 16, 16 * mib);
        let want: Vec<(u64, u64)> = (0..4).map(|i| (i * 16 * mib, 16 * mib)).collect();
        assert_eq!(got, [want]);
    }

    #[test]
    fn a_runs_parts_are_copied_on_the_node_of_the_memory_they_read() {
        let backend = MemcpyBackend::new(
            Arc::new(Workers::new(&crate::topology::Topology::read(), 2)),
            PART_BYTES,
        );
        let n = 4 * PART_BYTES as usize;
        let src = pattern(n);
        let mut dst = vec![0u8; n];
        // Nodes 5 and 7 are none of the host's: their jobs run on the unpinned threads, which
        // count their parts by the node named.
        let (into, mid) = (
            region_at(1, MemKind::Pinned, dst.as_mut_ptr() as usize, n, Some(7)),
            region_at(2, MemKind::Pinned, src.as_ptr() as usize, n, Some(5)),
        );
        // From memory bound to a node: that node's, not the destination's.
        assert_eq!(nodes_copied_on(&backend, &mid, &into), [Some(5)]);
        assert!(dst == src);
        // From pageable memory: the node its pages are on, read back from them.
        let at = crate::topology::node_of(src.as_ptr() as usize, n as u64);
        assert!(at.is_some());
        let host = region_at(3, MemKind::Host, src.as_ptr() as usize, n, None);
        assert_eq!(nodes_copied_on(&backend, &host, &into), [at]);
        // From pageable memory none of whose pages is resident: the destination's node.
        // SAFETY: a fresh anonymous mapping of `n` bytes, unmapped below.
        let blank = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                n,
                libc::PROT_READ,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(blank, libc::MAP_FAILED);
        let unfaulted = region_at(4, MemKind::Host, blank as usize, n, None);
        assert_eq!(nodes_copied_on(&backend, &unfaulted, &into), [Some(7)]);
        assert!(dst.iter().all(|&b| b == 0));
        // SAFETY: the mapping above, which nothing uses any more.
        assert_eq!(unsafe { libc::munmap(blank, n) }, 0);
    }
}
