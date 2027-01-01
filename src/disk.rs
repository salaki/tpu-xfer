//! The `disk` backend: moves between files of local filesystems and host memory of this process.
//! Each move is cut into ops of at most [`OP_BYTES`], aligned as the file's I/O must be, and each
//! op is a `pread` or `pwrite` by a worker thread of the node the host memory is on, which takes
//! the op's CRC-32C as it goes; a move's CRC combines its ops'.

use std::collections::HashMap;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::backend::{Backend, Batch, BatchId, Completion, MemKind, Pair, Source, Span};
use crate::workers::Workers;
use crate::Error;

/// The most bytes of one op: large enough that an op's cost is its bytes', small enough that a
/// move's ops spread over the node's workers.
pub const OP_BYTES: u64 = 4 << 20;

const PAIRS: [Pair; 4] = [
    Pair::Local(MemKind::File, MemKind::Host),
    Pair::Local(MemKind::File, MemKind::Pinned),
    Pair::Local(MemKind::Host, MemKind::File),
    Pair::Local(MemKind::Pinned, MemKind::File),
];

/// The stop of each batch running.
type Stops = Arc<Mutex<HashMap<BatchId, Arc<AtomicBool>>>>;

pub struct DiskBackend {
    workers: Arc<Workers>,
    stops: Stops,
}

impl DiskBackend {
    pub(crate) fn new(workers: Arc<Workers>) -> Self {
        Self {
            workers,
            stops: Arc::default(),
        }
    }
}

/// One move as file I/O: the file span, the memory span, and whether the move writes the file.
struct Io {
    file: Span,
    mem: Span,
    write: bool,
    /// Its ops' (offset, CRC-32C, length) so far, and the ops left.
    crcs: Mutex<Vec<(u64, u32, usize)>>,
    left: AtomicUsize,
}

/// A batch's ops left, its first error, and its completion, called once the last op has run.
struct End {
    left: AtomicUsize,
    failed: Mutex<Option<Error>>,
    done: Mutex<Option<Completion>>,
    stop: Arc<AtomicBool>,
    stops: Stops,
    id: BatchId,
}

impl End {
    fn op_done(&self) {
        if self.left.fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        self.stops.lock().unwrap().remove(&self.id);
        let done = self.done.lock().unwrap().take().expect("a batch ends once");
        let result = match self.failed.lock().unwrap().take() {
            Some(e) => Err(e),
            None if self.stop.load(Ordering::Acquire) => Err(Error::Cancelled),
            None => Ok(()),
        };
        done.done(result);
    }
}

/// Runs op `at`+`len` of `io`: the bytes read into or written from its memory, and their CRC.
fn run_op(io: &Io, at: u64, len: usize) -> std::io::Result<u32> {
    let f = &io
        .file
        .mem
        .file()
        .expect("a file span's region is a file")
        .file;
    let offset = io.file.offset + at;
    // SAFETY: within the move's memory span, which the engine hands to this batch alone; ops of
    // one move are disjoint.
    let mem = unsafe { std::slice::from_raw_parts_mut(io.mem.ptr().add(at as usize), len) };
    if io.write {
        f.write_all_at(mem, offset)?;
    } else {
        f.read_exact_at(mem, offset)?;
    }
    Ok(crate::sums::crc32c(mem))
}

impl Backend for DiskBackend {
    fn name(&self) -> &str {
        "disk"
    }

    fn pairs(&self) -> &[Pair] {
        &PAIRS
    }

    fn post(&self, batch: Batch, done: Completion) {
        let ios: Vec<Arc<Io>> = (batch.moves.into_iter())
            .map(|m| {
                let Source::Local(src) = m.src else {
                    unreachable!("a disk move's source is in this process")
                };
                let write = m.dst.kind() == MemKind::File;
                let (file, mem) = if write { (m.dst, src) } else { (src, m.dst) };
                Arc::new(Io {
                    file,
                    mem,
                    write,
                    crcs: Mutex::default(),
                    left: AtomicUsize::new(0),
                })
            })
            .collect();
        // Per move, its ops' (offset, length), each aligned as its file's I/O must be.
        let ops: Vec<Vec<(u64, usize)>> = (ios.iter())
            .map(|io| {
                let align = io.file.mem.file().expect("a file").align;
                let op = OP_BYTES.div_ceil(align) * align;
                let len = io.file.len();
                let at = (0..len).step_by(op as usize);
                at.map(|o| (o, op.min(len - o) as usize)).collect()
            })
            .collect();
        let total: usize = ops.iter().map(Vec::len).sum();
        if total == 0 {
            for (i, io) in ios.iter().enumerate() {
                done.summed(i, crate::sums::crc32c(&[]));
                done.landed(io.file.len());
            }
            done.done(Ok(()));
            return;
        }
        let stop = Arc::new(AtomicBool::new(false));
        self.stops.lock().unwrap().insert(batch.id, stop.clone());
        let end = Arc::new(End {
            left: AtomicUsize::new(total),
            failed: Mutex::default(),
            done: Mutex::new(Some(done)),
            stop,
            stops: self.stops.clone(),
            id: batch.id,
        });
        for (index, (io, io_ops)) in ios.into_iter().zip(ops).enumerate() {
            io.left.store(io_ops.len(), Ordering::Release);
            let node = io.mem.mem.node();
            for (at, len) in io_ops {
                let (io, end) = (io.clone(), end.clone());
                self.workers.spawn(
                    node,
                    Box::new(move || {
                        let skip = end.stop.load(Ordering::Acquire)
                            || end.failed.lock().unwrap().is_some();
                        if !skip {
                            match run_op(&io, at, len) {
                                Ok(crc) => io.crcs.lock().unwrap().push((at, crc, len)),
                                Err(e) => {
                                    end.failed.lock().unwrap().get_or_insert(Error::from(e));
                                }
                            }
                        }
                        if io.left.fetch_sub(1, Ordering::AcqRel) == 1
                            && end.failed.lock().unwrap().is_none()
                            && !end.stop.load(Ordering::Acquire)
                        {
                            let mut parts = std::mem::take(&mut *io.crcs.lock().unwrap());
                            parts.sort_unstable();
                            let crc =
                                crate::sums::crc32c_concat(parts.iter().map(|&(_, c, l)| (l, c)));
                            let guard = end.done.lock().unwrap();
                            let done = guard.as_ref().expect("a batch ends once");
                            done.summed(index, crc);
                            done.landed(io.file.len());
                        }
                        end.op_done();
                    }),
                );
            }
        }
    }

    fn cancel(&self, batch: BatchId) {
        if let Some(stop) = self.stops.lock().unwrap().remove(&batch) {
            stop.store(true, Ordering::Release);
        }
    }
}
