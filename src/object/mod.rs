//! The `object` backend (feature `gcs`): moves between objects of object stores, GCS's or a local
//! directory's, or of gRPC key-value servers (`grpc`, feature `grpc`), and host memory of this
//! process. A read is cut into ranges of at most
//! [`RANGE_BYTES`], each a ranged GET whose body lands in the move's memory as it arrives, its
//! CRC-32C taken as it goes; a move's CRC combines its ranges'. A read of a GCS object looked up
//! is of the generation looked up, so that a writer replacing the object makes the read fail as
//! not found rather than land another generation's bytes. A write is one upload per object,
//! in parts. GCS's throttled requests are attempted again for as long as `throttle` says.
//!
//! Beside it: [`Objects`], the stores' keyed reads and writes that the backend makes, for callers
//! of their own; and [`land`], which lands a body in memory.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures::{Stream, StreamExt};
use tokio::runtime::Handle;
use tokio::sync::{watch, Semaphore};
use tokio::task::JoinSet;

use crate::agent::SpanLent;
use crate::backend::{Backend, Batch, BatchId, Completion, MemKind, Move, Pair, Source, Span};
use crate::Error;

#[cfg(any(test, feature = "fake-gcs"))]
pub mod fake;
#[cfg(feature = "grpc")]
pub mod grpc;
mod store;
mod throttle;

pub use store::{HttpCounts, HttpOptions, ObjectInfo, Objects, PART_BYTES};
pub use throttle::{totals, Body, Totals};

/// What a call of [`Objects`] fails with.
#[derive(Debug, thiserror::Error)]
pub enum ObjectError {
    /// A key or an option refused as given.
    #[error("{0}")]
    Invalid(String),
    #[error("store: {0}")]
    Store(#[from] object_store::Error),
    /// GCS throttled a request for longer than the library waits (`throttle`); `source` is the
    /// last attempt's error.
    #[error(
        "{key}: GCS still throttles the request after {attempts} attempts and {waited:?} of \
         waits ({total}): {source}"
    )]
    Throttled {
        key: String,
        attempts: u32,
        waited: Duration,
        total: Totals,
        source: Box<ObjectError>,
    },
}

pub type Result<T> = std::result::Result<T, ObjectError>;

impl From<ObjectError> for Error {
    /// An object that is not there when it is read is an `Io` error of kind `NotFound`, as one
    /// that is not there when it is looked up is: so is a GCS generation replaced since then.
    fn from(e: ObjectError) -> Self {
        match e {
            ObjectError::Invalid(m) => Error::Invalid(m),
            e @ ObjectError::Store(object_store::Error::NotFound { .. }) => {
                std::io::Error::new(std::io::ErrorKind::NotFound, e.to_string()).into()
            }
            e => backend_error(e.to_string()),
        }
    }
}

fn backend_error(msg: String) -> Error {
    Error::Backend {
        name: "object".into(),
        msg,
    }
}

/// The most bytes of one ranged GET: large enough that a request's cost is its bytes', small
/// enough that a move's ranges spread over the requests in flight.
pub const RANGE_BYTES: u64 = 16 << 20;

/// The ranged GETs and uploads of the backend in flight at once, at most.
pub const MAX_REQUESTS: usize = 512;

/// The reads of a gRPC server's objects in flight at once, at most. With 32 connections to each
/// server, an earlier reader of the protocol read fastest at this many, 1.5x as fast as at four
/// connections and 512 reads.
pub const GRPC_MAX_REQUESTS: usize = 1024;

/// Splits `[0, bytes)` into consecutive ranges of at most `step` bytes.
pub fn ranges(bytes: u64, step: u64) -> Vec<Range<u64>> {
    (0..bytes.div_ceil(step))
        .map(|i| i * step..((i + 1) * step).min(bytes))
        .collect()
}

/// The time [`land`] spends copying bodies into place and summing them, in ns, over the bodies
/// it lands with it.
#[derive(Debug, Default)]
pub struct LandTimes {
    pub copy_ns: AtomicU64,
    pub crc_ns: AtomicU64,
}

/// Why [`land`] failed.
#[derive(Debug)]
pub enum LandError<E> {
    /// The body's own error.
    Body(E),
    /// The body held more bytes than its destination.
    Long,
    /// The body ended after this many bytes, short of its destination.
    Short(u64),
}

fn add(counter: &AtomicU64, since: Instant) {
    counter.fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Copies `body`'s pieces into `dst` as they arrive, taking their CRC-32C as it goes, and returns
/// it once the body has ended with `dst` full.
pub async fn land<E>(
    mut body: impl Stream<Item = std::result::Result<Bytes, E>> + Unpin,
    dst: &mut [u8],
    times: &LandTimes,
) -> std::result::Result<u32, LandError<E>> {
    let (mut at, mut crc) = (0, 0u32);
    while let Some(piece) = body.next().await {
        let piece = piece.map_err(LandError::Body)?;
        let end = at + piece.len();
        if end > dst.len() {
            return Err(LandError::Long);
        }
        let c = Instant::now();
        dst[at..end].copy_from_slice(&piece);
        let k = Instant::now();
        crc = crate::sums::crc32c_append(crc, &piece);
        times
            .copy_ns
            .fetch_add((k - c).as_nanos() as u64, Ordering::Relaxed);
        add(&times.crc_ns, k);
        at = end;
    }
    if at != dst.len() {
        return Err(LandError::Short(at as u64));
    }
    Ok(crc)
}

/// A registered object: the store it is in, its key there, and the CRC-32C and generation the
/// store reported for it when it was registered, if it was looked up.
pub(crate) struct ObjectMem {
    pub(crate) objects: Arc<Objects>,
    pub(crate) key: String,
    pub(crate) crc32c: Option<u32>,
    pub(crate) generation: Option<String>,
}

/// The stores of the objects registered, one per root: one client serves every object of a GCS
/// bucket.
#[derive(Default)]
pub(crate) struct Stores(pub(crate) Mutex<HashMap<String, Arc<Objects>>>);

impl Stores {
    /// The store of the object at `url`, and the object's key in it: `gs://bucket/key` is GCS's,
    /// `grpc://host:port/key[?query]` is a gRPC server's (one store for each query), and a path
    /// is a file of its directory's store.
    pub(crate) fn object(&self, url: &str) -> std::result::Result<(Arc<Objects>, String), Error> {
        let named = || Error::Invalid(format!("{url} names no object"));
        let (root, key) = match url.strip_prefix("gs://") {
            Some(rest) => {
                let (bucket, key) = rest.split_once('/').ok_or_else(named)?;
                (format!("gs://{bucket}"), key.to_string())
            }
            None if url.starts_with("grpc://") => {
                let rest = url
                    .strip_prefix("grpc://")
                    .expect("the guard names the scheme");
                let (rest, query) = rest.split_once('?').unwrap_or((rest, ""));
                let (addr, key) = rest.split_once('/').ok_or_else(named)?;
                let query = if query.is_empty() {
                    String::new()
                } else {
                    format!("?{query}")
                };
                (format!("grpc://{addr}{query}"), key.to_string())
            }
            None => {
                let path = std::path::Path::new(url);
                let key = path
                    .file_name()
                    .and_then(|k| k.to_str())
                    .ok_or_else(named)?;
                let dir = path.parent().and_then(|d| d.to_str()).unwrap_or("");
                let dir = if dir.is_empty() { "." } else { dir };
                (dir.to_string(), key.to_string())
            }
        };
        if key.is_empty() {
            return Err(named());
        }
        let mut stores = self.0.lock().unwrap();
        if let Some(objects) = stores.get(&root) {
            return Ok((objects.clone(), key));
        }
        let objects = Arc::new(Objects::open(
            &root,
            &HttpOptions::default(),
            Arc::default(),
        )?);
        stores.insert(root, objects.clone());
        Ok((objects, key))
    }
}

const PAIRS: [Pair; 4] = [
    Pair::Local(MemKind::Object, MemKind::Host),
    Pair::Local(MemKind::Object, MemKind::Pinned),
    Pair::Local(MemKind::Host, MemKind::Object),
    Pair::Local(MemKind::Pinned, MemKind::Object),
];

/// The stop of each batch running.
type Stops = Arc<Mutex<HashMap<BatchId, watch::Sender<bool>>>>;

/// The requests in flight at once, at most, of the backend's objects of stores and of its
/// objects of gRPC servers.
struct Requests {
    stores: Arc<Semaphore>,
    grpc: Arc<Semaphore>,
}

impl Requests {
    fn of(&self, objects: &Objects) -> Arc<Semaphore> {
        let requests = if objects.is_grpc() {
            &self.grpc
        } else {
            &self.stores
        };
        requests.clone()
    }
}

pub(crate) struct ObjectBackend {
    rt: Handle,
    requests: Arc<Requests>,
    stops: Stops,
    times: Arc<LandTimes>,
}

impl ObjectBackend {
    pub(crate) fn new(rt: Handle) -> Self {
        Self {
            rt,
            requests: Arc::new(Requests {
                stores: Arc::new(Semaphore::new(MAX_REQUESTS)),
                grpc: Arc::new(Semaphore::new(GRPC_MAX_REQUESTS)),
            }),
            stops: Arc::default(),
            times: Arc::default(),
        }
    }
}

impl Backend for ObjectBackend {
    fn name(&self) -> &str {
        "object"
    }

    fn pairs(&self) -> &[Pair] {
        &PAIRS
    }

    fn post(&self, batch: Batch, done: Completion) {
        let (tx, stop) = watch::channel(false);
        self.stops.lock().unwrap().insert(batch.id, tx);
        let (stops, requests, times) = (
            self.stops.clone(),
            self.requests.clone(),
            self.times.clone(),
        );
        self.rt.spawn(async move {
            let writes = (batch.moves.first()).is_some_and(|m| m.dst.kind() == MemKind::Object);
            let result = if writes {
                write(&batch.moves, &done, &requests.stores, &stop).await
            } else {
                read(batch.moves, &done, requests, times, stop.clone()).await
            };
            stops.lock().unwrap().remove(&batch.id);
            let cancelled = *stop.borrow();
            done.done(match result {
                Ok(()) if cancelled => Err(Error::Cancelled),
                r => r,
            });
        });
    }

    fn cancel(&self, batch: BatchId) {
        if let Some(stop) = self.stops.lock().unwrap().remove(&batch) {
            stop.send_replace(true);
        }
    }
}

/// Resolves once `stop` is set.
async fn stopped(stop: &mut watch::Receiver<bool>) {
    if stop.wait_for(|s| *s).await.is_err() {
        std::future::pending::<()>().await;
    }
}

/// The object a span of an object region is.
fn object_of(m: &Span) -> &ObjectMem {
    m.mem
        .object()
        .expect("an object span's region is an object")
}

/// Reads each move's object bytes into its memory, in ranges, up to `requests` of each kind of
/// store at once, until they have landed, one fails, or `stop` is set; every range has ended when
/// this returns.
async fn read(
    moves: Vec<Move>,
    done: &Completion,
    requests: Arc<Requests>,
    times: Arc<LandTimes>,
    mut stop: watch::Receiver<bool>,
) -> std::result::Result<(), Error> {
    // Per move, its ranges' (offset, CRC-32C, length) so far, and the ranges left.
    let mut parts: Vec<Vec<(u64, u32, usize)>> = Vec::with_capacity(moves.len());
    let mut left = Vec::with_capacity(moves.len());
    let mut lens = Vec::with_capacity(moves.len());
    let mut reads = JoinSet::new();
    for (index, m) in moves.into_iter().enumerate() {
        let Source::Local(src) = m.src else {
            unreachable!("an object move's source is in this process")
        };
        let rs = ranges(src.len(), RANGE_BYTES);
        parts.push(Vec::with_capacity(rs.len()));
        left.push(rs.len());
        lens.push(src.len());
        if rs.is_empty() {
            done.summed(index, crate::sums::crc32c(&[]));
            done.landed(0);
        }
        for r in rs {
            let object = object_of(&src);
            let (objects, key) = (object.objects.clone(), object.key.clone());
            let generation = object.generation.clone();
            let (requests, times, dst) = (requests.of(&objects), times.clone(), m.dst.clone());
            let range = src.offset + r.start..src.offset + r.end;
            reads.spawn(async move {
                let _permit = requests.acquire_owned().await.expect("never closed");
                let body = (objects.get_generation_range(&key, generation, range.clone())).await?;
                let len = (r.end - r.start) as usize;
                // SAFETY: bytes `r` of the move's memory, which the engine hands to this batch
                // alone, and which no other range of it writes.
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(dst.ptr().add(r.start as usize), len) };
                let crc = land(body, dst, &times).await.map_err(|e| {
                    let msg = match e {
                        LandError::Body(e) => return Error::from(e),
                        LandError::Long => format!("{key}: range {range:?} returned more bytes"),
                        LandError::Short(n) => {
                            format!("{key}: range {range:?} ended at byte {}", range.start + n)
                        }
                    };
                    backend_error(msg)
                })?;
                Ok::<_, Error>((index, r.start, crc, len))
            });
        }
    }
    loop {
        let joined = tokio::select! {
            () = stopped(&mut stop) => None,
            joined = reads.join_next() => match joined {
                None => return Ok(()),
                joined => joined,
            },
        };
        let (index, at, crc, len) = match joined {
            Some(Ok(Ok(range))) => range,
            Some(Ok(Err(e))) => {
                reads.shutdown().await;
                return Err(e);
            }
            Some(Err(e)) => {
                reads.shutdown().await;
                std::panic::resume_unwind(e.into_panic());
            }
            None => {
                reads.shutdown().await;
                return Ok(());
            }
        };
        parts[index].push((at, crc, len));
        left[index] -= 1;
        if left[index] == 0 {
            let mut p = std::mem::take(&mut parts[index]);
            p.sort_unstable();
            done.summed(
                index,
                crate::sums::crc32c_concat(p.iter().map(|&(_, c, l)| (l, c))),
            );
            done.landed(lens[index]);
        }
    }
}

/// Writes the memory of each object's moves, which make the object up in order, as the object:
/// an upload per object, up to `requests` at once. Once `stop` is set or an upload fails, no
/// upload starts another part; every upload has ended when this returns.
async fn write(
    moves: &[Move],
    done: &Completion,
    requests: &Semaphore,
    stop: &watch::Receiver<bool>,
) -> std::result::Result<(), Error> {
    let failed = AtomicBool::new(false);
    let stopping = || failed.load(Ordering::Acquire) || *stop.borrow();
    let mut first = 0;
    let mut uploads = Vec::new();
    for group in moves.chunk_by(|a, b| a.dst.mem.id == b.dst.mem.id) {
        let (at, failed, stopping) = (first, &failed, &stopping);
        first += group.len();
        uploads.push(async move {
            let _permit = requests.acquire().await.expect("never closed");
            let data: Vec<Bytes> = (group.iter())
                .map(|m| {
                    let Source::Local(src) = &m.src else {
                        unreachable!("an object move's source is in this process")
                    };
                    Bytes::from_owner(SpanLent(src.clone()))
                })
                .collect();
            let crcs: Vec<u32> = data.iter().map(|d| crate::sums::crc32c(d)).collect();
            let object = object_of(&group[0].dst);
            match object
                .objects
                .put_unless(&object.key, &data, stopping)
                .await
            {
                Ok(true) => {
                    for (i, (m, crc)) in group.iter().zip(crcs).enumerate() {
                        done.summed(at + i, crc);
                        done.landed(m.dst.len());
                    }
                    Ok(())
                }
                Ok(false) => Ok(()),
                Err(e) => {
                    failed.store(true, Ordering::Release);
                    Err(Error::from(e))
                }
            }
        });
    }
    let ended = futures::future::join_all(uploads).await;
    ended.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_cover_the_file_in_order() {
        assert_eq!(ranges(10, 4), vec![0..4, 4..8, 8..10]);
        assert_eq!(ranges(8, 4), vec![0..4, 4..8]);
        assert_eq!(ranges(3, 64), vec![0..3]);
    }

    #[test]
    fn combined_range_crcs_equal_the_whole_files() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7 % 256) as u8).collect();
        let crc = ranges(1000, 64).iter().fold(0, |acc, r| {
            let part = &data[r.start as usize..r.end as usize];
            crc32c::crc32c_combine(acc, crc32c::crc32c(part), part.len())
        });
        assert_eq!(crc, crc32c::crc32c(&data));
    }
}
