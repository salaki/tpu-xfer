//! A key-value store of TensorStore's gRPC protocol, served from memory: [`GrpcServer`] serves
//! registered host memory, read-only, for peers to read as `grpc://` objects.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::ops::Bound;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use futures::stream::{self, BoxStream, StreamExt};
use tokio::sync::{oneshot, OwnedRwLockReadGuard, RwLock};
use tonic::transport::server::TcpIncoming;
use tonic::{Request, Response, Status, Streaming};

use super::pb::tensorstore_grpc::kvstore::kv_store_service_server::{
    KvStoreService, KvStoreServiceServer,
};
use super::pb::tensorstore_grpc::kvstore::read_response::State;
use super::pb::tensorstore_grpc::kvstore::{
    list_response, DeleteRequest, DeleteResponse, ListRequest, ListResponse, ReadRequest,
    ReadResponse, WriteRequest, WriteResponse,
};
use super::pb::tensorstore_grpc::GenerationAndTimestamp;
use super::WIRE_PART_BYTES;
use crate::{Error, Region};

/// The entries of a `List` response message.
const LIST_ENTRIES: usize = 4096;

const READ_ONLY: &str = "a key-value store of registered memory takes no writes";

pub(super) type ReadStream = BoxStream<'static, Result<ReadResponse, Status>>;
pub(super) type ListStream = BoxStream<'static, Result<ListResponse, Status>>;

/// A value held under a key, and the lease of its readers.
struct Entry {
    generation: Bytes,
    value: Bytes,
    /// Read-locked for the whole of each read of the value; write-locked to wait for them.
    readers: Arc<RwLock<()>>,
}

/// The keys of a store and their values, which each have a generation: the version of the key's
/// write, a number the store counts up, as 8 bytes, big-endian.
pub(super) struct Kv {
    entries: Mutex<BTreeMap<Bytes, Arc<Entry>>>,
    versions: AtomicU64,
}

pub(super) fn generation_of(version: u64) -> Bytes {
    Bytes::copy_from_slice(&version.to_be_bytes())
}

/// A response of one message.
fn one<T: Send + 'static>(message: T) -> BoxStream<'static, Result<T, Status>> {
    stream::iter([Ok(message)]).boxed()
}

impl Kv {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            entries: Mutex::default(),
            versions: AtomicU64::new(0),
        })
    }

    /// Sets the key's value to `value`, a new generation, and returns its version. Reads of the
    /// value the key held before go on reading it.
    pub(super) fn put(&self, key: Bytes, value: Bytes) -> u64 {
        let version = self.versions.fetch_add(1, Ordering::SeqCst) + 1;
        let entry = Entry {
            generation: generation_of(version),
            value,
            readers: Arc::new(RwLock::new(())),
        };
        self.entries.lock().unwrap().insert(key, Arc::new(entry));
        version
    }

    /// Removes the key, once the reads of its value have ended; whether it was there.
    pub(super) async fn withdraw(&self, key: &[u8]) -> bool {
        let Some(entry) = self.entries.lock().unwrap().remove(key) else {
            return false;
        };
        // A read takes the entry's lease under the entries' lock, so once the entry is out of the
        // map, no read starts, and this waits for those that have.
        drop(entry.readers.write().await);
        true
    }

    /// The key's value, and the lease that keeps `withdraw` waiting while the value is read.
    fn lookup(&self, key: &[u8]) -> Option<(Arc<Entry>, OwnedRwLockReadGuard<()>)> {
        let entries = self.entries.lock().unwrap();
        let entry = entries.get(key)?.clone();
        let lease = (entry.readers.clone()).try_read_owned();
        Some((
            entry,
            lease.expect("only a withdrawal write-locks an entry, out of the map"),
        ))
    }

    /// The response of a `Read`: one message that says the key is missing, or that a condition
    /// failed, or the value's byte range in messages of [`WIRE_PART_BYTES`], the first of which
    /// says the value is there, and its generation.
    pub(super) fn read(&self, req: ReadRequest) -> Result<ReadStream, Status> {
        let Some((entry, lease)) = self.lookup(&req.key) else {
            let missing = State::Missing as i32;
            return Ok(one(ReadResponse {
                state: missing,
                ..Default::default()
            }));
        };
        let stamp = Some(GenerationAndTimestamp {
            generation: entry.generation.clone(),
            timestamp: None,
        });
        let wanted = &req.generation_if_equal;
        let unwanted = &req.generation_if_not_equal;
        if (!wanted.is_empty() && *wanted != entry.generation)
            || (!unwanted.is_empty() && *unwanted == entry.generation)
        {
            return Ok(one(ReadResponse {
                state: State::Unspecified as i32,
                generation_and_timestamp: stamp,
                ..Default::default()
            }));
        }
        let len = entry.value.len() as i64;
        let (start, end) = match req.byte_range {
            None => (0, len),
            Some(r) => {
                let start = if r.inclusive_min < 0 {
                    len + r.inclusive_min
                } else {
                    r.inclusive_min
                };
                (
                    start,
                    if r.exclusive_max == -1 {
                        len
                    } else {
                        r.exclusive_max
                    },
                )
            }
        };
        if !(0 <= start && start <= end && end <= len) {
            return Err(Status::out_of_range(format!(
                "the byte range [{start}, {end}) is not within the value of {len} bytes"
            )));
        }
        let value = entry.value.slice(start as usize..end as usize);
        let at: Vec<usize> = match value.is_empty() {
            true => vec![0],
            false => (0..value.len()).step_by(WIRE_PART_BYTES).collect(),
        };
        let messages = stream::iter(at).map(move |at| {
            // The stream holds the lease until it is dropped.
            let _lease = &lease;
            let part = value.slice(at..(at + WIRE_PART_BYTES).min(value.len()));
            let mut message = ReadResponse {
                value_part: part,
                ..Default::default()
            };
            if at == 0 {
                message.state = State::Value as i32;
                message.generation_and_timestamp = stamp.clone();
            }
            Ok(message)
        });
        Ok(messages.boxed())
    }

    /// The response of a `List`: the keys of the request's range with their sizes.
    pub(super) fn list(&self, req: ListRequest) -> ListStream {
        let range = req.range.unwrap_or_default();
        let strip = req.strip_prefix_length as usize;
        let (min, max) = (&range.inclusive_min[..], &range.exclusive_max[..]);
        let upper = if max.is_empty() {
            Bound::Unbounded
        } else {
            Bound::Excluded(max)
        };
        // A range that ends before it starts is empty; the map would panic on it.
        let backwards = !max.is_empty() && min > max;
        let entries: Vec<list_response::Entry> = if backwards {
            Vec::new()
        } else {
            let map = self.entries.lock().unwrap();
            let listed = map.range::<[u8], _>((Bound::Included(min), upper));
            let keyed = listed.map(|(key, entry)| list_response::Entry {
                key: key.slice(strip.min(key.len())..),
                size: entry.value.len() as i64,
            });
            keyed.collect()
        };
        let messages: Vec<_> = (entries.chunks(LIST_ENTRIES))
            .map(|chunk| ListResponse {
                status: None,
                entry: chunk.to_vec(),
            })
            .collect();
        if messages.is_empty() {
            return one(ListResponse::default());
        }
        stream::iter(messages.into_iter().map(Ok)).boxed()
    }
}

/// The service of a [`Kv`] that takes no writes.
struct ReadOnly(Arc<Kv>);

#[tonic::async_trait]
impl KvStoreService for ReadOnly {
    type ReadStream = ReadStream;
    type ListStream = ListStream;

    async fn read(&self, req: Request<ReadRequest>) -> Result<Response<Self::ReadStream>, Status> {
        self.0.read(req.into_inner()).map(Response::new)
    }

    async fn write(
        &self,
        _: Request<Streaming<WriteRequest>>,
    ) -> Result<Response<WriteResponse>, Status> {
        Err(Status::unimplemented(READ_ONLY))
    }

    async fn delete(&self, _: Request<DeleteRequest>) -> Result<Response<DeleteResponse>, Status> {
        Err(Status::unimplemented(READ_ONLY))
    }

    async fn list(&self, req: Request<ListRequest>) -> Result<Response<Self::ListStream>, Status> {
        Ok(Response::new(self.0.list(req.into_inner())))
    }
}

/// Serves `service` on `listen` (`host:port`; port 0 picks one) from the runtime this runs in,
/// until the returned sender is dropped or sent to: the address it listens on, and that sender.
pub(super) fn serve<S: KvStoreService>(
    service: S,
    listen: &str,
) -> Result<(SocketAddr, oneshot::Sender<()>), Error> {
    let addr: SocketAddr = (listen.parse())
        .map_err(|_| Error::Invalid(format!("listen address {listen:?} is not ip:port")))?;
    let incoming = TcpIncoming::bind(addr)?.with_nodelay(Some(true));
    let addr = incoming.local_addr()?;
    let (stop, stopped) = oneshot::channel::<()>();
    let server = tonic::transport::Server::builder()
        .add_service(KvStoreServiceServer::new(service))
        .serve_with_incoming_shutdown(incoming, async {
            let _ = stopped.await;
        });
    tokio::spawn(server);
    Ok((addr, stop))
}

/// A server of registered host memory, as the values of keys of a key-value store, for peers to
/// read as `grpc://host:port/key` objects. A key's generation is its version: a number the
/// server counts up at each [`Self::publish`], as 8 bytes, big-endian, so that a reader that
/// looked a key up reads only that publication. The server is read-only: a write or a delete
/// answers `UNIMPLEMENTED`. Dropping it stops it listening; the reads that have started finish.
pub struct GrpcServer {
    addr: SocketAddr,
    kv: Arc<Kv>,
    _stop: oneshot::Sender<()>,
}

impl GrpcServer {
    /// Starts a server on `listen` (`host:port`; port 0 picks one), from the current runtime.
    pub async fn bind(listen: &str) -> Result<Self, Error> {
        let kv = Kv::new();
        let (addr, stop) = serve(ReadOnly(kv.clone()), listen)?;
        Ok(Self {
            addr,
            kv,
            _stop: stop,
        })
    }

    /// The address the server listens on.
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Serves `len` bytes at `offset` of the host region `region`, in place, as the value of
    /// `key` (as `grpc://host:port/key` names it), replacing any value the key holds: reads of
    /// the replaced value go on reading it. Returns the key's version, its new generation.
    ///
    /// # Safety
    /// Nothing writes those bytes of the region until [`Self::withdraw`] has returned for the
    /// key, or the key has been published again and the reads of the earlier value have ended.
    pub unsafe fn publish(
        &self,
        key: &str,
        region: &Region,
        offset: u64,
        len: u64,
    ) -> Result<u64, Error> {
        if key.is_empty() {
            return Err(Error::Invalid("a key is not empty".into()));
        }
        // SAFETY: the caller's word, as above.
        let value = unsafe { region.lend(offset, len) }?;
        Ok(self.kv.put(Bytes::from(format!("/{key}")), value))
    }

    /// Stops serving `key`, and waits for the reads of its value to end, after which its memory
    /// may be written; whether the key was published.
    pub async fn withdraw(&self, key: &str) -> bool {
        self.kv.withdraw(format!("/{key}").as_bytes()).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::grpc::pb::tensorstore_grpc::{ByteRange, KeyRange};

    fn read_of(key: &'static [u8]) -> ReadRequest {
        ReadRequest {
            key: Bytes::from_static(key),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn withdrawing_a_key_waits_for_the_reads_of_it_and_no_read_starts_after() {
        let kv = Kv::new();
        let value = Bytes::from(vec![7u8; 3 * WIRE_PART_BYTES]);
        kv.put(Bytes::from_static(b"/k"), value);
        let mut reading = kv.read(read_of(b"/k")).unwrap();
        // The read is under way once it has sent its first part.
        let first = reading.next().await.unwrap().unwrap();
        assert_eq!(first.state, State::Value as i32);
        assert_eq!(first.value_part.len(), WIRE_PART_BYTES);

        let withdrawing = tokio::spawn({
            let kv = kv.clone();
            async move { kv.withdraw(b"/k").await }
        });
        for _ in 0..20 {
            tokio::task::yield_now().await;
        }
        assert!(!withdrawing.is_finished());
        // The key is out of the store: a read that starts now finds it missing.
        let gone = kv.read(read_of(b"/k")).unwrap().next().await;
        assert_eq!(gone.unwrap().unwrap().state, State::Missing as i32);
        // The read under way goes on to its end, and withdrawing ends when it has.
        let rest: Vec<_> = reading.collect().await;
        assert_eq!(rest.len(), 2);
        assert!(rest
            .iter()
            .all(|m| m.as_ref().unwrap().value_part.len() == WIRE_PART_BYTES));
        assert!(withdrawing.await.unwrap());
        assert!(!kv.withdraw(b"/k").await);
    }

    #[tokio::test]
    async fn a_read_is_of_a_byte_range_and_a_generation_condition_and_a_bad_range_is_refused() {
        let kv = Kv::new();
        let value: Bytes = (0..100u8).collect::<Vec<_>>().into();
        let version = kv.put(Bytes::from_static(b"/k"), value);
        let read = |range: Option<(i64, i64)>, equal: &[u8]| {
            let mut req = read_of(b"/k");
            req.byte_range = range.map(|(a, b)| ByteRange {
                inclusive_min: a,
                exclusive_max: b,
            });
            req.generation_if_equal = Bytes::copy_from_slice(equal);
            kv.read(req)
        };
        let whole = |m: Vec<Result<ReadResponse, Status>>| {
            let parts = m.into_iter().map(|m| m.unwrap().value_part.to_vec());
            parts.collect::<Vec<_>>().concat()
        };
        let got = read(Some((10, 20)), &[]).unwrap().collect::<Vec<_>>().await;
        assert_eq!(whole(got), (10..20u8).collect::<Vec<_>>());
        // From the end, and to the end.
        let got = read(Some((-5, -1)), &[]).unwrap().collect::<Vec<_>>().await;
        assert_eq!(whole(got), (95..100u8).collect::<Vec<_>>());
        // The empty range at the start names the generation and holds no byte.
        let got = read(Some((0, 0)), &[]).unwrap().collect::<Vec<_>>().await;
        assert_eq!(got.len(), 1);
        let first = got[0].as_ref().unwrap();
        let named = first.generation_and_timestamp.as_ref().unwrap();
        assert_eq!(named.generation, generation_of(version));
        assert!(first.value_part.is_empty());
        // A generation other than the key's is not read.
        let got = read(None, &[9]).unwrap().next().await.unwrap().unwrap();
        assert_eq!(got.state, State::Unspecified as i32);
        for bad in [(5, 101), (50, 10), (-101, -1)] {
            let e = read(Some(bad), &[]).err().expect("refused");
            assert_eq!(e.code(), tonic::Code::OutOfRange, "{bad:?}");
        }
    }

    #[tokio::test]
    async fn a_list_is_of_a_key_range_with_sizes_and_a_backwards_range_is_empty() {
        let kv = Kv::new();
        for (key, n) in [("/a/1", 1), ("/a/2", 2), ("/b", 3)] {
            kv.put(Bytes::from(key), Bytes::from(vec![0u8; n]));
        }
        let list = |min: &str, max: &str, strip: u64| {
            let range = KeyRange {
                inclusive_min: Bytes::from(min.to_string()),
                exclusive_max: Bytes::from(max.to_string()),
            };
            let req = ListRequest {
                range: Some(range),
                strip_prefix_length: strip,
                ..Default::default()
            };
            let listed = kv.list(req).collect::<Vec<_>>();
            async move {
                let messages = listed.await.into_iter().map(Result::unwrap);
                let entries = messages.flat_map(|m| m.entry).map(|e| (e.key, e.size));
                entries
                    .map(|(k, n)| (String::from_utf8(k.to_vec()).unwrap(), n))
                    .collect::<Vec<_>>()
            }
        };
        assert_eq!(
            list("/a/", "/a0", 0).await,
            [("/a/1".to_string(), 1), ("/a/2".to_string(), 2)]
        );
        assert_eq!(
            list("/a/", "/a0", 3).await,
            [("1".to_string(), 1), ("2".to_string(), 2)]
        );
        assert_eq!(list("", "", 0).await.len(), 3);
        assert_eq!(list("/b", "/b\0", 0).await, [("/b".to_string(), 3)]);
        assert!(list("/z", "/a", 0).await.is_empty());
    }
}
