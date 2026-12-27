//! The `grpc://` source of the `object` backend (feature `grpc`): the keys of key-value stores
//! that speak TensorStore's gRPC protocol, read as objects. `grpc://host:port/key` is the key
//! `/key` of the server at `host:port`; a server's keys are the absolute paths it holds, which
//! is how the protocol's servers name them. A read is cut into ranges, each a `Read` request of
//! one byte range whose streamed `value_Ok::<_, ObjectError>(read.part().await?.map(|part| (part, read)))`s land in the move's memory as they arrive, as a
//! GCS range's body does. A registered object is read at the generation the server reported when
//! it was looked up (`generation_if_equal`), so that a writer replacing the key makes the read
//! fail as not found rather than land another generation's bytes. A read that fails part way
//! resumes from its next byte, at the same generation.
//!
//! A server is reached over `channels` HTTP/2 connections that requests take in turn, made on
//! first use. A request that fails with a status that a later attempt may not (unavailable,
//! deadline exceeded, resource exhausted, aborted, unknown, internal, or cancelled, which is how
//! a request that passes its timeout fails) is attempted again after a wait that doubles, up to
//! `attempts` times. The URL's query sets these: `channels`, `attempts`, `backoff_ms` (the first
//! wait) and `timeout_ms` (of each request).
//!
//! Beside the source: [`GrpcServer`], which serves registered host memory as such a store, and
//! the fake server of the tests (feature `fake-grpc`).

use std::future::Future;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use futures::stream::{self, StreamExt};
use tonic::transport::{Channel, Endpoint};
use tonic::{Code, Status, Streaming};

use super::{Body, ObjectError, ObjectInfo, Result};

#[cfg(any(test, feature = "fake-grpc"))]
pub mod fake;
mod serve;

pub use serve::GrpcServer;

/// The code generated from the protos of `proto/`.
#[allow(clippy::all, dead_code)]
pub(crate) mod pb {
    pub mod google {
        pub mod rpc {
            tonic::include_proto!("google.rpc");
        }
    }
    pub mod tensorstore_grpc {
        tonic::include_proto!("tensorstore_grpc");
        pub mod kvstore {
            tonic::include_proto!("tensorstore_grpc.kvstore");
        }
    }
}

use pb::tensorstore_grpc::kvstore::kv_store_service_client::KvStoreServiceClient;
use pb::tensorstore_grpc::kvstore::read_response::State;
use pb::tensorstore_grpc::kvstore::{
    DeleteRequest, ListRequest, ReadRequest, ReadResponse, WriteRequest,
};
use pb::tensorstore_grpc::{ByteRange, KeyRange, StatusMessage};

/// The most value bytes of a message of a `Read` response or a `Write` request. TensorStore's
/// server sends no more, which keeps every message far under gRPC's 4 MiB default cap.
pub(crate) const WIRE_PART_BYTES: usize = 1 << 20;

/// The most bytes of a message the source takes, a list's entries or a server's value part.
const MAX_MESSAGE_BYTES: usize = 64 << 20;

// HTTP/2 flow-control windows of each stream and of each connection, in bytes: a part is 1 MiB,
// so a window of many parts keeps a stream, and a connection's streams, sending while the reader
// drains them.
const STREAM_WINDOW: u32 = 16 << 20;
const CONNECTION_WINDOW: u32 = 256 << 20;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// How a server is reached; the query of a `grpc://` URL sets each (see the module docs).
#[derive(Debug, Clone, PartialEq, Eq)]
struct Options {
    /// HTTP/2 connections to the server, each its own TCP connection.
    channels: usize,
    /// The attempts of a request, the first included.
    attempts: u32,
    /// The wait before the second attempt; each wait after is twice the one before, to eight
    /// times this, jittered down by up to half.
    backoff: Duration,
    /// The deadline of each attempt.
    timeout: Duration,
}

impl Default for Options {
    fn default() -> Self {
        // 32 connections: an earlier reader of the protocol read 1.5x as fast as at 4.
        Self {
            channels: 32,
            attempts: 5,
            backoff: Duration::from_secs(1),
            timeout: Duration::from_secs(300),
        }
    }
}

/// The `host:port`, the path (as the keys' prefix, without a trailing `/`) and the options of
/// the root `grpc://host:port[/path][?query]`.
fn parse(root: &str) -> Result<(String, String, Options)> {
    let invalid = |msg: &str| ObjectError::Invalid(format!("{root}: {msg}"));
    let rest = (root.strip_prefix("grpc://")).ok_or_else(|| invalid("not a grpc:// URL"))?;
    let (rest, query) = rest.split_once('?').unwrap_or((rest, ""));
    let (addr, path) = rest.split_once('/').unwrap_or((rest, ""));
    let port = addr
        .rsplit_once(':')
        .map(|(host, port)| (host, port.parse::<u16>()));
    if !matches!(port, Some((host, Ok(_))) if !host.is_empty()) {
        return Err(invalid("the server is host:port"));
    }
    let mut opts = Options::default();
    for item in query.split('&').filter(|i| !i.is_empty()) {
        let (name, value) = item
            .split_once('=')
            .ok_or_else(|| invalid("a query item is a=b"))?;
        let n: u32 = value
            .parse()
            .map_err(|_| invalid("a query value is a number"))?;
        match (name, n) {
            ("channels", 1..) => opts.channels = n as usize,
            ("attempts", 1..) => opts.attempts = n,
            ("backoff_ms", _) => opts.backoff = Duration::from_millis(n.into()),
            ("timeout_ms", 1..) => opts.timeout = Duration::from_millis(n.into()),
            _ => {
                return Err(invalid(
                    "an unknown query item, or a zero where one is positive",
                ))
            }
        }
    }
    let prefix = match path.trim_end_matches('/') {
        "" => String::new(),
        path => format!("/{path}"),
    };
    Ok((addr.to_string(), prefix, opts))
}

/// Whether a request that failed with `code` may succeed when attempted again: the server or the
/// network failed it, or the server is busy, not the request.
fn transient(code: Code) -> bool {
    matches!(
        code,
        Code::Unavailable
            | Code::DeadlineExceeded
            | Code::ResourceExhausted
            | Code::Aborted
            | Code::Unknown
            | Code::Internal
            | Code::Cancelled
    )
}

/// The non-OK status that a server put in the message of a response, as a `Status`.
fn check_status(status: &Option<StatusMessage>) -> std::result::Result<(), Status> {
    match status {
        Some(m) if m.code != 0 => Err(Status::new(
            Code::from_i32(m.code),
            String::from_utf8_lossy(&m.message).into_owned(),
        )),
        _ => Ok(()),
    }
}

/// A generation as the string that `ObjectInfo` and the backend carry it as, hex; `None` for a
/// server that gives none.
fn hex(generation: &[u8]) -> Option<String> {
    let digits: String = generation.iter().map(|b| format!("{b:02x}")).collect();
    (!digits.is_empty()).then_some(digits)
}

fn unhex(generation: &str) -> Result<Bytes> {
    let bad = || ObjectError::Invalid(format!("{generation:?} is not a generation"));
    if !generation.is_ascii() || !generation.len().is_multiple_of(2) {
        return Err(bad());
    }
    (0..generation.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&generation[i..i + 2], 16).map_err(|_| bad()))
        .collect::<Result<Vec<u8>>>()
        .map(Bytes::from)
}

type Client = KvStoreServiceClient<Channel>;

/// One server's keys under a prefix of them, reached over [`Options::channels`] connections.
#[derive(Clone)]
pub(crate) struct GrpcStore(Arc<Inner>);

struct Inner {
    addr: String,
    /// What precedes the keys on the server: empty, or `/` and a path.
    prefix: String,
    opts: Options,
    endpoint: Endpoint,
    /// The connections, made on first use from inside the runtime that uses them.
    clients: OnceLock<Vec<Client>>,
    next: AtomicUsize,
}

impl GrpcStore {
    /// The store of `root` (`grpc://host:port[/prefix][?query]`), connecting on first use.
    pub(crate) fn open(root: &str) -> Result<Self> {
        let (addr, prefix, opts) = parse(root)?;
        let endpoint = Endpoint::from_shared(format!("http://{addr}"))
            .map_err(|e| ObjectError::Invalid(format!("{root}: {e}")))?
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(opts.timeout)
            .tcp_nodelay(true)
            .http2_keep_alive_interval(Duration::from_secs(30))
            .keep_alive_timeout(Duration::from_secs(20))
            .initial_stream_window_size(STREAM_WINDOW)
            .initial_connection_window_size(CONNECTION_WINDOW);
        Ok(Self(Arc::new(Inner {
            addr,
            prefix,
            opts,
            endpoint,
            clients: OnceLock::new(),
            next: AtomicUsize::new(0),
        })))
    }

    /// The next connection in turn. Called from a task of the runtime that uses the store.
    fn client(&self) -> Client {
        let clients = self.0.clients.get_or_init(|| {
            let made = |_| {
                let channel = self.0.endpoint.connect_lazy();
                KvStoreServiceClient::new(channel).max_decoding_message_size(MAX_MESSAGE_BYTES)
            };
            (0..self.0.opts.channels).map(made).collect()
        });
        clients[self.0.next.fetch_add(1, Ordering::Relaxed) % clients.len()].clone()
    }

    /// The key as the server names it.
    fn wire(&self, key: &str) -> Bytes {
        Bytes::from(format!("{}/{key}", self.0.prefix))
    }

    /// The error that `status` of a request about `key` is.
    fn error(&self, key: &str, status: &Status) -> ObjectError {
        let mut msg = format!(
            "{} {key}: {:?}: {}",
            self.0.addr,
            status.code(),
            status.message()
        );
        if status.code() == Code::Unavailable {
            msg += " (is the server up, and reachable from this host?)";
        }
        let (path, source) = (key.to_string(), msg.clone().into());
        ObjectError::Store(match status.code() {
            Code::NotFound => object_store::Error::NotFound { path, source },
            Code::PermissionDenied => object_store::Error::PermissionDenied { path, source },
            Code::Unauthenticated => object_store::Error::Unauthenticated { path, source },
            _ => object_store::Error::Generic {
                store: "gRPC",
                source: msg.into(),
            },
        })
    }

    /// After `status` failed an attempt of a request about `key`, the `failures`th: waits for the
    /// next attempt, or returns the error that ends the request.
    async fn again(&self, key: &str, status: Status, failures: &mut u32) -> Result<()> {
        *failures += 1;
        if !transient(status.code()) || *failures >= self.0.opts.attempts {
            return Err(self.error(key, &status));
        }
        let wait = self.0.opts.backoff * (1 << (*failures - 1).min(3));
        tokio::time::sleep(wait.mul_f64(0.5 + fastrand::f64() / 2.0)).await;
        Ok(())
    }

    /// The result of `call()`, attempted again as [`Self::again`] says.
    async fn retried<T, F, Fut>(&self, key: &str, mut call: F) -> Result<T>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = std::result::Result<T, Status>>,
    {
        let mut failures = 0;
        loop {
            match call().await {
                Ok(v) => return Ok(v),
                Err(status) => self.again(key, status, &mut failures).await?,
            }
        }
    }

    /// The server's generation of `key`, empty if it names none, or `None` if the key is not
    /// there; read as the empty byte range at the start, which moves no value.
    async fn generation_of(&self, key: &str, wire: &Bytes) -> Result<Option<Bytes>> {
        self.retried(key, || async {
            let request = ReadRequest {
                key: wire.clone(),
                byte_range: Some(ByteRange {
                    inclusive_min: 0,
                    exclusive_max: 0,
                }),
                ..Default::default()
            };
            let mut body = self.client().read(request).await?.into_inner();
            let opening = body.message().await?;
            let first = opening.ok_or_else(|| Status::internal("a read answered no message"))?;
            check_status(&first.status)?;
            match State::try_from(first.state) {
                Ok(State::Value) => Ok(Some(
                    (first.generation_and_timestamp)
                        .map(|g| g.generation)
                        .unwrap_or_default(),
                )),
                Ok(State::Missing) => Ok(None),
                _ => Err(Status::internal(
                    "a read of no condition was left unspecified",
                )),
            }
        })
        .await
    }

    /// The keys of `[min, max)` on the server (`max` empty: to the last), as the server names
    /// them, with their sizes.
    async fn list_range(&self, what: &str, min: Bytes, max: Bytes) -> Result<Vec<(Bytes, i64)>> {
        self.retried(what, || async {
            let request = ListRequest {
                range: Some(KeyRange {
                    inclusive_min: min.clone(),
                    exclusive_max: max.clone(),
                }),
                ..Default::default()
            };
            let mut body = self.client().list(request).await?.into_inner();
            let mut entries = Vec::new();
            while let Some(m) = body.message().await? {
                check_status(&m.status)?;
                entries.extend(m.entry.into_iter().map(|e| (e.key, e.size)));
            }
            Ok(entries)
        })
        .await
    }

    /// The size of the key `wire`, or `None` if it is not there.
    async fn size_of(&self, key: &str, wire: &Bytes) -> Result<Option<u64>> {
        // The key followed by a NUL byte is the first key after it.
        let mut after = wire.to_vec();
        after.push(0);
        let listed = self.list_range(key, wire.clone(), after.into()).await?;
        match listed.as_slice() {
            [] => Ok(None),
            [(k, n)] if k == wire && *n >= 0 => Ok(Some(*n as u64)),
            _ => {
                let msg = format!("the listing of exactly {key} gave {listed:?}");
                Err(self.error(key, &Status::internal(msg)))
            }
        }
    }

    /// The object's size and generation, or `None` if it does not exist. The generation is
    /// read before the size, so that a key replaced between the two is read at a generation
    /// that no longer holds, which fails each read of it.
    pub(crate) async fn head(&self, key: &str) -> Result<Option<ObjectInfo>> {
        let wire = self.wire(key);
        let Some(generation) = self.generation_of(key, &wire).await? else {
            return Ok(None);
        };
        Ok(self.size_of(key, &wire).await?.map(|bytes| ObjectInfo {
            bytes,
            crc32c: None,
            generation: hex(&generation),
        }))
    }

    /// The object's bytes, with its size and generation, or `None` if it does not exist.
    pub(crate) async fn get_with_info(&self, key: &str) -> Result<Option<(Bytes, ObjectInfo)>> {
        let mut read = Read::new(self.clone(), key, Bytes::new(), 0, None);
        match read.open().await {
            Err(ObjectError::Store(object_store::Error::NotFound { .. })) => return Ok(None),
            opened => opened?,
        }
        let mut parts = Vec::new();
        while let Some(part) = read.part().await? {
            parts.push(part);
        }
        let bytes = parts.iter().map(Bytes::len).sum::<usize>();
        let mut value = BytesMut::with_capacity(bytes);
        parts.iter().for_each(|p| value.extend_from_slice(p));
        let info = ObjectInfo {
            bytes: bytes as u64,
            crc32c: None,
            generation: hex(&read.generation),
        };
        Ok(Some((value.freeze(), info)))
    }

    /// Bytes `range` of the object as a stream of its parts, in order, as they arrive, at the
    /// generation `generation` ([`Self::head`]'s) if given. A key that is not there, or whose
    /// generation is another, is `NotFound`.
    pub(crate) async fn get_generation_range(
        &self,
        key: &str,
        generation: Option<String>,
        range: Range<u64>,
    ) -> Result<Body> {
        let generation = generation
            .map(|g| unhex(&g))
            .transpose()?
            .unwrap_or_default();
        let mut read = Read::new(self.clone(), key, generation, range.start, Some(range.end));
        read.open().await?;
        let parts = stream::try_unfold(read, |mut read| async move {
            Ok::<_, ObjectError>(read.part().await?.map(|part| (part, read)))
        });
        Ok(parts.boxed())
    }

    /// Writes `data`, its parts in order, as the key's value, replacing any value there.
    pub(crate) async fn put(&self, key: &str, data: &[Bytes]) -> Result<()> {
        let mut parts = Vec::new();
        for d in data {
            for at in (0..d.len()).step_by(WIRE_PART_BYTES) {
                let end = (at + WIRE_PART_BYTES).min(d.len());
                parts.push(WriteRequest {
                    value_part: d.slice(at..end),
                    ..Default::default()
                });
            }
        }
        if parts.is_empty() {
            parts.push(WriteRequest::default());
        }
        parts[0].key = self.wire(key);
        self.retried(key, || async {
            let sent = self.client().write(stream::iter(parts.clone())).await?;
            check_status(&sent.into_inner().status)
        })
        .await
    }

    /// [`Self::put`], unless `stopped()` says to stop first: whether it wrote the key.
    pub(crate) async fn put_unless(
        &self,
        key: &str,
        data: &[Bytes],
        stopped: &(dyn Fn() -> bool + Sync),
    ) -> Result<bool> {
        if stopped() {
            return Ok(false);
        }
        self.put(key, data).await.map(|()| true)
    }

    /// The keys under `prefix`, a key's leading `/`-separated segments, and their sizes.
    pub(crate) async fn list(&self, prefix: &str) -> Result<Vec<(String, u64)>> {
        let dir = match prefix.trim_end_matches('/') {
            "" => self.0.prefix.clone(),
            p => format!("{}/{p}", self.0.prefix),
        };
        // `/` and `0`, the byte after it, bound the keys that the directory holds.
        let (min, max) = (format!("{dir}/"), format!("{dir}0"));
        let listed = self.list_range(prefix, min.into(), max.into()).await?;
        let root = format!("{}/", self.0.prefix);
        let relative = |(key, size): (Bytes, i64)| {
            let named = (std::str::from_utf8(&key).ok())
                .and_then(|k| k.strip_prefix(root.as_str()))
                .zip(u64::try_from(size).ok());
            named.map(|(k, n)| (k.to_string(), n)).ok_or_else(|| {
                let msg = format!("the listing of {prefix} gave the key {key:?} of size {size}");
                self.error(prefix, &Status::internal(msg))
            })
        };
        listed.into_iter().map(relative).collect()
    }

    /// Deletes the key; whether it was there when this looked, which the protocol's response
    /// does not say.
    pub(crate) async fn delete(&self, key: &str) -> Result<bool> {
        let wire = self.wire(key);
        let there = self.size_of(key, &wire).await?.is_some();
        self.retried(key, || async {
            let request = DeleteRequest {
                key: wire.clone(),
                ..Default::default()
            };
            check_status(&self.client().delete(request).await?.into_inner().status)
        })
        .await?;
        Ok(there)
    }
}

/// A read of one key's bytes from `next` to `end` (the value's end if `None`): the streamed
/// response of a `Read` request, which is requested again from the next byte, at the generation
/// the first response named, if it fails part way.
struct Read {
    store: GrpcStore,
    key: String,
    wire: Bytes,
    /// The generation each request asks for: the one given, else the first response's.
    generation: Bytes,
    /// The first byte not yielded yet.
    next: u64,
    end: Option<u64>,
    body: Option<Streaming<ReadResponse>>,
    /// The first part of a response just opened, not yielded yet.
    pending: Option<Bytes>,
    failures: u32,
}

impl Read {
    fn new(store: GrpcStore, key: &str, generation: Bytes, start: u64, end: Option<u64>) -> Self {
        Self {
            wire: store.wire(key),
            store,
            key: key.to_string(),
            generation,
            next: start,
            end,
            body: None,
            pending: None,
            failures: 0,
        }
    }

    fn request(&self) -> ReadRequest {
        let whole = self.next == 0 && self.end.is_none();
        ReadRequest {
            key: self.wire.clone(),
            generation_if_equal: self.generation.clone(),
            byte_range: (!whole).then(|| ByteRange {
                inclusive_min: self.next as i64,
                exclusive_max: self.end.map_or(-1, |e| e as i64),
            }),
            ..Default::default()
        }
    }

    /// Sends the request and takes the response's opening message, which says whether the key
    /// holds a value of the generation asked for.
    async fn request_once(&mut self) -> std::result::Result<(), Status> {
        let mut body = self.store.client().read(self.request()).await?.into_inner();
        let opening = body.message().await?;
        let first = opening.ok_or_else(|| Status::internal("a read answered no message"))?;
        check_status(&first.status)?;
        match State::try_from(first.state) {
            Ok(State::Value) => {}
            Ok(State::Missing) => return Err(Status::not_found("the key is not there")),
            _ => {
                return Err(Status::not_found(
                    "the key's generation is not the one asked for",
                ))
            }
        }
        let got = (first.generation_and_timestamp)
            .map(|g| g.generation)
            .unwrap_or_default();
        if self.generation.is_empty() {
            self.generation = got;
        } else if got != self.generation {
            return Err(Status::not_found(
                "the key's generation is not the one asked for",
            ));
        }
        self.pending = Some(first.value_part);
        self.body = Some(body);
        Ok(())
    }

    /// Makes a response open, attempting the request again as it fails.
    async fn open(&mut self) -> Result<()> {
        while self.body.is_none() {
            if let Err(status) = self.request_once().await {
                let again = self.store.again(&self.key, status, &mut self.failures);
                again.await?;
            }
        }
        Ok(())
    }

    /// The next part of the value, or `None` at its end.
    async fn part(&mut self) -> Result<Option<Bytes>> {
        loop {
            self.open().await?;
            let part = match self.pending.take() {
                Some(part) => Ok(Some(part)),
                None => {
                    let body = self.body.as_mut().expect("a read that is open has a body");
                    body.message().await.and_then(|m| match m {
                        Some(m) => check_status(&m.status).map(|()| Some(m.value_part)),
                        None => Ok(None),
                    })
                }
            };
            match part {
                Ok(Some(part)) if part.is_empty() => {}
                Ok(Some(part)) => {
                    self.next += part.len() as u64;
                    return Ok(Some(part));
                }
                Ok(None) => return Ok(None),
                Err(status) => {
                    self.body = None;
                    let again = self.store.again(&self.key, status, &mut self.failures);
                    again.await?;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_root_names_its_server_its_prefix_and_its_options() {
        let (addr, prefix, opts) = parse("grpc://10.0.0.1:9833").unwrap();
        assert_eq!((addr.as_str(), prefix.as_str()), ("10.0.0.1:9833", ""));
        assert_eq!(opts, Options::default());
        let root = "grpc://h:1/a/b/?channels=8&attempts=2&backoff_ms=0&timeout_ms=500";
        let (_, prefix, opts) = parse(root).unwrap();
        assert_eq!(prefix, "/a/b");
        let want = Options {
            channels: 8,
            attempts: 2,
            backoff: Duration::ZERO,
            timeout: Duration::from_millis(500),
        };
        assert_eq!(opts, want);
        for bad in [
            "gs://b/x",
            "grpc://h/x",
            "grpc://:1/x",
            "grpc://h:99999",
            "grpc://h:1?channels=0",
            "grpc://h:1?attempts=0",
            "grpc://h:1?timeout_ms=0",
            "grpc://h:1?unknown=1",
            "grpc://h:1?channels",
            "grpc://h:1?channels=many",
        ] {
            assert!(matches!(parse(bad), Err(ObjectError::Invalid(_))), "{bad}");
        }
    }

    #[test]
    fn a_generation_is_hex_and_one_that_is_not_is_refused() {
        assert_eq!(hex(&[0, 1, 0xab, 0xff]), Some("0001abff".to_string()));
        assert_eq!(hex(&[]), None);
        assert_eq!(unhex("0001abff").unwrap().to_vec(), [0, 1, 0xab, 0xff]);
        for bad in ["0", "zz", "0x", "é0"] {
            assert!(matches!(unhex(bad), Err(ObjectError::Invalid(_))), "{bad}");
        }
    }
}
