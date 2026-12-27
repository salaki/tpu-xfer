//! Objects under a root, GCS's (`gs://bucket/prefix`) or a local directory's, keyed by their
//! paths under it. GCS is reached through object_store's client over HTTP clients of this
//! module's, which count its requests and hand its throttled responses up to be retried
//! (`throttle`).

use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::stream::StreamExt;
use object_store::client::{
    HttpClient, HttpConnector, HttpError, HttpErrorKind, HttpRequest, HttpResponse, HttpService,
    ReqwestConnector,
};
use object_store::gcp::GoogleCloudStorageBuilder;
use object_store::path::Path;
use object_store::{
    ClientOptions, GetOptions, ObjectStore, ObjectStoreExt, PutMode, PutPayload, WriteMultipart,
};

use super::throttle::{self, Body, ThrottledResponse};
use super::{ObjectError, Result};

/// Objects larger than this are uploaded as multipart uploads of parts this size.
pub const PART_BYTES: usize = 64 << 20;
/// Parts of one object uploaded at once.
const PART_CONCURRENCY: usize = 8;

/// The host every GCS object request goes to.
const GCS_HOST: &str = "storage.googleapis.com";

/// How GCS is reached.
#[derive(Debug, Clone, Default)]
pub struct HttpOptions {
    /// HTTP/2 where the server offers it, over this many clients of one connection each, with
    /// requests spread over them in turn; `None`: HTTP/1.1 on one client, which opens a connection
    /// per request in flight. Must be positive.
    pub http2_connections: Option<usize>,
}

/// Requests sent to the GCS host and their outcomes, counted per attempt: a request that
/// `object_store` retries counts once for each time it is sent.
#[derive(Debug, Default)]
pub struct HttpCounts {
    pub requests: AtomicU64,
    /// Responses by status: 2xx, 429, 5xx and any other.
    pub ok: AtomicU64,
    pub throttled: AtomicU64,
    pub server_errors: AtomicU64,
    pub other_status: AtomicU64,
    /// Requests that got no response (connect, timeout, interrupted body headers and the like).
    pub transport_errors: AtomicU64,
    /// Responses by the HTTP version they came back in.
    pub http1: AtomicU64,
    pub http2: AtomicU64,
}

impl HttpCounts {
    fn record(&self, result: &std::result::Result<HttpResponse, HttpError>) {
        let add = |c: &AtomicU64| c.fetch_add(1, Ordering::Relaxed);
        add(&self.requests);
        let r = match result {
            Ok(r) => r,
            Err(_) => {
                add(&self.transport_errors);
                return;
            }
        };
        let status = r.status().as_u16();
        add(match status {
            200..=299 => &self.ok,
            429 => &self.throttled,
            500..=599 => &self.server_errors,
            _ => &self.other_status,
        });
        if r.version() == http::Version::HTTP_2 {
            add(&self.http2);
        } else {
            add(&self.http1);
        }
    }
}

/// Makes `clients` clients of `connector` and spreads requests over them in turn, counting those
/// to the GCS host and handing up its throttled responses as errors (see [`CountedService`]).
#[derive(Debug)]
pub(crate) struct Counted<C> {
    pub(crate) connector: C,
    pub(crate) clients: usize,
    pub(crate) counts: Arc<HttpCounts>,
}

impl<C: HttpConnector> HttpConnector for Counted<C> {
    fn connect(&self, options: &ClientOptions) -> object_store::Result<HttpClient> {
        let clients = (0..self.clients)
            .map(|_| self.connector.connect(options))
            .collect::<object_store::Result<Vec<_>>>()?;
        Ok(HttpClient::new(CountedService::new(
            clients,
            self.counts.clone(),
        )))
    }
}

#[derive(Debug)]
struct CountedService {
    clients: Vec<HttpClient>,
    next: AtomicUsize,
    counts: Arc<HttpCounts>,
}

impl CountedService {
    fn new(clients: Vec<HttpClient>, counts: Arc<HttpCounts>) -> Self {
        assert!(!clients.is_empty(), "a service needs a client");
        Self {
            clients,
            next: AtomicUsize::new(0),
            counts,
        }
    }
}

#[async_trait::async_trait]
impl HttpService for CountedService {
    /// A throttled response of the GCS host (`throttle::throttles`) comes back as an
    /// `HttpErrorKind::Unknown` error carrying it, a kind object_store does not retry: the store
    /// retries it as `throttle` says. Any other response of the GCS host carries the
    /// object's CRC-32C that its `x-goog-hash` header gives, if any, as a [`GcsCrc32c`] extension.
    async fn call(&self, req: HttpRequest) -> std::result::Result<HttpResponse, HttpError> {
        let gcs = req.uri().host() == Some(GCS_HOST);
        let i = self.next.fetch_add(1, Ordering::Relaxed) % self.clients.len();
        let result = self.clients[i].execute(req).await;
        if !gcs {
            return result;
        }
        self.counts.record(&result);
        let mut r = result?;
        let status = r.status().as_u16();
        if !throttle::throttles(status) {
            if let Some(crc) = gcs_crc32c(r.headers()) {
                r.extensions_mut().insert(GcsCrc32c(crc));
            }
            return Ok(r);
        }
        let body = r.into_body().bytes().await.unwrap_or_default();
        Err(HttpError::new(
            HttpErrorKind::Unknown,
            ThrottledResponse::new(status, &body),
        ))
    }
}

/// The CRC-32C of an object that a GCS response's `x-goog-hash` header gives: object_store reads
/// no such header, so the GCS client's service hands it up as the response's extension, which
/// object_store passes on with a get's result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GcsCrc32c(pub(crate) u32);

/// The CRC-32C among `headers`' `x-goog-hash` values (`crc32c=<base64 of its big-endian bytes>`).
fn gcs_crc32c(headers: &http::HeaderMap) -> Option<u32> {
    let b64 = (headers.get_all("x-goog-hash").iter())
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .find_map(|h| h.trim().strip_prefix("crc32c="))?;
    let bytes = base64::engine::general_purpose::STANDARD.decode(b64).ok()?;
    Some(u32::from_be_bytes(bytes.try_into().ok()?))
}

/// A client of GCS bucket `bucket` (credentials from the environment, as `object_store` resolves
/// them), reaching it as `http` says through `connector`.
pub(crate) fn gcs_client(
    bucket: &str,
    http: &HttpOptions,
    connector: impl HttpConnector,
) -> GoogleCloudStorageBuilder {
    // A chunk GET moves up to ~72 MB while sharing bandwidth with other reads, so
    // the whole-request timeout is 60 s; a 25 s read timeout catches a stalled connection sooner.
    // object_store retries timeouts, so a stalled GET is retried rather than failing the read. The
    // retry window must exceed the request timeout to allow several attempts, and stays under
    // object_store's 4 min minimum token TTL because retries reuse the first attempt's bearer
    // token. Throttled responses are retried above object_store (`throttle`).
    let mut client = ClientOptions::new()
        .with_timeout(Duration::from_secs(60))
        .with_read_timeout(Duration::from_secs(25));
    if http.http2_connections.is_some() {
        client = client.with_allow_http2();
    }
    GoogleCloudStorageBuilder::from_env()
        .with_bucket_name(bucket)
        .with_client_options(client)
        .with_http_connector(connector)
        .with_retry(object_store::RetryConfig {
            max_retries: 10,
            retry_timeout: Duration::from_secs(210),
            ..Default::default()
        })
}

/// Objects under one root of an object store, GCS's or a local directory's, keyed by their paths
/// under it. Every request is attempted again while GCS throttles it (`throttle`), each attempt a
/// new object_store request.
pub(crate) struct StoreObjects {
    pub(crate) store: Arc<dyn ObjectStore>,
    pub(crate) prefix: String,
}

/// An object's size, and its CRC-32C and generation where its store reports them (GCS does).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectInfo {
    pub bytes: u64,
    pub crc32c: Option<u32>,
    pub generation: Option<String>,
}

/// Objects under one root, keyed by their paths under it: of GCS or a local directory (an object
/// store, whose requests GCS throttles are attempted again as `throttle` says), or of a server
/// of TensorStore's gRPC key-value protocol (feature `grpc`).
pub struct Objects(Source);

enum Source {
    Store(StoreObjects),
    #[cfg(feature = "grpc")]
    Grpc(super::grpc::GrpcStore),
}

impl From<StoreObjects> for Objects {
    fn from(store: StoreObjects) -> Self {
        Self(Source::Store(store))
    }
}

/// Runs `$call` on the store of `$objects`, named `$store` in it, whichever source it is.
macro_rules! dispatch {
    ($objects:expr, $store:ident => $call:expr) => {
        match &$objects.0 {
            Source::Store($store) => $call,
            #[cfg(feature = "grpc")]
            Source::Grpc($store) => $call,
        }
    };
}

impl Objects {
    /// The objects under `root`: `gs://bucket/prefix` reads GCS (credentials from the
    /// environment, as `object_store` resolves them), reached as `http` says and its requests
    /// counted in `counts`; `grpc://host:port[/prefix][?query]` reads a gRPC key-value server
    /// (see `grpc`); anything else is a local directory.
    pub fn open(root: &str, http: &HttpOptions, counts: Arc<HttpCounts>) -> Result<Self> {
        if root.starts_with("grpc://") {
            #[cfg(feature = "grpc")]
            return Ok(Self(Source::Grpc(super::grpc::GrpcStore::open(root)?)));
            #[cfg(not(feature = "grpc"))]
            return Err(ObjectError::Invalid(format!(
                "{root}: this build has no grpc feature"
            )));
        }
        Ok(StoreObjects::open(root, http, counts)?.into())
    }

    /// Whether the objects are a gRPC server's.
    pub(crate) fn is_grpc(&self) -> bool {
        match &self.0 {
            Source::Store(_) => false,
            #[cfg(feature = "grpc")]
            Source::Grpc(_) => true,
        }
    }

    /// The object's bytes, or `None` if it does not exist.
    pub async fn get(&self, key: &str) -> Result<Option<Bytes>> {
        Ok(self.get_with_info(key).await?.map(|(bytes, _)| bytes))
    }

    /// The object's bytes, with its size and the CRC-32C and generation its store reports for
    /// it, or `None` if it does not exist.
    pub async fn get_with_info(&self, key: &str) -> Result<Option<(Bytes, ObjectInfo)>> {
        dispatch!(self, s => s.get_with_info(key).await)
    }

    /// The object's size, CRC-32C and generation, or `None` if it does not exist.
    pub async fn head(&self, key: &str) -> Result<Option<ObjectInfo>> {
        dispatch!(self, s => s.head(key).await)
    }

    /// Bytes `range` of the object as a stream of pieces, in order, as they arrive. A missing
    /// object is an error. A range past the object's end is an error or yields fewer bytes than
    /// requested, depending on the store; callers check the byte count.
    pub async fn get_range(&self, key: &str, range: Range<u64>) -> Result<Body> {
        self.get_generation_range(key, None, range).await
    }

    /// [`Self::get_range`] of the object's generation `generation`, as [`Self::head`] gives it,
    /// if given: every request of the read asks for that generation, a resumed one too, so that
    /// its bytes are all that generation's. Once the object is replaced, a read of a replaced
    /// generation that its store no longer keeps fails as `object_store::Error::NotFound`.
    pub async fn get_generation_range(
        &self,
        key: &str,
        generation: Option<String>,
        range: Range<u64>,
    ) -> Result<Body> {
        dispatch!(self, s => s.get_generation_range(key, generation, range).await)
    }

    /// Writes `data`, its parts in order, as the object, replacing any object there. The object
    /// becomes visible only once it is complete.
    pub async fn put(&self, key: &str, data: &[Bytes]) -> Result<()> {
        self.put_unless(key, data, &|| false).await.map(|_| ())
    }

    /// Writes `data`, its parts in order, as the object unless an object is there already (GCS:
    /// the request's `x-goog-if-generation-match: 0`); whether it wrote it. The write is one
    /// request however large the object, since GCS takes no precondition on the parts of a
    /// multipart upload. A gRPC server's objects take no such write: it is refused.
    pub async fn put_new(&self, key: &str, data: &[Bytes]) -> Result<bool> {
        match &self.0 {
            Source::Store(s) => s.put_new(key, data).await,
            #[cfg(feature = "grpc")]
            Source::Grpc(_) => Err(ObjectError::Invalid(
                "a gRPC key-value store takes no create-only write".into(),
            )),
        }
    }

    /// The keys of the objects under `prefix`, a key's leading `/`-separated segments, and their
    /// sizes, in no set order.
    pub async fn list(&self, prefix: &str) -> Result<Vec<(String, u64)>> {
        dispatch!(self, s => s.list(prefix).await)
    }

    /// Deletes the object; whether it was there. A gRPC server does not say, so its answer is
    /// whether the key was listed just before.
    pub async fn delete(&self, key: &str) -> Result<bool> {
        dispatch!(self, s => s.delete(key).await)
    }

    /// [`Self::put`], unless `stopped()` says to stop: then the write starts no further part,
    /// and ends, the object unwritten, once its started parts have. Whether it wrote the object.
    pub(crate) async fn put_unless(
        &self,
        key: &str,
        data: &[Bytes],
        stopped: &(dyn Fn() -> bool + Sync),
    ) -> Result<bool> {
        dispatch!(self, s => s.put_unless(key, data, stopped).await)
    }
}

impl StoreObjects {
    /// The objects under `root`: `gs://bucket/prefix` reads GCS (credentials from the
    /// environment, as `object_store` resolves them), reached as `http` says and its requests
    /// counted in `counts`; anything else is a local directory.
    pub fn open(root: &str, http: &HttpOptions, counts: Arc<HttpCounts>) -> Result<Self> {
        if http.http2_connections == Some(0) {
            return Err(ObjectError::Invalid(
                "http2_connections must be positive".into(),
            ));
        }
        let (store, prefix): (Arc<dyn ObjectStore>, String) =
            if let Some(rest) = root.strip_prefix("gs://") {
                let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
                let connector = Counted {
                    connector: ReqwestConnector::default(),
                    clients: http.http2_connections.unwrap_or(1),
                    counts,
                };
                let gcs = gcs_client(bucket, http, connector).build()?;
                (Arc::new(gcs), prefix.trim_end_matches('/').to_string())
            } else {
                let local = object_store::local::LocalFileSystem::new_with_prefix(root)?;
                (Arc::new(local), String::new())
            };
        Ok(Self { store, prefix })
    }

    fn path(&self, key: &str) -> Result<Path> {
        let full = if self.prefix.is_empty() {
            key.to_string()
        } else {
            format!("{}/{key}", self.prefix)
        };
        Path::parse(&full).map_err(|e| ObjectError::Invalid(e.to_string()))
    }

    /// The object's bytes, with its size and the CRC-32C and generation its store reports for
    /// it, or `None` if it does not exist.
    pub async fn get_with_info(&self, key: &str) -> Result<Option<(Bytes, ObjectInfo)>> {
        let path = self.path(key)?;
        let (store, path) = (&self.store, &path);
        throttle::patiently(path.as_ref(), || async move {
            match store.get(path).await {
                Ok(r) => {
                    let info = ObjectInfo {
                        bytes: r.meta.size,
                        crc32c: r.extensions.get::<GcsCrc32c>().map(|c| c.0),
                        generation: r.meta.version.clone(),
                    };
                    Ok(Some((r.bytes().await?, info)))
                }
                Err(object_store::Error::NotFound { .. }) => Ok(None),
                Err(e) => Err(e.into()),
            }
        })
        .await
    }

    /// The object's size, CRC-32C and generation, or `None` if it does not exist.
    pub async fn head(&self, key: &str) -> Result<Option<ObjectInfo>> {
        let path = self.path(key)?;
        let (store, path) = (&self.store, &path);
        throttle::patiently(path.as_ref(), || async move {
            match store
                .get_opts(path, GetOptions::new().with_head(true))
                .await
            {
                Ok(r) => Ok(Some(ObjectInfo {
                    bytes: r.meta.size,
                    crc32c: r.extensions.get::<GcsCrc32c>().map(|c| c.0),
                    generation: r.meta.version,
                })),
                Err(object_store::Error::NotFound { .. }) => Ok(None),
                Err(e) => Err(e.into()),
            }
        })
        .await
    }

    /// [`Objects::get_generation_range`] of this store: a read of a generation that GCS no longer
    /// keeps fails as `object_store::Error::NotFound`.
    pub async fn get_generation_range(
        &self,
        key: &str,
        generation: Option<String>,
        range: Range<u64>,
    ) -> Result<Body> {
        let path = self.path(key)?;
        let key = path.to_string();
        let store = self.store.clone();
        let open = move |range: Range<u64>| -> BoxFuture<'static, Result<Body>> {
            let (store, path, generation) = (store.clone(), path.clone(), generation.clone());
            Box::pin(async move {
                let opts = (GetOptions::default().with_range(Some(range))).with_version(generation);
                let body = store.get_opts(&path, opts).await?.into_stream();
                Ok(body.map(|r| r.map_err(ObjectError::from)).boxed())
            })
        };
        throttle::resuming(key, range, open).await
    }

    /// Writes `data`, its parts in order, as the object unless an object is there already (GCS:
    /// the request's `x-goog-if-generation-match: 0`); whether it wrote it. The write is one
    /// request however large the object, since GCS takes no precondition on the parts of a
    /// multipart upload.
    pub async fn put_new(&self, key: &str, data: &[Bytes]) -> Result<bool> {
        let path = self.path(key)?;
        let (store, path) = (&self.store, &path);
        throttle::patiently(path.as_ref(), || async move {
            let payload = data.iter().cloned().collect::<PutPayload>();
            match store.put_opts(path, payload, PutMode::Create.into()).await {
                Ok(_) => Ok(true),
                Err(object_store::Error::AlreadyExists { .. }) => Ok(false),
                Err(e) => Err(e.into()),
            }
        })
        .await
    }

    /// The keys of the objects under `prefix`, a key's leading `/`-separated segments, and their
    /// sizes, in no set order.
    pub async fn list(&self, prefix: &str) -> Result<Vec<(String, u64)>> {
        let path = self.path(prefix)?;
        let (store, path) = (&self.store, &path);
        let root = (!self.prefix.is_empty()).then(|| format!("{}/", self.prefix));
        let listed = throttle::patiently(path.as_ref(), || async move {
            let metas = store.list(Some(path)).collect::<Vec<_>>().await;
            metas
                .into_iter()
                .collect::<object_store::Result<Vec<_>>>()
                .map_err(ObjectError::from)
        })
        .await?;
        let keyed = listed.into_iter().map(|m| {
            let full = m.location.to_string();
            let key = match &root {
                Some(root) => full
                    .strip_prefix(root)
                    .expect("a listed object is under the root"),
                None => &full,
            };
            (key.to_string(), m.size)
        });
        Ok(keyed.collect())
    }

    /// Deletes the object; whether it was there.
    pub async fn delete(&self, key: &str) -> Result<bool> {
        let path = self.path(key)?;
        let (store, path) = (&self.store, &path);
        throttle::patiently(path.as_ref(), || async move {
            match store.delete(path).await {
                Ok(()) => Ok(true),
                Err(object_store::Error::NotFound { .. }) => Ok(false),
                Err(e) => Err(e.into()),
            }
        })
        .await
    }

    /// [`Objects::put_unless`] of this store: a write of several parts starts no further part once
    /// `stopped()` says to stop.
    pub(crate) async fn put_unless(
        &self,
        key: &str,
        data: &[Bytes],
        stopped: &(dyn Fn() -> bool + Sync),
    ) -> Result<bool> {
        let path = self.path(key)?;
        let (store, path) = (&self.store, &path);
        let len: usize = data.iter().map(Bytes::len).sum();
        throttle::patiently(path.as_ref(), || async move {
            if stopped() {
                return Ok(false);
            }
            if len <= PART_BYTES {
                store
                    .put(path, data.iter().cloned().collect::<PutPayload>())
                    .await?;
                return Ok(true);
            }
            let upload = store.put_multipart(path).await?;
            let mut w = WriteMultipart::new_with_chunk_size(upload, PART_BYTES);
            for d in data {
                for part in d.chunks(PART_BYTES) {
                    w.wait_for_capacity(PART_CONCURRENCY).await?;
                    if stopped() {
                        w.wait_for_capacity(0).await?;
                        w.abort().await?;
                        return Ok(false);
                    }
                    w.put(d.slice_ref(part));
                }
            }
            w.finish().await?;
            Ok(true)
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use object_store::client::{HttpErrorKind, HttpRequestBody, HttpResponseBody};

    use super::super::fake::{self, assert_throttle_waits, FakeGcs};
    use super::*;

    /// Answers every request with `status` in `version`, or with a transport error for status 0,
    /// and counts the requests it gets.
    #[derive(Debug)]
    struct Fake {
        status: u16,
        version: http::Version,
        calls: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl HttpService for Fake {
        async fn call(&self, _req: HttpRequest) -> std::result::Result<HttpResponse, HttpError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.status == 0 {
                return Err(HttpError::new(HttpErrorKind::Timeout, std::fmt::Error));
            }
            let mut r = HttpResponse::new(HttpResponseBody::from(Bytes::new()));
            *r.status_mut() = http::StatusCode::from_u16(self.status).unwrap();
            *r.version_mut() = self.version;
            Ok(r)
        }
    }

    fn get(host: &str) -> HttpRequest {
        http::Request::builder()
            .uri(format!("https://{host}/storage/v1/b/x/o/y"))
            .body(HttpRequestBody::empty())
            .unwrap()
    }

    #[tokio::test]
    async fn requests_to_gcs_are_counted_by_outcome_and_spread_over_the_clients() {
        let calls: Vec<Arc<AtomicUsize>> = (0..4).map(|_| Arc::default()).collect();
        let clients = [
            (200, http::Version::HTTP_2),
            (429, http::Version::HTTP_11),
            (503, http::Version::HTTP_11),
            (0, http::Version::HTTP_11),
        ]
        .into_iter()
        .zip(&calls)
        .map(|((status, version), calls)| {
            HttpClient::new(Fake {
                status,
                version,
                calls: calls.clone(),
            })
        })
        .collect();
        let counts = Arc::new(HttpCounts::default());
        let service = CountedService::new(clients, counts.clone());
        for _ in 0..2 {
            for _ in 0..4 {
                let _ = service.call(get(GCS_HOST)).await;
            }
        }
        // Not GCS: sent, not counted.
        let _ = service.call(get("oauth2.googleapis.com")).await;
        let sent: Vec<usize> = calls.iter().map(|c| c.load(Ordering::SeqCst)).collect();
        assert_eq!(sent, [3, 2, 2, 2]);
        let n = |c: &AtomicU64| c.load(Ordering::SeqCst);
        let got = [
            n(&counts.requests),
            n(&counts.ok),
            n(&counts.throttled),
            n(&counts.server_errors),
            n(&counts.other_status),
            n(&counts.transport_errors),
            n(&counts.http1),
            n(&counts.http2),
        ];
        assert_eq!(got, [8, 2, 2, 2, 0, 2, 4, 2]);
    }

    #[test]
    fn http2_over_no_connections_is_refused() {
        let http = HttpOptions {
            http2_connections: Some(0),
        };
        let got = Objects::open("gs://b/p", &http, Arc::default());
        assert!(matches!(got, Err(ObjectError::Invalid(_))));
    }

    async fn collect(s: Body) -> Vec<u8> {
        let pieces: Vec<Bytes> = s.map(|r| r.unwrap()).collect().await;
        pieces.concat()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn local_directory_puts_sizes_and_reads_ranges() {
        let dir = tempfile::tempdir().unwrap();
        let store = Objects::open(
            dir.path().to_str().unwrap(),
            &HttpOptions::default(),
            Arc::default(),
        )
        .unwrap();
        // Larger than one part, so the write is a multipart upload; the small one is written in two
        // parts.
        let big: Vec<u8> = (0..PART_BYTES + 5).map(|i| (i % 251) as u8).collect();
        store
            .put("shard1/a/b", &[Bytes::from(big.clone())])
            .await
            .unwrap();
        store
            .put(
                "small",
                &[Bytes::from_static(b"0123"), Bytes::from_static(b"456789")],
            )
            .await
            .unwrap();
        assert_eq!(
            store.head("shard1/a/b").await.unwrap().map(|o| o.bytes),
            Some(big.len() as u64)
        );
        assert_eq!(store.head("nope").await.unwrap(), None);
        let s = store.get_range("small", 3..7).await.unwrap();
        assert_eq!(collect(s).await, b"3456");
        let n = big.len() as u64;
        let s = store.get_range("shard1/a/b", n - 9..n).await.unwrap();
        assert_eq!(collect(s).await, &big[big.len() - 9..]);
        assert!(store.get_range("nope", 0..1).await.is_err());
    }

    #[tokio::test]
    async fn throttled_gcs_responses_come_back_as_errors_object_store_does_not_retry() {
        let calls: Arc<AtomicUsize> = Arc::default();
        let service = |status| {
            let fake = Fake {
                status,
                version: http::Version::HTTP_11,
                calls: calls.clone(),
            };
            CountedService::new(vec![HttpClient::new(fake)], Arc::default())
        };
        for status in [429, 503] {
            let err = service(status).call(get(GCS_HOST)).await.unwrap_err();
            assert_eq!(err.kind(), HttpErrorKind::Unknown);
            let source = std::error::Error::source(&err).unwrap();
            let throttled = source.downcast_ref::<ThrottledResponse>().unwrap();
            assert_eq!(throttled.status, status);
        }
        let ok = service(500).call(get(GCS_HOST)).await.unwrap();
        assert_eq!(ok.status(), 500);
        // Only the GCS host's: a token endpoint's are object_store's to retry.
        let token = service(429)
            .call(get("oauth2.googleapis.com"))
            .await
            .unwrap();
        assert_eq!(token.status(), 429);
    }

    #[tokio::test(start_paused = true)]
    async fn gcs_reads_throttled_for_a_while_complete_each_attempt_a_new_request() {
        let data = Bytes::from((0..1000).map(|i| (i % 251) as u8).collect::<Vec<_>>());
        let objects = HashMap::from([("p/a".to_string(), data.clone())]);
        // Three of every four requests throttled: 429, 503, 429, then one answered.
        let fault = |_: &str, n: usize, _: Duration| [Some(429), Some(503), Some(429), None][n % 4];
        let fake = FakeGcs::new(objects, fault);
        let store = fake::objects(&fake, "p", 0);

        let got = store.get("a").await.unwrap().unwrap();
        assert_eq!(got, data);
        let info = store.head("a").await.unwrap().unwrap();
        assert_eq!(info.bytes, 1000);
        assert_eq!(info.crc32c, Some(crc32c::crc32c(&data)));
        let range = store.get_range("a", 100..900).await.unwrap();
        let pieces: Vec<Bytes> = range.map(|r| r.unwrap()).collect().await;
        assert_eq!(pieces.concat(), data[100..900]);

        let sent = fake.sent();
        let statuses: Vec<u16> = sent.iter().map(|s| s.status).collect();
        assert_eq!(
            statuses,
            [429, 503, 429, 200, 429, 503, 429, 200, 429, 503, 429, 206]
        );
        // Each attempt a new request, with a token fetched for it.
        let tokens: std::collections::HashSet<&str> = sent.iter().map(|s| &*s.token).collect();
        assert_eq!(tokens.len(), sent.len());
        // The waits of each request double: within 1, 2 and 4 s bounds, from their upper halves.
        for op in sent.chunks(4) {
            for (n, w) in op.windows(2).enumerate() {
                let (gap, bound) = (w[1].at - w[0].at, Duration::from_secs(1 << n));
                assert!((bound / 2..=bound).contains(&gap), "wait {n}: {gap:?}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn gcs_gives_up_after_the_throttle_window_and_fails_other_errors_as_before() {
        let objects = ["slow", "forbidden", "broken"]
            .map(|k| (format!("p/{k}"), Bytes::from_static(b"x")))
            .into();
        let fault = |key: &str, _: usize, _: Duration| match key {
            "p/slow" => Some(429),
            "p/forbidden" => Some(403),
            "p/broken" => Some(500),
            _ => None,
        };
        let fake = FakeGcs::new(objects, fault);
        let store = fake::objects(&fake, "p", 0);
        let count = |key: &str| fake.sent().iter().filter(|s| s.key == key).count();

        let t0 = tokio::time::Instant::now();
        let err = store.get("slow").await.unwrap_err();
        assert!(matches!(err, ObjectError::Throttled { .. }), "{err}");
        assert!(
            t0.elapsed() <= Duration::from_secs(15 * 60),
            "{:?}",
            t0.elapsed()
        );
        assert!((30..=70).contains(&count("p/slow")), "{}", count("p/slow"));
        assert_throttle_waits(&fake.sent());

        assert!(store.get("missing").await.unwrap().is_none());
        assert_eq!(count("p/missing"), 1);
        let err = store.get("forbidden").await.unwrap_err();
        let denied = matches!(
            err,
            ObjectError::Store(object_store::Error::PermissionDenied { .. })
        );
        assert!(denied, "{err}");
        assert_eq!(count("p/forbidden"), 1);
        // A server error keeps object_store's own retries: 10 after the first attempt.
        let t0 = tokio::time::Instant::now();
        let err = store.get("broken").await.unwrap_err();
        assert!(matches!(err, ObjectError::Store(_)), "{err}");
        assert_eq!(count("p/broken"), 11);
        assert!(
            t0.elapsed() < Duration::from_secs(210),
            "{:?}",
            t0.elapsed()
        );
    }
}
