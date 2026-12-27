//! A fake GCS for tests of code that reads it: its XML API over objects in memory, behind the
//! client [`Objects::open`] makes for GCS, failing requests as a test says.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine;
use bytes::Bytes;
use http_body_util::BodyExt;
use object_store::client::{
    HttpClient, HttpConnector, HttpError, HttpRequest, HttpResponse, HttpResponseBody, HttpService,
};
use object_store::ClientOptions;

use super::store::{gcs_client, Counted, HttpOptions, StoreObjects};
use super::throttle;
use super::Objects;

/// A request the fake GCS answered: the token it carried, its object, when, and the status.
#[derive(Debug, Clone)]
pub struct Sent {
    pub token: String,
    pub key: String,
    pub at: Duration,
    pub status: u16,
}

/// The status the fake GCS answers a request with in place of its object, if any, given the
/// object's key, the request's number among all the fake has had, and the time since the
/// fake was made.
pub type Fault = Box<dyn Fn(&str, usize, Duration) -> Option<u16> + Send + Sync>;

/// GCS's XML API over the objects of bucket `b` in memory: GETs, of whole objects or of one
/// byte range, and HEADs, each answered with the object's CRC-32C in `x-goog-hash` as GCS does;
/// single-request PUTs, create-only under `x-goog-if-generation-match: 0`; DELETEs; and lists of
/// a prefix, in one page. GETs and HEADs give the object's generation in `x-goog-generation`, and
/// a GET of a `generation` other than the object's is answered 404, as GCS answers one of a
/// generation replaced in a bucket that keeps no older versions.
pub struct FakeGcs {
    objects: Mutex<HashMap<String, Bytes>>,
    /// Each object's generation: 1 for those the fake is made with, and the next at each write. A
    /// deleted object's is kept, so that a write of its key after makes a newer one.
    generations: Mutex<HashMap<String, u64>>,
    /// The CRC-32C the responses give for each object: its bytes', unless a test changes it.
    pub crc32cs: Mutex<HashMap<String, u32>>,
    fault: Fault,
    t0: tokio::time::Instant,
    sent: Mutex<Vec<Sent>>,
    /// How long each request waits before it is answered: zero unless a test sets it.
    pub latency: Mutex<Duration>,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
}

impl std::fmt::Debug for FakeGcs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FakeGcs").finish_non_exhaustive()
    }
}

/// A GCS error response's status and body.
fn error(status: u16, code: &str) -> (u16, Bytes) {
    (status, format!("<Error><Code>{code}</Code></Error>").into())
}

impl FakeGcs {
    pub fn new(
        objects: HashMap<String, Bytes>,
        fault: impl Fn(&str, usize, Duration) -> Option<u16> + Send + Sync + 'static,
    ) -> Arc<Self> {
        let crcs = objects.iter().map(|(k, v)| (k.clone(), crc32c::crc32c(v)));
        let generations = objects.keys().map(|k| (k.clone(), 1));
        Arc::new(Self {
            crc32cs: Mutex::new(crcs.collect()),
            generations: Mutex::new(generations.collect()),
            objects: Mutex::new(objects),
            fault: Box::new(fault),
            t0: tokio::time::Instant::now(),
            sent: Mutex::default(),
            latency: Mutex::default(),
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
        })
    }

    /// The most requests the fake has held at once, each from its arrival to its answer.
    pub fn max_in_flight(&self) -> usize {
        self.max_in_flight.load(Ordering::SeqCst)
    }

    pub fn sent(&self) -> Vec<Sent> {
        self.sent.lock().unwrap().clone()
    }

    /// Replaces the object under `key` with `bytes`, as a write of it does: a new generation,
    /// with `bytes`' CRC-32C.
    pub fn replace(&self, key: &str, bytes: Bytes) {
        let mut objects = self.objects.lock().unwrap();
        let mut crcs = self.crc32cs.lock().unwrap();
        let mut generations = self.generations.lock().unwrap();
        crcs.insert(key.into(), crc32c::crc32c(&bytes));
        objects.insert(key.into(), bytes);
        *generations.entry(key.into()).or_default() += 1;
    }

    /// The keys of the objects the fake holds.
    pub fn keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.objects.lock().unwrap().keys().cloned().collect();
        keys.sort();
        keys
    }

    fn answer(&self, req: &http::request::Parts, body: Bytes) -> HttpResponse {
        let header = |h: &str| req.headers.get(h).map(|v| v.to_str().unwrap());
        let token = header("authorization").unwrap_or("");
        let path = req.uri.path();
        let query: HashMap<String, String> = (req.uri.query().unwrap_or("").split('&'))
            .filter(|q| !q.is_empty())
            .map(|q| {
                let (k, v) = q.split_once('=').unwrap_or((q, ""));
                (k.to_string(), percent_decoded(v))
            })
            .collect();
        // A list names the bucket alone, and its prefix in the query.
        let list = path == "/b";
        let key = match path.strip_prefix("/b/") {
            Some(k) => percent_decoded(k),
            None if list => query.get("prefix").cloned().unwrap_or_default(),
            None => panic!("a request of bucket b: {path}"),
        };
        let range = header("range").map(|v| {
            let (a, b) = v.strip_prefix("bytes=").unwrap().split_once('-').unwrap();
            a.parse::<usize>().unwrap()..b.parse::<usize>().unwrap() + 1
        });
        let at = self.t0.elapsed();
        let mut sent = self.sent.lock().unwrap();
        let mut headers = vec![];
        let mut objects = self.objects.lock().unwrap();
        let mut crcs = self.crc32cs.lock().unwrap();
        let mut generations = self.generations.lock().unwrap();
        let (status, body) = match (self.fault)(&key, sent.len(), at) {
            Some(429) => error(429, "SlowDown"),
            Some(503) => error(503, "ServiceUnavailable"),
            Some(s) => (s, Bytes::from_static(b"<Error></Error>")),
            None if list => {
                let mut keys: Vec<&String> =
                    objects.keys().filter(|k| k.starts_with(&key)).collect();
                keys.sort();
                let contents: String = (keys.iter())
                    .map(|k| {
                        format!(
                            "<Contents><Key>{k}</Key><Size>{}</Size>\
                             <LastModified>2024-01-01T00:00:00.000Z</LastModified>\
                             <ETag>\"1\"</ETag></Contents>",
                            objects[*k].len()
                        )
                    })
                    .collect();
                let xml = format!(
                    "<?xml version=\"1.0\" encoding=\"UTF-8\"?><ListBucketResult><Name>b</Name>\
                     <Prefix>{key}</Prefix><KeyCount>{}</KeyCount>{contents}</ListBucketResult>",
                    keys.len()
                );
                (200, xml.into())
            }
            None if req.method == http::Method::PUT => {
                assert!(
                    req.uri.query().is_none(),
                    "a single-request upload: {}",
                    req.uri
                );
                if header("x-goog-if-generation-match") == Some("0") && objects.contains_key(&key) {
                    error(412, "PreconditionFailed")
                } else {
                    crcs.insert(key.clone(), crc32c::crc32c(&body));
                    objects.insert(key.clone(), body);
                    *generations.entry(key.clone()).or_default() += 1;
                    headers.push(("etag", "\"1\"".to_string()));
                    (200, Bytes::new())
                }
            }
            None if req.method == http::Method::DELETE => match objects.remove(&key) {
                Some(_) => {
                    crcs.remove(&key);
                    (204, Bytes::new())
                }
                None => error(404, "NoSuchKey"),
            },
            None => match objects.get(&key) {
                Some(o)
                    if (query.get("generation"))
                        .is_none_or(|g| *g == generations[&key].to_string()) =>
                {
                    let generation = generations[&key];
                    let crc = crcs[&key].to_be_bytes();
                    let b64 = base64::engine::general_purpose::STANDARD.encode(crc);
                    headers.push((
                        "x-goog-hash",
                        format!("crc32c={b64},md5=AAAAAAAAAAAAAAAAAAAAAA=="),
                    ));
                    headers.push(("x-goog-generation", generation.to_string()));
                    headers.push(("etag", format!("\"{generation}\"")));
                    headers.push(("last-modified", "Mon, 01 Jan 2024 00:00:00 GMT".into()));
                    // As GCS: a range past the end is cut at it; one that starts past it is
                    // refused.
                    match range {
                        Some(r) if r.start >= o.len() => error(416, "InvalidRange"),
                        Some(r) => {
                            let r = r.start..r.end.min(o.len());
                            let whole = format!("bytes {}-{}/{}", r.start, r.end - 1, o.len());
                            headers.push(("content-range", whole));
                            headers.push(("content-length", r.len().to_string()));
                            (206, o.slice(r))
                        }
                        None => {
                            headers.push(("content-length", o.len().to_string()));
                            (200, o.clone())
                        }
                    }
                }
                _ => error(404, "NoSuchKey"),
            },
        };
        sent.push(Sent {
            token: token.trim_start_matches("Bearer ").into(),
            key,
            at,
            status,
        });
        let body = if req.method == http::Method::HEAD {
            Bytes::new()
        } else {
            body
        };
        let mut r = HttpResponse::new(HttpResponseBody::from(body));
        *r.status_mut() = http::StatusCode::from_u16(status).unwrap();
        for (k, v) in headers {
            r.headers_mut()
                .insert(k, http::HeaderValue::from_str(&v).unwrap());
        }
        r
    }
}

fn percent_decoded(s: &str) -> String {
    let (b, mut out, mut i) = (s.as_bytes(), vec![], 0);
    while i < b.len() {
        if b[i] == b'%' {
            out.push(u8::from_str_radix(&s[i + 1..i + 3], 16).unwrap());
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap()
}

/// A client of a [`FakeGcs`], and the connector that makes them.
#[derive(Debug, Clone)]
struct FakeGcsClient(Arc<FakeGcs>);

impl HttpConnector for FakeGcsClient {
    fn connect(&self, _: &ClientOptions) -> object_store::Result<HttpClient> {
        Ok(HttpClient::new(self.clone()))
    }
}

#[async_trait::async_trait]
impl HttpService for FakeGcsClient {
    async fn call(&self, req: HttpRequest) -> std::result::Result<HttpResponse, HttpError> {
        let fake = &self.0;
        let n = fake.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        fake.max_in_flight.fetch_max(n, Ordering::SeqCst);
        let (parts, body) = req.into_parts();
        let body = body.collect().await.expect("a request body").to_bytes();
        let latency = *fake.latency.lock().unwrap();
        tokio::time::sleep(latency).await;
        let answered = fake.answer(&parts, body);
        fake.in_flight.fetch_sub(1, Ordering::SeqCst);
        Ok(answered)
    }
}

/// Bearer tokens `h<host>-<n>`, a new one for each credential asked for.
#[derive(Debug)]
struct Tokens {
    host: usize,
    issued: AtomicUsize,
}

#[async_trait::async_trait]
impl object_store::CredentialProvider for Tokens {
    type Credential = object_store::gcp::GcpCredential;

    async fn get_credential(&self) -> object_store::Result<Arc<Self::Credential>> {
        let n = self.issued.fetch_add(1, Ordering::SeqCst);
        let bearer = format!("h{}-{n}", self.host);
        Ok(Arc::new(object_store::gcp::GcpCredential { bearer }))
    }
}

/// `fake`'s objects under `prefix`, as [`Objects::open`] reaches GCS's, with `host`'s tokens.
pub fn objects(fake: &Arc<FakeGcs>, prefix: &str, host: usize) -> Objects {
    let connector = Counted {
        connector: FakeGcsClient(fake.clone()),
        clients: 1,
        counts: Arc::default(),
    };
    let tokens = Tokens {
        host,
        issued: AtomicUsize::new(0),
    };
    let gcs = gcs_client("b", &HttpOptions::default(), connector)
        .with_credentials(Arc::new(tokens))
        .build()
        .unwrap();
    StoreObjects {
        store: Arc::new(gcs),
        prefix: prefix.into(),
    }
    .into()
}

/// Asserts that each attempt of a request after a throttled one came after a wait of the
/// throttle's: no sooner than half its first bound and no later than its cap. `sent` holds
/// every attempt of each request in order, one host's request per key.
pub fn assert_throttle_waits(sent: &[Sent]) {
    let mut last: HashMap<(&str, &str), &Sent> = HashMap::new();
    for s in sent {
        let host = s.token.split('-').next().unwrap();
        if let Some(prev) = last.insert((host, s.key.as_str()), s) {
            let gap = s.at - prev.at;
            assert!(throttle::throttles(prev.status), "{prev:?} then {s:?}");
            assert!(gap >= Duration::from_millis(500), "{prev:?} then {s:?}");
            assert!(gap <= Duration::from_secs(30), "{prev:?} then {s:?}");
        }
    }
}
