//! A fake key-value server of TensorStore's gRPC protocol, for tests of code that reads one: the
//! store of [`super::GrpcServer`], writable, in front of which a test injects the faults of a
//! server that fails, hangs or drops a read part way, and which records the reads it gets.

use std::net::SocketAddr;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use bytes::{Bytes, BytesMut};
use futures::StreamExt;
use tokio::sync::{oneshot, watch};
use tonic::{Request, Response, Status, Streaming};

use super::pb::tensorstore_grpc::kvstore::kv_store_service_server::KvStoreService;
use super::pb::tensorstore_grpc::kvstore::{
    DeleteRequest, DeleteResponse, ListRequest, ReadRequest, WriteRequest, WriteResponse,
};
use super::pb::tensorstore_grpc::GenerationAndTimestamp;
use super::serve::{generation_of, serve, Kv, ListStream, ReadStream};

/// A read the fake got.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Seen {
    /// The key as the server names it, with its leading `/`.
    pub key: String,
    /// The byte range asked for (`-1` ends: to the value's end), if one.
    pub range: Option<Range<i64>>,
    /// The generation the read asks for; empty if it asks for none.
    pub generation_if_equal: Vec<u8>,
}

/// What the fake does with a read in place of answering it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadFault {
    /// Answers it.
    None,
    /// Fails it with this status.
    Fail(tonic::Code),
    /// Answers it, but fails with `UNAVAILABLE` in place of the message after this many.
    CutAfter(usize),
    /// Never answers it.
    Hang,
}

/// Chooses a read's fault from its number among the reads the fake has got and what it asks for.
type Fault = Box<dyn Fn(usize, &Seen) -> ReadFault + Send + Sync>;

struct Shared {
    kv: Arc<Kv>,
    reads: Mutex<Vec<Seen>>,
    fault: Mutex<Fault>,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    /// Reads wait at its closed state, as they arrive.
    gate: watch::Sender<bool>,
}

/// A read from its arrival to the end of its answer.
struct Flight(Arc<Shared>);

impl Flight {
    fn enter(shared: &Arc<Shared>) -> Self {
        let now = shared.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        shared.max_in_flight.fetch_max(now, Ordering::SeqCst);
        Self(shared.clone())
    }
}

impl Drop for Flight {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

struct Faulty(Arc<Shared>);

#[tonic::async_trait]
impl KvStoreService for Faulty {
    type ReadStream = ReadStream;
    type ListStream = ListStream;

    async fn read(&self, req: Request<ReadRequest>) -> Result<Response<Self::ReadStream>, Status> {
        let req = req.into_inner();
        let seen = Seen {
            key: String::from_utf8_lossy(&req.key).into_owned(),
            range: req
                .byte_range
                .as_ref()
                .map(|r| r.inclusive_min..r.exclusive_max),
            generation_if_equal: req.generation_if_equal.to_vec(),
        };
        let n = {
            let mut reads = self.0.reads.lock().unwrap();
            reads.push(seen.clone());
            reads.len() - 1
        };
        let flight = Flight::enter(&self.0);
        let _ = (self.0.gate.subscribe()).wait_for(|open| *open).await;
        let fault = (self.0.fault.lock().unwrap())(n, &seen);
        let cut = match fault {
            ReadFault::None => None,
            ReadFault::Fail(code) => return Err(Status::new(code, "a fault of the fake")),
            ReadFault::CutAfter(parts) => Some(parts),
            ReadFault::Hang => std::future::pending().await,
        };
        let answer = self.0.kv.read(req)?;
        let answer = match cut {
            None => answer,
            Some(parts) => (answer.enumerate())
                .map(move |(i, m)| match i < parts {
                    true => m,
                    false => Err(Status::unavailable("a fault of the fake")),
                })
                .take(parts + 1)
                .boxed(),
        };
        Ok(Response::new(
            answer
                .map(move |m| {
                    let _flight = &flight;
                    m
                })
                .boxed(),
        ))
    }

    async fn write(
        &self,
        req: Request<Streaming<WriteRequest>>,
    ) -> Result<Response<WriteResponse>, Status> {
        let mut body = req.into_inner();
        let (mut key, mut value) = (None, BytesMut::new());
        while let Some(m) = body.message().await? {
            key.get_or_insert(m.key);
            value.extend_from_slice(&m.value_part);
        }
        let key =
            (key.filter(|k| !k.is_empty())).ok_or_else(|| Status::invalid_argument("no key"))?;
        let version = self.0.kv.put(key, value.freeze());
        Ok(Response::new(WriteResponse {
            status: None,
            generation_and_timestamp: Some(GenerationAndTimestamp {
                generation: generation_of(version),
                timestamp: None,
            }),
        }))
    }

    async fn delete(
        &self,
        req: Request<DeleteRequest>,
    ) -> Result<Response<DeleteResponse>, Status> {
        let key = req.into_inner().key;
        if key.is_empty() {
            return Err(Status::invalid_argument("no key"));
        }
        self.0.kv.withdraw(&key).await;
        Ok(Response::new(DeleteResponse::default()))
    }

    async fn list(&self, req: Request<ListRequest>) -> Result<Response<Self::ListStream>, Status> {
        Ok(Response::new(self.0.kv.list(req.into_inner())))
    }
}

/// A running fake server; dropping it stops it. Its keys are named as an [`Objects`] of its
/// `grpc://` root names them, without the leading `/` that the server keeps them under.
///
/// [`Objects`]: crate::object::Objects
pub struct FakeKv {
    pub addr: SocketAddr,
    shared: Arc<Shared>,
    _stop: oneshot::Sender<()>,
}

impl FakeKv {
    /// Starts a fake on a free port of the loopback, from the current runtime.
    pub async fn start() -> Self {
        let (gate, _) = watch::channel(true);
        let shared = Arc::new(Shared {
            kv: Kv::new(),
            reads: Mutex::default(),
            fault: Mutex::new(Box::new(|_, _| ReadFault::None)),
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
            gate,
        });
        let (addr, stop) = serve(Faulty(shared.clone()), "127.0.0.1:0").expect("the fake binds");
        Self {
            addr,
            shared,
            _stop: stop,
        }
    }

    /// The URL of `key` on this server; with `query`, as `grpc://` URLs take one.
    pub fn url(&self, key: &str, query: &str) -> String {
        match query.is_empty() {
            true => format!("grpc://{}/{key}", self.addr),
            false => format!("grpc://{}/{key}?{query}", self.addr),
        }
    }

    /// Sets the key's value; returns its generation.
    pub fn put(&self, key: &str, value: impl Into<Bytes>) -> Vec<u8> {
        let version = self.shared.kv.put(format!("/{key}").into(), value.into());
        generation_of(version).to_vec()
    }

    /// Chooses the fault of each read from now on.
    pub fn fault(&self, fault: impl Fn(usize, &Seen) -> ReadFault + Send + Sync + 'static) {
        *self.shared.fault.lock().unwrap() = Box::new(fault);
    }

    /// Holds the reads that arrive, unanswered, until [`Self::release`].
    pub fn hold(&self) {
        self.shared.gate.send_replace(false);
    }

    pub fn release(&self) {
        self.shared.gate.send_replace(true);
    }

    /// The reads the fake has got, in the order they arrived.
    pub fn reads(&self) -> Vec<Seen> {
        self.shared.reads.lock().unwrap().clone()
    }

    /// The reads that have arrived and not ended now, and the most there have been at once.
    pub fn in_flight(&self) -> usize {
        self.shared.in_flight.load(Ordering::SeqCst)
    }

    pub fn max_in_flight(&self) -> usize {
        self.shared.max_in_flight.load(Ordering::SeqCst)
    }
}
