//! The `tpu_xfer._native` extension module: the agent, its regions, descriptor lists, peers,
//! grants and requests, backends written in Python, and stores of KV segments. Every wait runs with the GIL released; a
//! Python backend's batches are handed to it on a thread of its own, once per batch.
//!
//! At the interpreter's exit, before it finalizes, the module shuts down ([`shutdown`]): a thread
//! of the module's that attached to the interpreter once it finalizes would be ended there by
//! the interpreter, unwound through the module's frames mid-call.

use std::any::Any;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use bytes::Bytes;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyTimeoutError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use pyo3::IntoPyObjectExt;

mod relay;

use crate::backend::{
    Backend, Batch, BatchId, Completion, MemKind, Pair, RegionInfo, Source, Span,
};
use crate::object::{HttpOptions, Objects};
use crate::segments::fake::{FakeKnobs, FakeSegments};
use crate::segments::gcs::GcsSegments;
use crate::segments::local::LocalSegments;
use crate::segments::{
    KvSegmentStore, KvStoreError, SegmentKey, SegmentMeta, SegmentPrefix, Stream, Survives,
};
use crate::{
    Agent, AgentConfig, CopiesState, CopiesWatch, Corrupt, Desc, DescList, ExposeOpts, FileMode,
    Grant, HostKind, Notifications, Peer, Posted, Region, ReqOpts, Side, SourceReport, Status, Sum,
    Verify,
};

/// The exceptions, one per kind of [`crate::Error`].
mod exc {
    use pyo3::create_exception;
    use pyo3::exceptions::PyException;

    create_exception!(
        tpu_xfer,
        Error,
        PyException,
        "A call tpu_xfer refused or failed."
    );
    create_exception!(tpu_xfer, Invalid, Error);
    create_exception!(tpu_xfer, Busy, Error);
    create_exception!(tpu_xfer, Revoked, Error);
    create_exception!(tpu_xfer, DeadlineExceeded, Error);
    create_exception!(tpu_xfer, Cancelled, Error);
    create_exception!(tpu_xfer, IntegrityError, Error);
    create_exception!(tpu_xfer, TransformError, Error);
    create_exception!(tpu_xfer, IoError, Error);
    create_exception!(
        tpu_xfer,
        NotFound,
        IoError,
        "A file or an object that is not there."
    );
    create_exception!(tpu_xfer, PeerFailed, Error);
    create_exception!(tpu_xfer, BackendError, Error);
    create_exception!(
        tpu_xfer,
        WireMismatch,
        Error,
        "A peer of another wire version than this library's."
    );
    create_exception!(
        tpu_xfer,
        Conflict,
        Error,
        "A put of a segment whose key holds other bytes."
    );
    create_exception!(
        tpu_xfer,
        Unavailable,
        Error,
        "A request a store failed, which it may take later."
    );
    create_exception!(
        tpu_xfer,
        Denied,
        Error,
        "A request a store refused the caller's credentials for."
    );
}

pub(crate) fn py_err(e: crate::Error) -> PyErr {
    let msg = e.to_string();
    match e {
        crate::Error::Invalid(_) => exc::Invalid::new_err(msg),
        crate::Error::Busy(_) => exc::Busy::new_err(msg),
        crate::Error::Revoked => exc::Revoked::new_err(msg),
        crate::Error::Deadline => exc::DeadlineExceeded::new_err(msg),
        crate::Error::Cancelled => exc::Cancelled::new_err(msg),
        crate::Error::Integrity {
            desc,
            expected,
            got,
        } => integrity_error(msg, desc, expected, got),
        crate::Error::Transform { desc, .. } => {
            Python::attach(|py| {
                let e = exc::TransformError::new_err(msg);
                // A failure to set the attribute leaves the error as it is.
                let _ = e.value(py).setattr("desc", desc);
                e
            })
        }
        crate::Error::Io(e) if e.kind() == std::io::ErrorKind::NotFound => {
            exc::NotFound::new_err(msg)
        }
        crate::Error::Io(_) => exc::IoError::new_err(msg),
        crate::Error::PeerFailed(_) => exc::PeerFailed::new_err(msg),
        crate::Error::Backend { .. } => exc::BackendError::new_err(msg),
        crate::Error::Wire { .. } => exc::WireMismatch::new_err(msg),
    }
}

/// An `IntegrityError` of `msg` whose `desc`, `expected` and `got` are the descriptor that landed
/// with another sum and its two sums, as `armed_sums` gives a sum.
fn integrity_error(msg: String, desc: usize, expected: Sum, got: Sum) -> PyErr {
    Python::attach(|py| {
        let e = exc::IntegrityError::new_err(msg);
        let named = (|| -> PyResult<()> {
            let v = e.value(py);
            v.setattr("desc", desc)?;
            v.setattr("expected", sum_obj(py, expected)?)?;
            v.setattr("got", sum_obj(py, got)?)
        })();
        named.map_or_else(|failed| failed, |()| e)
    })
}

/// The runtime of the module's agents, made once and never shut down: a request's task may
/// outlive the Python objects that posted it. Its workers are [`default_workers`].
fn runtime() -> &'static tokio::runtime::Runtime {
    runtime_of(None)
}

/// The module's runtime ([`runtime`]), started with `workers` workers, if given, should no call
/// have started it yet; once started, it keeps its workers.
fn runtime_of(workers: Option<usize>) -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        let workers = workers.unwrap_or_else(|| {
            let nics: Vec<crate::topology::Nic> =
                crate::topology::Topology::read().nics().cloned().collect();
            default_workers(&nics)
        });
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(workers)
            .thread_name("tpu-xfer")
            .enable_all()
            .build()
            .expect("the tpu_xfer runtime starts")
    })
}

/// The runtime workers of a host of data NICs `nics`: as many as they and the CPUs this process
/// may use take ([`crate::tcp::workers_for`]).
fn default_workers(nics: &[crate::topology::Nic]) -> usize {
    crate::tcp::workers_for(nics, crate::topology::allowed_cpus().len())
}

fn secs(s: f64) -> Duration {
    Duration::from_secs_f64(s.max(0.0))
}

fn kind_named(name: &str) -> PyResult<MemKind> {
    MemKind::ALL
        .into_iter()
        .find(|k| k.name() == name)
        .ok_or_else(|| PyValueError::new_err(format!("no memory kind {name:?}")))
}

/// Set by [`shutdown`] at the interpreter's exit: from then on no thread attaches to the
/// interpreter through [`attached`].
static EXITING: AtomicBool = AtomicBool::new(false);
/// The calls of [`attached`] running now, which [`shutdown`] waits out once it has set `EXITING`.
static ATTACHED: AtomicUsize = AtomicUsize::new(0);

/// `f`, run attached to the interpreter, unless the module has shut down for the interpreter's
/// exit ([`shutdown`]): `None` then.
fn attached<R>(f: impl for<'py> FnOnce(Python<'py>) -> R) -> Option<R> {
    struct Counted;
    impl Drop for Counted {
        fn drop(&mut self) {
            ATTACHED.fetch_sub(1, Ordering::SeqCst);
        }
    }
    ATTACHED.fetch_add(1, Ordering::SeqCst);
    let _counted = Counted;
    // Read once counted: a shutdown that sets EXITING after this read waits for the call.
    (!EXITING.load(Ordering::SeqCst)).then(|| Python::attach(f))
}

/// Drops `held`, which holds Python objects, attached to the interpreter; past the module's
/// shutdown, never: what it holds then goes with the process.
fn drop_attached<T>(held: T) {
    let mut held = Some(held);
    attached(|_| drop(held.take()));
    std::mem::forget(held);
}

/// A Python object a region keeps, dropped attached ([`drop_attached`]).
struct PyOwner(Option<Py<PyAny>>);

impl Drop for PyOwner {
    fn drop(&mut self) {
        if let Some(owner) = self.0.take() {
            drop_attached(owner);
        }
    }
}

/// A buffer a region keeps, released attached ([`drop_attached`]).
struct HeldBuffer(Option<PyBuffer<u8>>);

impl Drop for HeldBuffer {
    fn drop(&mut self) {
        drop_attached(self.0.take());
    }
}

/// The Python object that keeps `span`'s region, if it is one.
fn owner_of(py: Python<'_>, span: &Span) -> Option<Py<PyAny>> {
    let owner = span.owner().downcast_ref::<PyOwner>()?;
    owner.0.as_ref().map(|o| o.clone_ref(py))
}

/// A device's memory: one single-device array (`array`), which a backend that lands bytes in the
/// region replaces with the array they landed in. Threads of a backend read and replace the array
/// at once, so it is held under a lock, which no call holds while Python code runs: the array a
/// replacement lets go is released once the lock is, as its release can run Python code (a
/// finalizer of the array's), and so let another thread take the GIL.
#[pyclass(module = "tpu_xfer._native", name = "DeviceBuffer", frozen)]
struct DeviceBuffer {
    array: Mutex<Py<PyAny>>,
}

#[pymethods]
impl DeviceBuffer {
    #[new]
    fn new(array: Py<PyAny>) -> Self {
        Self {
            array: Mutex::new(array),
        }
    }

    #[getter]
    fn array(&self, py: Python<'_>) -> Py<PyAny> {
        self.array.lock().unwrap().clone_ref(py)
    }

    #[setter]
    fn set_array(&self, array: Py<PyAny>) {
        let old = std::mem::replace(&mut *self.array.lock().unwrap(), array);
        // Let go once the statement above has released the lock.
        drop(old);
    }
}

/// An agent's worker threads per NUMA node unless it names another count.
const THREADS_PER_NODE: usize = 24;

/// The data NIC `name` of address `addr`, of no known kind, speed or node.
fn nic_of((name, addr): (String, String)) -> PyResult<crate::topology::Nic> {
    let addr = (addr.parse())
        .map_err(|e| exc::Invalid::new_err(format!("NIC {name}'s address {addr:?}: {e}")))?;
    Ok(crate::topology::Nic {
        name,
        addrs: vec![addr],
        ..Default::default()
    })
}

#[pyclass(module = "tpu_xfer._native", name = "Agent", frozen)]
struct PyAgent(Agent);

#[pymethods]
impl PyAgent {
    /// An agent named `name`, serving grants and writes on `listen` (`ip:port`, port 0 picks
    /// one) if given, its tcp pulls over `tcp_streams` streams to each peer (by default, as many
    /// as the host's data NICs take: `network()["tcp_streams"]`), its memcpy batches cut into
    /// parts of at least `memcpy_part_bytes` for its workers, and the CRC-32C of bytes landed
    /// over tcp or by a read of copies taken and checked unless `chunk_crc` is false
    /// (`AgentConfig::chunk_crc`). `nics`, if given, a `(name, address)` per data NIC, replaces
    /// the host's data NICs read from sysfs (`AgentConfig::nics`). `runtime_workers`, if given,
    /// is the worker threads of the runtime every agent of the process runs its transfers on (by
    /// default, as many as the host's data NICs and CPUs take: `network()["runtime_workers"]`).
    /// The first agent, or other call that needs the runtime, starts it, and it keeps its
    /// workers from then: an agent of other `runtime_workers` than the runtime's is refused.
    /// `ring_slots_per_device` is the slots of the agent's own rings per device a ring serves
    /// beside their lookahead (`AgentConfig::ring_slots_per_device`): at least the moves an
    /// HBM backend keeps in flight per device. `tcp_window_bytes`, if given, bounds the bytes the
    /// agent has pulled over tcp from one peer and not landed (`AgentConfig::tcp_window_bytes`).
    #[new]
    #[pyo3(signature = (name, listen = None, max_posted = 1024, threads_per_node = THREADS_PER_NODE,
                        tcp_streams = None, memcpy_part_bytes = crate::memcpy::PART_BYTES,
                        chunk_crc = true, nics = None, runtime_workers = None,
                        ring_slots_per_device = crate::agent::RING_SLOTS_PER_DEVICE,
                        tcp_window_bytes = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        name: &str,
        listen: Option<String>,
        max_posted: usize,
        threads_per_node: usize,
        tcp_streams: Option<usize>,
        memcpy_part_bytes: u64,
        chunk_crc: bool,
        nics: Option<Vec<(String, String)>>,
        runtime_workers: Option<usize>,
        ring_slots_per_device: u64,
        tcp_window_bytes: Option<u64>,
    ) -> PyResult<Self> {
        if runtime_workers == Some(0) {
            return Err(exc::Invalid::new_err("a runtime of 0 workers"));
        }
        let rt = runtime_of(runtime_workers);
        let running = rt.metrics().num_workers();
        if let Some(w) = runtime_workers.filter(|&w| w != running) {
            return Err(exc::Invalid::new_err(format!(
                "runtime_workers={w}: the process's runtime has started with {running} workers"
            )));
        }
        let _in = rt.enter();
        let nics = nics
            .map(|nics| nics.into_iter().map(nic_of).collect::<PyResult<Vec<_>>>())
            .transpose()?;
        let cfg = AgentConfig {
            listen,
            max_posted,
            threads_per_node,
            tcp_streams,
            memcpy_part_bytes,
            chunk_crc,
            nics,
            ring_slots_per_device,
            tcp_window_bytes,
        };
        Agent::new(name, cfg).map(Self).map_err(py_err)
    }

    /// `{"seconds", "tcp_streams", "tcp_sources", "nics", "memcpy_parts", "crc_s", "tcp_retries"}`:
    /// the agent's age, its tcp streams to each peer, the most peers its tcp reads pull from at
    /// once (`Stats::tcp_sources`), per local interface (each data NIC, then each other local
    /// address that carried bytes, such as loopback's) `{"nic", "received", "sent",
    /// "received_rate", "sent_rate"}`, the bytes over tcp since the agent was made and their GB/s over its age,
    /// per node of the workers that copied them, in node order, `{"node", "parts", "bytes",
    /// "seconds"}` of the `memcpy` backend's parts copied by workers, the seconds summed over the
    /// node's workers, and the seconds spent taking the CRC-32Cs of bytes landed over tcp or by a
    /// read of copies (`Stats::crc_s`), and the stripes read over tcp that were asked for again
    /// after their stream failed (`Stats::tcp_retries`).
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.0.stats();
        let nics = PyList::empty(py);
        for n in &st.nics {
            let d = PyDict::new(py);
            d.set_item("nic", &n.nic)?;
            d.set_item("received", n.received)?;
            d.set_item("sent", n.sent)?;
            d.set_item("received_rate", n.received_rate)?;
            d.set_item("sent_rate", n.sent_rate)?;
            nics.append(d)?;
        }
        let d = PyDict::new(py);
        d.set_item("seconds", st.seconds)?;
        d.set_item("tcp_streams", st.tcp_streams)?;
        d.set_item("tcp_sources", st.tcp_sources)?;
        d.set_item("nics", nics)?;
        let parts = PyList::empty(py);
        for (node, t) in &st.memcpy_parts {
            let p = PyDict::new(py);
            p.set_item("node", *node)?;
            p.set_item("parts", t.parts)?;
            p.set_item("bytes", t.bytes)?;
            p.set_item("seconds", t.seconds)?;
            parts.append(p)?;
        }
        d.set_item("memcpy_parts", parts)?;
        d.set_item("crc_s", st.crc_s)?;
        d.set_item("tcp_retries", st.tcp_retries)?;
        Ok(d)
    }

    /// Has the agent's tcp reads pull from at most `most` peers at once, or with `None`, from as
    /// many as its streams take (`stats()["tcp_sources"]`): a count forced for a measurement of
    /// the bound, not a setting of the agent's.
    #[pyo3(signature = (most))]
    fn _force_tcp_sources(&self, most: Option<usize>) -> PyResult<()> {
        if most == Some(0) {
            return Err(PyValueError::new_err("a read pulls from one peer at least"));
        }
        self.0.force_tcp_sources(most);
        Ok(())
    }

    #[getter]
    fn name(&self) -> String {
        self.0.name().to_string()
    }

    /// `nbytes` of pinned host memory in pieces of `piece_bytes`, bound to NUMA node `numa` and
    /// faulted in there. By default, the node of the TPU functions: none on a host without them,
    /// and Invalid, naming their nodes, where they are on more than one. Once an HBM backend that
    /// allocates pinned memory is added (`tpu_xfer_jax.HbmBackend`), the memory of a `device`
    /// given (a jax device of this process) is the backend's for that device, placed on the node
    /// and in huge pages as the agent's own is, as far as the kernel moves and collapses the pages
    /// the backend faulted in: the region's `owner` is what keeps it, and its node is read back
    /// from its pages. It moves to and from `device` in one hop, and to and from other
    /// devices through a ring. Without a `device`, the memory is the agent's own, which moves to
    /// and from devices through a ring.
    #[pyo3(signature = (nbytes, piece_bytes = 512 << 20, numa = None, device = None))]
    fn alloc_pinned(
        &self,
        py: Python<'_>,
        nbytes: u64,
        piece_bytes: u64,
        numa: Option<u32>,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyRegion> {
        let device = device.map(device_id).transpose()?;
        let agent = self.0.clone();
        let region = py.detach(|| agent.alloc_pinned(nbytes, piece_bytes, numa, device));
        region.map(PyRegion).map_err(py_err)
    }

    /// Registers the bytes of `buffer`, a C-contiguous buffer of pageable host memory, kept
    /// until the region and every request on it are gone; a read-only buffer (`bytes`) is a
    /// source only.
    fn register_host(&self, buffer: PyBuffer<u8>) -> PyResult<PyRegion> {
        if !buffer.is_c_contiguous() {
            return Err(exc::Invalid::new_err("a registered buffer is C-contiguous"));
        }
        let (ptr, len) = (buffer.buf_ptr() as *mut u8, buffer.len_bytes() as u64);
        if buffer.readonly() {
            let owner = Box::new(HeldBuffer(Some(buffer)));
            // SAFETY: as below; nothing writes a read-only buffer, which the region keeps from
            // being a destination.
            let r = unsafe { self.0.register_host_readonly(ptr, len, owner) };
            return Ok(PyRegion(r));
        }
        let owner = Box::new(HeldBuffer(Some(buffer)));
        // SAFETY: the buffer's bytes, kept by its owner, the region; its exporter keeps them in
        // place while the buffer is held.
        let r = unsafe { self.0.register_host(ptr, len, HostKind::Pageable, owner) };
        r.map(PyRegion).map_err(py_err)
    }

    /// Registers `nbytes` of host memory at `address` that `owner` keeps, such as another
    /// library's pinned buffer: pinned memory in pieces of `piece_bytes` (default: one) if
    /// `pinned`. An HBM backend that allocates pinned memory moves no pinned memory registered
    /// here at once: a request moves it to and from device memory through a ring of the
    /// backend's memory. The caller keeps the memory unwritten while a request reads it.
    #[pyo3(signature = (address, nbytes, owner, pinned = false, piece_bytes = None))]
    fn register_host_ptr(
        &self,
        address: usize,
        nbytes: u64,
        owner: Py<PyAny>,
        pinned: bool,
        piece_bytes: Option<u64>,
    ) -> PyResult<PyRegion> {
        let kind = if pinned {
            HostKind::Pinned {
                piece: piece_bytes.unwrap_or(nbytes),
            }
        } else {
            HostKind::Pageable
        };
        let owner = Box::new(PyOwner(Some(owner)));
        // SAFETY: the caller's word that `owner` keeps `nbytes` at `address`.
        let r = unsafe {
            self.0
                .register_host(address as *mut u8, nbytes, kind, owner)
        };
        r.map(PyRegion).map_err(py_err)
    }

    /// Registers `nbytes` of the file at `path`, for direct I/O if `direct`, created and grown
    /// for a write if `write`.
    #[pyo3(signature = (path, nbytes, direct = false, write = false))]
    fn register_file(
        &self,
        py: Python<'_>,
        path: &str,
        nbytes: u64,
        direct: bool,
        write: bool,
    ) -> PyResult<PyRegion> {
        let agent = self.0.clone();
        let mode = FileMode { direct, write };
        let r = py.detach(|| agent.register_file(Path::new(path), nbytes, mode));
        r.map(PyRegion).map_err(py_err)
    }

    /// Registers the object at `url` (`gs://bucket/key`, or a path): of `nbytes` if given, else
    /// as it is, looked up here. A read of a GCS object looked up is of the generation looked up,
    /// and raises NotFound once the object is replaced.
    #[pyo3(signature = (url, nbytes = None))]
    fn register_object(
        &self,
        py: Python<'_>,
        url: &str,
        nbytes: Option<u64>,
    ) -> PyResult<PyRegion> {
        let agent = self.0.clone();
        let r = py.detach(|| runtime().block_on(agent.register_object(url, nbytes)));
        r.map(PyRegion).map_err(py_err)
    }

    /// [`Self::register_object`] of each of `urls`, in order, looked up at once: for the many keys
    /// of the servers that one request reads. `nbytes`, if given, is one size or None for each
    /// url.
    #[pyo3(signature = (urls, nbytes = None))]
    fn register_objects(
        &self,
        py: Python<'_>,
        urls: Vec<String>,
        nbytes: Option<Vec<Option<u64>>>,
    ) -> PyResult<Vec<PyRegion>> {
        let sizes = nbytes.unwrap_or_else(|| vec![None; urls.len()]);
        if sizes.len() != urls.len() {
            return Err(PyValueError::new_err("nbytes is one size for each url"));
        }
        let agent = self.0.clone();
        let objects: Vec<(&str, Option<u64>)> =
            urls.iter().map(String::as_str).zip(sizes).collect();
        let r = py.detach(|| runtime().block_on(agent.register_objects(&objects)));
        r.map(|regions| regions.into_iter().map(PyRegion).collect())
            .map_err(py_err)
    }

    /// Registers each addressable shard of `array`, a 1-D uint32 jax array of whole 4 KiB pages a
    /// shard, as a region of device memory of the shard's device, in the order of its
    /// `addressable_shards`; each region's owner is a `DeviceBuffer` of the shard's single-device
    /// array. `nodes` maps a
    /// shard's device to its NUMA node (`tpu_xfer_jax.device_numa`); a device it maps to None,
    /// or that it lacks, is on the node of the TPU functions if they are all on one, else on none
    /// known. With `backend`, the regions are moved by that backend alone, which takes arrays of
    /// any shape and dtype: `array` is then also a `jax.ShapeDtypeStruct` on one device, a region
    /// whose `DeviceBuffer` holds the struct until a landing gives it its array.
    #[pyo3(signature = (array, nodes = None, backend = None))]
    fn register_device(
        &self,
        array: &Bound<'_, PyAny>,
        nodes: Option<&Bound<'_, PyAny>>,
        backend: Option<&str>,
    ) -> PyResult<Vec<PyRegion>> {
        let owner = |data: Bound<'_, PyAny>| -> PyResult<Box<PyOwner>> {
            let owner = Py::new(array.py(), DeviceBuffer::new(data.unbind()))?;
            Ok(Box::new(PyOwner(Some(owner.into_any()))))
        };
        if let (Some(backend), false) = (backend, array.hasattr("addressable_shards")?) {
            let devices = array.getattr("sharding")?.getattr("device_set")?;
            if devices.len()? != 1 {
                return Err(exc::Invalid::new_err(
                    "a device region to land in is of a struct on one device",
                ));
            }
            let device = devices.try_iter()?.next().expect("one device")?;
            let shape: Vec<u64> = array.getattr("shape")?.extract()?;
            let itemsize: u64 = array.getattr("dtype")?.getattr("itemsize")?.extract()?;
            let size: u64 = shape.iter().product();
            let id = device_id(&device)?;
            let node = node_in(nodes, device)?;
            let owner = owner(array.clone())?;
            let region = self
                .0
                .register_device_for(backend, size * itemsize, id, node, owner);
            return Ok(vec![PyRegion(region)]);
        }
        let mut out = Vec::new();
        for shard in array.getattr("addressable_shards")?.try_iter()? {
            let shard = shard?;
            let device = shard.getattr("device")?;
            let id = device_id(&device)?;
            let node = node_in(nodes, device)?;
            let data = shard.getattr("data")?;
            let dtype: String = data.getattr("dtype")?.str()?.extract()?;
            let ndim: usize = data.getattr("ndim")?.extract()?;
            let nbytes: u64 = data.getattr("nbytes")?.extract()?;
            if let Some(backend) = backend {
                let region = self
                    .0
                    .register_device_for(backend, nbytes, id, node, owner(data)?);
                out.push(PyRegion(region));
                continue;
            }
            if dtype != "uint32" || ndim != 1 || !nbytes.is_multiple_of(4096) {
                return Err(exc::Invalid::new_err(format!(
                    "a device region is a 1-D uint32 shard of whole 4 KiB pages, not a {ndim}-D \
                     {dtype} shard of {nbytes} bytes"
                )));
            }
            let region = self.0.register_device(nbytes, id, node, owner(data)?);
            out.push(PyRegion(region));
        }
        Ok(out)
    }

    /// Adds `backend`, a Python object that moves its `pairs` (`[(kind, kind)]`, kinds named as
    /// `Region.kind`) between memories of this process: the agent calls its `register(info)` and
    /// `deregister(info)` (`info`: a dict of the region's `id`, `kind`, `address`, `nbytes`,
    /// `piece`, `device` and `owner`: `device` the `id` of the jax device of device memory, or of
    /// the device a backend allocated pinned memory for, else None; at a register `owner` the
    /// Python object that keeps the region's memory (`Span.owner`) if one does, else None), and
    /// on a thread of the backend's own, its `post(batch, completion)` and `cancel(batch_id)`. At
    /// the interpreter's exit, once its batches have ended, the module calls its `close()`, if it
    /// has one, before it deregisters its regions, also where the agent and every region of it
    /// were dropped before: a backend ends its own threads there, and returns False if one is
    /// still running, which leaves its regions registered.
    ///
    /// A backend that lends memory to peers' backends of its name has an `address`, where they
    /// read what it lends, and `lend(uuid, span, timeout_s)` and `unlend(uuid)`, called as a
    /// grant lent through it (`expose_pending(.., via=name)`) is armed and taken back, on the
    /// caller's thread. A backend that reads peers' lends has `reads`, pairs of kinds as `pairs`
    /// has, each from the peer's memory into this process's: the source of each such move is a
    /// `RemoteSpan`.
    ///
    /// A backend that allocates pinned memory has `alloc_pinned(nbytes, node, device)`, which
    /// returns the address of `nbytes` of pinned host memory that the DMA of the jax device of id
    /// `device` reaches, a multiple of 4 KiB, for NUMA node `node` (None: any), which the agent
    /// places its pages on once it returns, and the object that keeps the memory, the region's
    /// owner. Once it moves
    /// pinned memory into device memory, the agent allocates a device's pools and rings through
    /// it, on the caller's thread, and a request moves other pinned memory, or memory allocated
    /// for another device, to and from a device through a ring the backend allocated for it.
    fn add_backend(&self, backend: &Bound<'_, PyAny>) -> PyResult<()> {
        let name: String = backend.getattr("name")?.extract()?;
        let kinds = |attr: &str| -> PyResult<Vec<(MemKind, MemKind)>> {
            if !backend.hasattr(attr)? {
                return Ok(Vec::new());
            }
            let named: Vec<(String, String)> = backend.getattr(attr)?.extract()?;
            (named.iter())
                .map(|(a, b)| Ok((kind_named(a)?, kind_named(b)?)))
                .collect()
        };
        let local = kinds("pairs")?.into_iter().map(|(a, b)| Pair::Local(a, b));
        let reads = kinds("reads")?.into_iter().map(|(a, b)| Pair::Read(a, b));
        let pairs = local.chain(reads).collect();
        let address = if backend.hasattr("address")? {
            Some(backend.getattr("address")?.extract()?)
        } else {
            None
        };
        let allocates = backend.hasattr("alloc_pinned")?;
        let obj = backend.clone().unbind();
        let b = Arc::new(PyBackend::start(name, pairs, address, allocates, obj)?);
        let mut all = BACKENDS.lock().unwrap();
        all.retain(|b| b.strong_count() > 0);
        all.push(Arc::downgrade(&b));
        drop(all);
        self.0.add_backend(b);
        Ok(())
    }

    /// The bytes a peer's `load_remote` takes.
    fn local_meta<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.0.local_meta())
    }

    fn load_remote(&self, meta: &[u8]) -> PyResult<PyPeer> {
        self.0.load_remote(meta).map(PyPeer).map_err(py_err)
    }

    /// Opens the streams to `peer` that are not open yet, within `timeout_s`.
    #[pyo3(signature = (peer, timeout_s = 30.0))]
    fn connect(&self, py: Python<'_>, peer: &PyPeer, timeout_s: f64) -> PyResult<()> {
        let (agent, peer) = (self.0.clone(), peer.0.clone());
        let got = py.detach(|| {
            runtime().block_on(async {
                tokio::time::timeout(secs(timeout_s), agent.connect(&peer)).await
            })
        });
        match got {
            Ok(r) => r.map_err(py_err),
            Err(_) => Err(PyTimeoutError::new_err(format!(
                "{}'s streams did not open within {timeout_s} s",
                peer.name()
            ))),
        }
    }

    /// Brings the streams to `peer` up to speed (`Agent::warm_up`): opens them, then carries
    /// traffic over each until it has carried `bytes_per_stream` bytes or `seconds` have passed,
    /// whichever is first. Returns `{"bytes", "seconds", "streams"}`: what it carried over all
    /// the streams, the seconds it took and the streams. The call fails with a timeout after
    /// `timeout_s`.
    #[pyo3(signature = (peer, bytes_per_stream = 1 << 30, seconds = 1.0, timeout_s = 30.0))]
    fn warm_up<'py>(
        &self,
        py: Python<'py>,
        peer: &PyPeer,
        bytes_per_stream: u64,
        seconds: f64,
        timeout_s: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (agent, peer) = (self.0.clone(), peer.0.clone());
        let got = py.detach(|| {
            runtime().block_on(async {
                let warmed = agent.warm_up(&peer, bytes_per_stream, seconds);
                tokio::time::timeout(secs(timeout_s), warmed).await
            })
        });
        let warmed = match got {
            Ok(r) => r.map_err(py_err)?,
            Err(_) => {
                return Err(PyTimeoutError::new_err(format!(
                    "{}'s streams were not warmed up within {timeout_s} s",
                    peer.name()
                )))
            }
        };
        let d = PyDict::new(py);
        d.set_item("bytes", warmed.bytes)?;
        d.set_item("seconds", warmed.seconds)?;
        d.set_item("streams", warmed.streams)?;
        Ok(d)
    }

    /// Grants one peer `uses` reads (or writes, if `write`) of `descs` for `deadline_s`. A grant
    /// of device memory is of one read over tcp: its descriptors land in host memory one at a
    /// time as the agent's ring has room, each lent once it has. A `pending` grant, a read grant
    /// of host memory, is read descriptor by descriptor as `landed` arms each.
    #[pyo3(signature = (descs, deadline_s = 30.0, uses = 1, write = false, pending = false))]
    fn expose(
        &self,
        py: Python<'_>,
        descs: &PyDescList,
        deadline_s: f64,
        uses: u32,
        write: bool,
        pending: bool,
    ) -> PyResult<PyGrant> {
        let mut opts = ExposeOpts::read(secs(deadline_s));
        opts.uses = uses;
        opts.write = write;
        opts.pending = pending;
        let (agent, descs) = (self.0.clone(), descs.list.clone());
        // Released: a grant of device memory may make a ring, as a request may.
        let grant = py.detach(|| agent.expose(&descs, opts));
        grant.map(PyGrant).map_err(py_err)
    }

    /// Arms descriptors `descs` (indices) of `grant`, a pending grant of this agent's: their
    /// bytes have landed and are written no more. `sums`, if given, a sum per descriptor of
    /// `descs`, each a CRC-32C as an int or a device checksum as a tuple of its two lanes: what
    /// readers check each against, for a grant exposed without them.
    #[pyo3(signature = (grant, descs, sums = None))]
    fn landed(
        &self,
        grant: &PyGrant,
        descs: Vec<usize>,
        sums: Option<Vec<Bound<'_, PyAny>>>,
    ) -> PyResult<()> {
        let Some(sums) = sums else {
            return self.0.landed(&grant.0, &descs).map_err(py_err);
        };
        if sums.len() != descs.len() {
            return Err(PyValueError::new_err(format!(
                "{} sums of {} descriptors",
                sums.len(),
                descs.len()
            )));
        }
        let summed = (descs.into_iter().zip(&sums))
            .map(|(k, s)| Ok((k, sum_from(s)?)))
            .collect::<PyResult<Vec<_>>>()?;
        self.0.landed_summed(&grant.0, &summed).map_err(py_err)
    }

    /// Grants one peer `uses` reads for `deadline_s` of descriptors of `sizes`, each a tuple
    /// `(nbytes, crc32c=None, device_sum=None)`, with no memory behind them yet: a pending grant
    /// each of whose descriptors `land` binds to memory and arms. At its deadline the grant ends,
    /// as a revoke ends it. With `via`, the name of one of the agent's backends that lends, each
    /// descriptor is lent through it as `land` arms it, in a region bound to it, for the
    /// reader's backend of the same name to read: a grant of one read.
    #[pyo3(signature = (sizes, deadline_s = 30.0, uses = 1, via = None))]
    fn expose_pending(
        &self,
        sizes: Vec<Bound<'_, PyAny>>,
        deadline_s: f64,
        uses: u32,
        via: Option<String>,
    ) -> PyResult<PyGrant> {
        let descs = sizes.iter().map(sized).collect::<PyResult<Vec<_>>>()?;
        let mut opts = ExposeOpts::read(secs(deadline_s));
        opts.uses = uses;
        opts.via = via;
        let grant = self.0.expose_pending(&descs, opts);
        grant.map(PyGrant).map_err(py_err)
    }

    /// Binds descriptor `i` of `grant`, a grant of this agent's `expose_pending`, to `desc`, host
    /// memory of its length holding its bytes, and arms it; with `sum`, if given, as `landed`
    /// takes one.
    #[pyo3(signature = (grant, i, desc, sum = None))]
    fn land(
        &self,
        grant: &PyGrant,
        i: usize,
        desc: &PyDesc,
        sum: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let got = match sum {
            Some(s) => self.0.land_summed(&grant.0, i, &desc.desc, sum_from(&s)?),
            None => self.0.land(&grant.0, i, &desc.desc),
        };
        got.map_err(py_err)
    }

    /// Takes descriptors `descs` (indices) of `grant`, a pending grant of this agent's, back: each
    /// armed one is unarmed again. Returns once no read reads the memory they were armed with and
    /// the agent keeps nothing of it; a read that has begun one is cut off.
    fn withdraw(&self, py: Python<'_>, grant: &PyGrant, descs: Vec<usize>) -> PyResult<()> {
        let (agent, grant) = (self.0.clone(), grant.0.clone());
        let got = py.detach(|| runtime().block_on(agent.withdraw(&grant, &descs)));
        got.map_err(py_err)
    }

    /// Ends `grant`: false if it had ended.
    fn revoke(&self, grant: &PyGrant) -> bool {
        self.0.revoke(&grant.0)
    }

    /// Plans a request from `src` to `dst`, each a `DescList`, a `Remote` or a `Remotes`, or of
    /// `src` a `Copies`, with each post's deadline `deadline_s` from the post; `verify` is "sums",
    /// "none", or "deferred" (no sum is compared: the report's `sums` hold each destination
    /// descriptor's landed sum and expected one). With `transform` ("zstd"), each source
    /// descriptor's bytes are decoded into the destination descriptor of the same index. A
    /// request that no one backend moves runs through a ring of pinned memory,
    /// `ring` (a pinned `Region`) or the agent's own, in chunks of `chunk_bytes`. Of a read of
    /// copies: `have`, the descriptors (indices) the destination holds already, which are not
    /// read; and `source_stall_s`, how long a source with descriptors in flight may land none
    /// before it is failed.
    #[pyo3(signature = (src, dst, deadline_s = 30.0, verify = "sums", notify = None, chunk_bytes = None, ring = None, have = None, source_stall_s = None, transform = None))]
    #[allow(clippy::too_many_arguments)]
    fn request(
        &self,
        py: Python<'_>,
        src: &Bound<'_, PyAny>,
        dst: &Bound<'_, PyAny>,
        deadline_s: f64,
        verify: &str,
        notify: Option<Vec<u8>>,
        chunk_bytes: Option<u64>,
        ring: Option<&PyRegion>,
        have: Option<Vec<usize>>,
        source_stall_s: Option<f64>,
        transform: Option<&str>,
    ) -> PyResult<PyReq> {
        let mut opts = ReqOpts::new(secs(deadline_s));
        opts.verify = match verify {
            "sums" => Verify::Sums,
            "none" => Verify::None,
            "deferred" => Verify::Deferred,
            v => {
                return Err(PyValueError::new_err(format!(
                    "verify is sums, none or deferred, not {v:?}"
                )))
            }
        };
        opts.transform = match transform {
            None => None,
            Some("zstd") => Some(Arc::new(crate::transform::Zstd)),
            Some(t) => {
                return Err(PyValueError::new_err(format!(
                    "transform is zstd, not {t:?}"
                )))
            }
        };
        opts.notify = notify;
        opts.chunk_bytes = chunk_bytes;
        opts.ring = ring.map(|r| r.0.id());
        opts.have = have.unwrap_or_default();
        opts.source_stall = source_stall_s.map(secs);
        let (src, dst, agent) = (side(src)?, side(dst)?, self.0.clone());
        // Released: planning may make a ring, whose registration tells every backend of it.
        let req = py.detach(|| agent.request(src, dst, opts));
        req.map(PyReq).map_err(py_err)
    }

    fn notifications(&self) -> PyNotifications {
        PyNotifications(self.0.notifications())
    }
}

/// A request side from Python.
fn side(obj: &Bound<'_, PyAny>) -> PyResult<Side> {
    if let Ok(d) = obj.cast::<PyDescList>() {
        return Ok(Side::Local(d.get().list.clone()));
    }
    if let Ok(r) = obj.cast::<PyRemote>() {
        let r = r.get();
        return Ok(Side::Remote(r.peer.clone(), r.grant.clone()));
    }
    if let Ok(r) = obj.cast::<PyRemotes>() {
        return Ok(Side::Remotes(r.get().0.clone()));
    }
    if let Ok(c) = obj.cast::<PyCopies>() {
        return Ok(Side::Copies(c.get().0.clone()));
    }
    Err(PyTypeError::new_err(
        "a request's side is a DescList, a Remote, a Remotes or a Copies",
    ))
}

/// A descriptor's length and sum from Python: `(nbytes, crc32c=None, device_sum=None)`.
/// The NUMA node `nodes` maps `device` to, if it maps it to one.
fn node_in(nodes: Option<&Bound<'_, PyAny>>, device: Bound<'_, PyAny>) -> PyResult<Option<u32>> {
    match nodes {
        Some(m) => m.call_method1("get", (device,))?.extract(),
        None => Ok(None),
    }
}

/// A jax device's `id`, the agent's id of the device (`RegionInfo::device`).
fn device_id(device: &Bound<'_, PyAny>) -> PyResult<u32> {
    device.getattr("id")?.extract()
}

fn sized(size: &Bound<'_, PyAny>) -> PyResult<(u64, Option<Sum>)> {
    let whole = size.extract::<(u64, Option<u32>, Option<(u32, u32)>)>();
    let (nbytes, crc32c, device_sum) = if let Ok(whole) = whole {
        whole
    } else if let Ok((nbytes, crc32c)) = size.extract::<(u64, Option<u32>)>() {
        (nbytes, crc32c, None)
    } else {
        (size.extract::<(u64,)>()?.0, None, None)
    };
    Ok((nbytes, sum_of(crc32c, device_sum)?))
}

#[pyclass(module = "tpu_xfer._native", name = "Region", frozen)]
struct PyRegion(Region);

#[pymethods]
impl PyRegion {
    #[getter]
    fn id(&self) -> u64 {
        self.0.id().0
    }

    #[getter]
    fn nbytes(&self) -> u64 {
        self.0.len()
    }

    #[getter]
    fn kind(&self) -> &'static str {
        self.0.kind().name()
    }

    /// The address of a host region's first byte; 0 for a file, an object or device memory.
    #[getter]
    fn address(&self) -> usize {
        self.0.mem().addr
    }

    /// The Python object the region keeps, if it keeps one: a device region's `DeviceBuffer`.
    #[getter]
    fn owner(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        let owner = self.0.mem().owner.downcast_ref::<PyOwner>()?;
        owner.0.as_ref().map(|o| o.clone_ref(py))
    }

    /// The node most of the region's resident pages are on, read back now; of device memory, its
    /// device's node, if known.
    fn numa_node(&self) -> Option<u32> {
        self.0.numa_node()
    }

    /// `count` blocks of `nbytes` at `offset + i * stride`, with no sum: a block has none of its
    /// own. One block is the plain descriptor `desc` gives.
    fn desc_strided(&self, offset: u64, nbytes: u64, stride: u64, count: u64) -> PyDesc {
        PyDesc {
            desc: self.0.desc_strided(offset, nbytes, stride, count),
            region: self.0.clone(),
        }
    }

    /// `nbytes` at `offset`, with its CRC-32C or its device checksum (two uint32 lanes) if given.
    #[pyo3(signature = (offset, nbytes, crc32c = None, device_sum = None))]
    fn desc(
        &self,
        offset: u64,
        nbytes: u64,
        crc32c: Option<u32>,
        device_sum: Option<(u32, u32)>,
    ) -> PyResult<PyDesc> {
        let desc = Desc {
            sum: sum_of(crc32c, device_sum)?,
            ..self.0.desc(offset, nbytes)
        };
        Ok(PyDesc {
            desc,
            region: self.0.clone(),
        })
    }

    /// `nbytes` (default: to the region's end) at `offset`, in descriptors of `chunk_bytes`
    /// (default: one), none crossing a pinned piece.
    #[pyo3(signature = (offset = 0, nbytes = None, chunk_bytes = None))]
    fn descs(
        &self,
        offset: u64,
        nbytes: Option<u64>,
        chunk_bytes: Option<u64>,
    ) -> PyResult<PyDescList> {
        let len = self.0.len();
        let end = nbytes.map_or(Some(len), |n| offset.checked_add(n));
        let end = end
            .filter(|&e| offset <= e && e <= len)
            .ok_or_else(|| exc::Invalid::new_err(format!("{offset}+{nbytes:?} of {len} bytes")))?;
        let chunk = chunk_bytes.unwrap_or(u64::MAX);
        if chunk == 0 {
            return Err(exc::Invalid::new_err("chunks of no bytes"));
        }
        let piece = self.0.mem().piece.unwrap_or(u64::MAX);
        let mut out = Vec::new();
        let mut at = offset;
        while at < end {
            let next_piece = (at / piece).saturating_add(1).saturating_mul(piece);
            let to = end.min(at.saturating_add(chunk)).min(next_piece);
            out.push(self.0.desc(at, to - at));
            at = to;
        }
        Ok(PyDescList {
            list: DescList(out),
            regions: vec![self.0.clone()],
        })
    }
}

/// A sum from Python: a CRC-32C as an int, or a device checksum as a tuple of its two lanes.
fn sum_from(obj: &Bound<'_, PyAny>) -> PyResult<Sum> {
    if let Ok(crc) = obj.extract::<u32>() {
        return Ok(Sum::Crc32c(crc));
    }
    let (a, b): (u32, u32) = obj.extract()?;
    Ok(Sum::Device([a, b]))
}

/// A sum to Python, as [`sum_from`] takes one.
fn sum_obj<'py>(py: Python<'py>, sum: Sum) -> PyResult<Bound<'py, PyAny>> {
    match sum {
        Sum::Crc32c(c) => c.into_bound_py_any(py),
        Sum::Device([a, b]) => (a, b).into_bound_py_any(py),
    }
}

fn sum_of(crc32c: Option<u32>, device_sum: Option<(u32, u32)>) -> PyResult<Option<Sum>> {
    match (crc32c, device_sum) {
        (Some(_), Some(_)) => Err(exc::Invalid::new_err("a descriptor has one sum")),
        (Some(c), None) => Ok(Some(Sum::Crc32c(c))),
        (None, Some((a, b))) => Ok(Some(Sum::Device([a, b]))),
        (None, None) => Ok(None),
    }
}

/// `count` blocks of `block_nbytes` at `offset + i * stride` of a region, which it keeps
/// registered (a plain descriptor is one block), and the sum of a plain descriptor's bytes if
/// known.
#[pyclass(module = "tpu_xfer._native", name = "Desc", frozen)]
struct PyDesc {
    desc: Desc,
    region: Region,
}

#[pymethods]
impl PyDesc {
    #[getter]
    fn region(&self) -> u64 {
        self.desc.region.0
    }

    #[getter]
    fn offset(&self) -> u64 {
        self.desc.offset
    }

    /// The bytes of every block.
    #[getter]
    fn nbytes(&self) -> u64 {
        self.desc.nbytes()
    }

    #[getter]
    fn block_nbytes(&self) -> u64 {
        self.desc.len
    }

    #[getter]
    fn count(&self) -> u64 {
        self.desc.count
    }

    #[getter]
    fn stride(&self) -> u64 {
        self.desc.stride
    }

    #[getter]
    fn crc32c(&self) -> Option<u32> {
        match self.desc.sum {
            Some(Sum::Crc32c(c)) => Some(c),
            _ => None,
        }
    }

    #[getter]
    fn device_sum(&self) -> Option<(u32, u32)> {
        match self.desc.sum {
            Some(Sum::Device([a, b])) => Some((a, b)),
            _ => None,
        }
    }

    /// The descriptor with `crc32c` or `device_sum` as its sum, in place of any it had.
    #[pyo3(signature = (crc32c = None, device_sum = None))]
    fn with_sum(&self, crc32c: Option<u32>, device_sum: Option<(u32, u32)>) -> PyResult<Self> {
        if self.desc.count > 1 {
            return Err(exc::Invalid::new_err("a strided descriptor has no sum"));
        }
        let desc = Desc {
            sum: sum_of(crc32c, device_sum)?,
            ..self.desc
        };
        Ok(Self {
            desc,
            region: self.region.clone(),
        })
    }

    fn __repr__(&self) -> String {
        let Desc {
            region,
            offset,
            len,
            sum,
            count,
            stride,
        } = self.desc;
        format!(
            "Desc(region={}, offset={offset}, nbytes={len}, count={count}, stride={stride}, \
             sum={sum:?})",
            region.0
        )
    }
}

/// Descriptors of one kind of memory, in order, which keep their regions registered.
#[pyclass(module = "tpu_xfer._native", name = "DescList", frozen)]
struct PyDescList {
    list: DescList,
    regions: Vec<Region>,
}

/// `regions` without a region a region before it is.
fn distinct(regions: impl IntoIterator<Item = Region>) -> Vec<Region> {
    let mut seen = HashSet::new();
    regions
        .into_iter()
        .filter(|r| seen.insert(r.id()))
        .collect()
}

#[pymethods]
impl PyDescList {
    #[new]
    fn new(descs: Vec<PyRef<'_, PyDesc>>) -> Self {
        Self {
            list: DescList(descs.iter().map(|d| d.desc).collect()),
            regions: distinct(descs.iter().map(|d| d.region.clone())),
        }
    }

    fn __len__(&self) -> usize {
        self.list.0.len()
    }

    fn __getitem__(&self, i: isize) -> PyResult<PyDesc> {
        let n = self.list.0.len() as isize;
        let at = if i < 0 { i + n } else { i };
        if !(0..n).contains(&at) {
            return Err(pyo3::exceptions::PyIndexError::new_err(i));
        }
        let desc = self.list.0[at as usize];
        let region = (self.regions.iter())
            .find(|r| r.id() == desc.region)
            .expect("a list keeps each of its descriptors' regions")
            .clone();
        Ok(PyDesc { desc, region })
    }

    fn __add__(&self, other: &PyDescList) -> Self {
        Self {
            list: DescList([&self.list.0[..], &other.list.0[..]].concat()),
            regions: distinct(self.regions.iter().chain(&other.regions).cloned()),
        }
    }

    /// The bytes of every block.
    #[getter]
    fn nbytes(&self) -> u64 {
        self.list.nbytes()
    }

    /// The blocks of every descriptor: the count by which a descriptor of a grant made from the
    /// list, and one in a report, is numbered.
    #[getter]
    fn nblocks(&self) -> usize {
        self.list.nblocks()
    }
}

/// Another agent, by its `local_meta`.
#[pyclass(module = "tpu_xfer._native", name = "Peer", frozen)]
struct PyPeer(Peer);

#[pymethods]
impl PyPeer {
    #[getter]
    fn name(&self) -> String {
        self.0.name().to_string()
    }
}

/// Leave for one peer to read (or write) a descriptor list of the agent that gave it.
#[pyclass(module = "tpu_xfer._native", name = "Grant", frozen)]
struct PyGrant(Grant);

#[pymethods]
impl PyGrant {
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &serde_json::to_vec(&self.0).expect("a grant encodes"))
    }

    /// The grant whose `to_bytes` is `b`; refuses a grant of another wire version.
    #[staticmethod]
    fn from_bytes(b: &[u8]) -> PyResult<Self> {
        let grant: Grant = serde_json::from_slice(b)
            .map_err(|e| exc::Invalid::new_err(format!("a grant's bytes: {e}")))?;
        crate::check_wire(grant.wire, &grant.agent).map_err(py_err)?;
        Ok(Self(grant))
    }

    /// The bytes of the grant's descriptors.
    #[getter]
    fn nbytes(&self) -> u64 {
        self.0.bytes()
    }
}

/// A request side: a peer's grant.
#[pyclass(module = "tpu_xfer._native", name = "Remote", frozen)]
struct PyRemote {
    peer: Peer,
    grant: Grant,
}

#[pymethods]
impl PyRemote {
    #[new]
    fn new(peer: &PyPeer, grant: &PyGrant) -> Self {
        Self {
            peer: peer.0.clone(),
            grant: grant.0.clone(),
        }
    }
}

/// A request side: the grants of several peers, their descriptors in order one source list.
#[pyclass(module = "tpu_xfer._native", name = "Remotes", frozen)]
struct PyRemotes(Vec<(Peer, Grant)>);

#[pymethods]
impl PyRemotes {
    #[new]
    fn new(parts: Vec<(PyRef<'_, PyPeer>, PyRef<'_, PyGrant>)>) -> Self {
        Self(
            parts
                .iter()
                .map(|(p, g)| (p.0.clone(), g.0.clone()))
                .collect(),
        )
    }
}

/// A request side: copies of one descriptor list, each a list of `(peer, grant)` parts, the grants
/// of peers whose descriptors in order are the copy's, or one `(peer, grant)` pair, a copy of one
/// part; each descriptor read whole from the part that holds it within one copy, over tcp or, of
/// a peer of this process, in process.
#[pyclass(module = "tpu_xfer._native", name = "Copies", frozen)]
struct PyCopies(Vec<Vec<(Peer, Grant)>>);

#[pymethods]
impl PyCopies {
    #[new]
    fn new(sources: Vec<Bound<'_, PyAny>>) -> PyResult<Self> {
        let mut copies = Vec::with_capacity(sources.len());
        for c in &sources {
            let parts: Vec<(PyRef<'_, PyPeer>, PyRef<'_, PyGrant>)> = match c.extract() {
                Ok(pair) => vec![pair],
                Err(_) => c.extract()?,
            };
            copies.push(
                parts
                    .iter()
                    .map(|(p, g)| (p.0.clone(), g.0.clone()))
                    .collect(),
            );
        }
        Ok(Self(copies))
    }
}

/// A planned request, posted any number of times, one post at a time.
#[pyclass(module = "tpu_xfer._native", name = "Req", frozen)]
struct PyReq(crate::Req);

#[pymethods]
impl PyReq {
    /// Starts the request; raises Busy if the request has a post in flight or the agent admits
    /// no more.
    fn post(&self) -> PyResult<PyPosted> {
        self.0.post().map(PyPosted).map_err(py_err)
    }
}

fn report_dict<'py>(py: Python<'py>, r: &crate::Report) -> PyResult<Bound<'py, PyDict>> {
    let nics = PyList::empty(py);
    for n in &r.nics {
        let d = PyDict::new(py);
        d.set_item("nic", &n.nic)?;
        d.set_item("bytes", n.bytes)?;
        d.set_item("rate", n.rate)?;
        nics.append(d)?;
    }
    let d = PyDict::new(py);
    d.set_item("bytes", r.bytes)?;
    d.set_item("seconds", r.seconds)?;
    d.set_item("nics", nics)?;
    d.set_item("sources", sources_list(py, &r.sources)?)?;
    d.set_item("corrupt", corrupt_list(py, &r.corrupt)?)?;
    let hops = PyList::empty(py);
    for h in &r.hops {
        let hop = PyDict::new(py);
        hop.set_item("backend", &h.backend)?;
        hop.set_item("batches", h.batches)?;
        hop.set_item("bytes", h.bytes)?;
        hop.set_item("seconds", h.seconds)?;
        hops.append(hop)?;
    }
    d.set_item("hops", hops)?;
    d.set_item("ring_wait_s", r.ring_wait_s)?;
    let armed = PyList::empty(py);
    for s in &r.armed_sums {
        match s {
            Some(s) => armed.append(sum_obj(py, *s)?)?,
            None => armed.append(py.None())?,
        }
    }
    d.set_item("armed_sums", armed)?;
    d.set_item("source_bytes", r.source_bytes)?;
    d.set_item("retries", r.retries)?;
    d.set_item("retried_stripes", r.retried_stripes)?;
    d.set_item("retried_bytes", r.retried_bytes)?;
    let sums = PyList::empty(py);
    for s in &r.sums {
        let sum = PyDict::new(py);
        sum.set_item("desc", s.desc)?;
        sum.set_item("got", sum_obj(py, s.got)?)?;
        match s.expected {
            Some(e) => sum.set_item("expected", sum_obj(py, e)?)?,
            None => sum.set_item("expected", py.None())?,
        }
        sums.append(sum)?;
    }
    d.set_item("sums", sums)?;
    Ok(d)
}

/// What a read of copies read from each source, each `{"peer", "descs", "bytes", "failed"}`.
fn sources_list<'py>(py: Python<'py>, sources: &[SourceReport]) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for s in sources {
        let d = PyDict::new(py);
        d.set_item("peer", &s.peer)?;
        d.set_item("descs", s.descs)?;
        d.set_item("bytes", s.bytes)?;
        d.set_item("failed", s.failed.as_deref())?;
        out.append(d)?;
    }
    Ok(out)
}

/// Each corrupt descriptor of a read of copies, `{"source", "desc", "expected", "got"}`, each
/// sum a CRC-32C as an int or a device checksum as a tuple of its two lanes.
fn corrupt_list<'py>(py: Python<'py>, corrupt: &[Corrupt]) -> PyResult<Bound<'py, PyList>> {
    let sum = |s: Sum| sum_obj(py, s);
    let out = PyList::empty(py);
    for c in corrupt {
        let d = PyDict::new(py);
        d.set_item("source", &c.source)?;
        d.set_item("desc", c.desc)?;
        d.set_item("expected", sum(c.expected)?)?;
        d.set_item("got", sum(c.got)?)?;
        out.append(d)?;
    }
    Ok(out)
}

#[pyclass(module = "tpu_xfer._native", name = "Posted", frozen)]
struct PyPosted(Posted);

#[pymethods]
impl PyPosted {
    /// `{"state": "in_progress", "descs_done", "bytes_done"}`, `{"state": "done", "bytes",
    /// "seconds", "nics"}` or `{"state": "failed", "error"}`, the error an exception.
    fn status<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        match self.0.status() {
            Status::InProgress {
                descs_done,
                bytes_done,
            } => {
                let d = PyDict::new(py);
                d.set_item("state", "in_progress")?;
                d.set_item("descs_done", descs_done)?;
                d.set_item("bytes_done", bytes_done)?;
                Ok(d)
            }
            Status::Done(r) => {
                let d = report_dict(py, &r)?;
                d.set_item("state", "done")?;
                Ok(d)
            }
            Status::Failed(e) => {
                let d = PyDict::new(py);
                d.set_item("state", "failed")?;
                d.set_item("error", py_err(e).into_value(py))?;
                Ok(d)
            }
        }
    }

    /// The request's report (`{"bytes", "seconds", "nics", "sources", "corrupt", "hops",
    /// "ring_wait_s", "armed_sums", "source_bytes", "retries", "retried_stripes", "retried_bytes",
    /// "sums"}`, its nics those of `Agent.stats`, each
    /// `{"nic", "bytes", "rate"}` of the bytes it received over tcp; of a read of copies, what it read from each
    /// source and each corrupt descriptor, as `copies` gives them, else empty; each backend its
    /// batches ran on in this process, `{"backend", "batches", "bytes", "seconds"}`, the seconds
    /// summed over the batches; the seconds its chunks waited for a ring slot, summed; and of a
    /// read of peers' grants over tcp, per source descriptor the sum its arm was made with, as
    /// `copies` gives one, or None; the bytes read from the source, the destination's but for a
    /// request with a transform; and of a request with `verify="deferred"`, per destination
    /// descriptor `{"desc", "got", "expected"}`, the sum it landed with and the one it was
    /// expected to have or None; of a read over tcp, the times a stripe was asked for again after
    /// its stream failed, how many stripes were, and the bytes of the failed attempts) once every
    /// byte has landed and checked, waiting at most
    /// `timeout_s` if given (TimeoutError past it); raises the request's error.
    #[pyo3(signature = (timeout_s = None))]
    fn wait<'py>(&self, py: Python<'py>, timeout_s: Option<f64>) -> PyResult<Bound<'py, PyDict>> {
        let posted = self.0.clone();
        let got = py.detach(|| {
            runtime().block_on(async {
                match timeout_s {
                    Some(t) => tokio::time::timeout(secs(t), posted.done()).await.ok(),
                    None => Some(posted.done().await),
                }
            })
        });
        match got {
            Some(r) => report_dict(py, &r.map_err(py_err)?),
            None => Err(PyTimeoutError::new_err(format!(
                "the request did not end within {timeout_s:?} s"
            ))),
        }
    }

    fn cancel(&self) {
        self.0.cancel();
    }

    /// Of a read of copies, how far it has got, during the post and after it ends:
    /// `{"landed": [bool per descriptor], "from": [source index or None per descriptor],
    /// "armed_sums": [the sum each landed descriptor's source armed it with, or None],
    /// "landed_crcs": [the CRC-32C of each landed descriptor's bytes as they landed, or None],
    /// "sources": [{"peer", "descs", "bytes", "failed"}], "corrupt": [{"source", "desc",
    /// "expected", "got"}]}`; None of another request.
    fn copies<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.0.copies().map(|st| copies_dict(py, st)).transpose()
    }

    /// Of a read of copies, a watch of how far it has got (`CopiesWatch`); None of another
    /// request.
    fn copies_watch(&self) -> Option<PyCopiesWatch> {
        (self.0.copies_watch()).map(|watch| {
            PyCopiesWatch(Mutex::new(WatchCursor {
                watch,
                given: Vec::new(),
                corrupt: 0,
            }))
        })
    }

    /// Of a read of copies, fails its source `source` (its index in the request's order) for
    /// `why` at once, as a source that stalls is failed: its reads in flight are stopped and its
    /// descriptors read from the others (`Posted::fail_source`). Invalid of another request, or
    /// of a source it does not have.
    fn fail_source(&self, source: usize, why: &str) -> PyResult<()> {
        self.0.fail_source(source, why).map_err(py_err)
    }
}

/// The state of a read of copies as `Posted.copies` gives it.
fn copies_dict(py: Python<'_>, st: CopiesState) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("landed", st.landed)?;
    d.set_item("from", st.from)?;
    let sums = PyList::empty(py);
    for s in st.armed_sums {
        match s {
            Some(s) => sums.append(sum_obj(py, s)?)?,
            None => sums.append(py.None())?,
        }
    }
    d.set_item("armed_sums", sums)?;
    d.set_item("landed_crcs", st.landed_crcs)?;
    d.set_item("sources", sources_list(py, &st.sources)?)?;
    d.set_item("corrupt", corrupt_list(py, &st.corrupt)?)?;
    Ok(d)
}

/// The state of a post of a read of copies as it changes, for a relay to arm its children's
/// grant as each descriptor lands.
#[pyclass(module = "tpu_xfer._native", name = "CopiesWatch", frozen)]
struct PyCopiesWatch(Mutex<WatchCursor>);

/// A watch of a read of copies, and what its `changes` have given so far: per descriptor whether
/// it was given as landed (empty before the first call), and the corrupt descriptors given.
struct WatchCursor {
    watch: CopiesWatch,
    given: Vec<bool>,
    corrupt: usize,
}

/// A descriptor landed since a watch's last `changes`: its index, the source it landed from, the
/// sum that source armed it with and the CRC-32C of its bytes as landed.
type Landed = (usize, Option<usize>, Option<Sum>, Option<u32>);

#[pymethods]
impl PyCopiesWatch {
    /// The state now, as `Posted.copies` gives it, which a later `changed` waits for a change
    /// of.
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.0.lock().unwrap().watch.state();
        copies_dict(py, st)
    }

    /// What has changed since the last `changes`, as `state` would give it, which a later
    /// `changed` waits for a change of: `{"landed": [(desc, from, armed_sum, landed_crc), ...],
    /// "sources": [...], "corrupt": [...]}`, the descriptors landed since in descriptor order
    /// (the first call's include those held from the start), the sources' reports now, and the
    /// descriptors found corrupt since. The state is read and compared with the GIL released,
    /// so the GIL is held only to build what changed.
    fn changes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (landed, sources, corrupt) = py.detach(|| {
            let mut c = self.0.lock().unwrap();
            let st = c.watch.state();
            if c.given.is_empty() {
                c.given = vec![false; st.landed.len()];
            }
            let mut landed: Vec<Landed> = Vec::new();
            for (i, &now) in st.landed.iter().enumerate() {
                if now && !c.given[i] {
                    c.given[i] = true;
                    landed.push((i, st.from[i], st.armed_sums[i], st.landed_crcs[i]));
                }
            }
            let corrupt = st.corrupt[c.corrupt..].to_vec();
            c.corrupt = st.corrupt.len();
            (landed, st.sources, corrupt)
        });
        let out = PyList::empty(py);
        for (i, from, armed, crc) in landed {
            let armed = match armed {
                Some(s) => sum_obj(py, s)?,
                None => py.None().into_bound(py),
            };
            out.append((i, from, armed, crc))?;
        }
        let d = PyDict::new(py);
        d.set_item("landed", out)?;
        d.set_item("sources", sources_list(py, &sources)?)?;
        d.set_item("corrupt", corrupt_list(py, &corrupt)?)?;
        Ok(d)
    }

    /// Waits, with the GIL released, until the state has changed since `state` or `changes`
    /// last read it (or since the post): True; False once the read has ended and every change
    /// has been read; None if `timeout_s`, if given, passes first.
    #[pyo3(signature = (timeout_s = None))]
    fn changed(&self, py: Python<'_>, timeout_s: Option<f64>) -> Option<bool> {
        py.detach(|| {
            let mut c = self.0.lock().unwrap();
            runtime().block_on(async {
                match timeout_s {
                    Some(t) => tokio::time::timeout(secs(t), c.watch.changed()).await.ok(),
                    None => Some(c.watch.changed().await),
                }
            })
        })
    }
}

type PyNotif<'py> = (String, Bound<'py, PyBytes>, Vec<usize>);

#[pyclass(module = "tpu_xfer._native", name = "Notifications", frozen)]
struct PyNotifications(Notifications);

#[pymethods]
impl PyNotifications {
    /// The next notification, `(peer, bytes, verified)`, if one has arrived: of a write into a
    /// write grant, `verified` lists the indices of the grant's descriptors whose landed bytes
    /// matched their sums, else it is empty.
    fn try_recv<'py>(&self, py: Python<'py>) -> Option<PyNotif<'py>> {
        let n = self.0.try_recv()?;
        Some((n.peer, PyBytes::new(py, &n.bytes), n.verified))
    }

    /// [`Self::try_recv`], waiting for at most `timeout_s` if given; None if none arrives by
    /// then.
    #[pyo3(signature = (timeout_s = None))]
    fn recv<'py>(&self, py: Python<'py>, timeout_s: Option<f64>) -> Option<PyNotif<'py>> {
        let notifs = self.0.clone();
        let n = py.detach(|| {
            runtime().block_on(async {
                match timeout_s {
                    Some(t) => tokio::time::timeout(secs(t), notifs.recv()).await.ok(),
                    None => Some(notifs.recv().await),
                }
            })
        })?;
        Some((n.peer, PyBytes::new(py, &n.bytes), n.verified))
    }
}

/// One side of a move, as a Python backend sees it.
#[pyclass(module = "tpu_xfer._native", name = "Span", frozen)]
struct PySpan {
    kind: &'static str,
    region: u64,
    offset: u64,
    nbytes: u64,
    address: usize,
    owner: Option<Py<PyAny>>,
}

#[pymethods]
impl PySpan {
    #[getter]
    fn kind(&self) -> &'static str {
        self.kind
    }

    #[getter]
    fn region(&self) -> u64 {
        self.region
    }

    #[getter]
    fn offset(&self) -> u64 {
        self.offset
    }

    #[getter]
    fn nbytes(&self) -> u64 {
        self.nbytes
    }

    /// The address of the span's first byte, in host memory; 0 otherwise.
    #[getter]
    fn address(&self) -> usize {
        self.address
    }

    /// The Python object that keeps the span's region, if one does.
    #[getter]
    fn owner(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.owner.as_ref().map(|o| o.clone_ref(py))
    }
}

impl PySpan {
    fn of(py: Python<'_>, s: &Span) -> Self {
        let host = s.kind().is_host();
        Self {
            kind: s.kind().name(),
            region: s.region(),
            offset: s.offset(),
            nbytes: s.len(),
            address: if host { s.ptr() as usize } else { 0 },
            owner: owner_of(py, s),
        }
    }
}

/// The source of a move that reads a peer's lend, as a Python backend sees it: `nbytes` bytes
/// from `offset` of the lend of `uuid` by the peer's backend at `address`, under `token`.
#[pyclass(module = "tpu_xfer._native", name = "RemoteSpan", frozen)]
struct PyRemoteSpan {
    #[pyo3(get)]
    address: String,
    #[pyo3(get)]
    uuid: u64,
    #[pyo3(get)]
    token: Vec<u8>,
    #[pyo3(get)]
    offset: u64,
    #[pyo3(get)]
    nbytes: u64,
}

#[pymethods]
impl PyRemoteSpan {
    #[getter]
    fn kind(&self) -> &'static str {
        "remote"
    }
}

/// A batch of moves, as a Python backend sees it: `moves`, `(src, dst)` spans of the same length.
#[pyclass(module = "tpu_xfer._native", name = "Batch", frozen)]
struct PyBatch {
    #[pyo3(get)]
    id: u64,
    /// Each move's source, a `Span` or of a read of a peer's lend a `RemoteSpan`, and its
    /// destination.
    moves: Vec<(Py<PyAny>, Py<PySpan>)>,
    /// Seconds from the post to the batch's deadline.
    #[pyo3(get)]
    timeout_s: f64,
    /// Whether the agent compares none of the batch's sums: the backend lands bytes it would
    /// check before landing them, and reports their sums, with `armed_sum`.
    #[pyo3(get)]
    deferred: bool,
}

#[pymethods]
impl PyBatch {
    #[getter]
    fn moves(&self, py: Python<'_>) -> Vec<(Py<PyAny>, Py<PySpan>)> {
        (self.moves.iter())
            .map(|(a, b)| (a.clone_ref(py), b.clone_ref(py)))
            .collect()
    }
}

/// A source descriptor whose bytes landed with another device checksum than their source's, as a
/// Python backend reports it: `(desc, expected, got)`, each checksum two lanes.
type Corruption = (usize, (u32, u32), (u32, u32));

/// How a Python backend tells the agent of its batch's moves as they land, and of its end.
#[pyclass(module = "tpu_xfer._native", name = "Completion", frozen)]
struct PyCompletion {
    backend: String,
    /// Until the batch ends, its completion, and its count among the backend's batches.
    done: Mutex<Option<(Completion, BatchHeld)>>,
}

impl PyCompletion {
    fn with<T>(&self, f: impl FnOnce(&Completion) -> T) -> PyResult<T> {
        let done = self.done.lock().unwrap();
        let (c, _) = done
            .as_ref()
            .ok_or_else(|| exc::Invalid::new_err("the batch has ended"))?;
        Ok(f(c))
    }

    fn end(&self, result: Result<(), crate::Error>) -> bool {
        let Some((done, _held)) = self.done.lock().unwrap().take() else {
            return false;
        };
        done.done(result);
        true
    }
}

#[pymethods]
impl PyCompletion {
    /// Counts a move of `nbytes` landed.
    fn landed(&self, nbytes: u64) -> PyResult<()> {
        self.with(|c| c.landed(nbytes))
    }

    /// Reports the CRC-32C of move `index`'s bytes, taken as they moved.
    fn summed(&self, index: usize, crc32c: u32) -> PyResult<()> {
        self.with(|c| c.summed(index, crc32c))
    }

    /// Reports the device checksum of move `index`'s bytes where they landed in device memory,
    /// as uint32 words at their word index in the destination's region.
    fn device_summed(&self, index: usize, lanes: (u32, u32)) -> PyResult<()> {
        self.with(|c| c.device_summed(index, [lanes.0, lanes.1]))
    }

    /// Reports the device checksum move `index`'s source, a peer's lend, was armed with.
    fn armed_sum(&self, index: usize, lanes: (u32, u32)) -> PyResult<()> {
        self.with(|c| c.armed_sum(index, Sum::Device([lanes.0, lanes.1])))
    }

    /// Ends the batch, once nothing of it writes any destination any more: as cancelled if
    /// `cancelled`, as failed with `error` if given, else as failed with an `IntegrityError` if
    /// `integrity` is given, `(desc, expected, got)`: the bytes of the request's source
    /// descriptor `desc` landed with the device checksum `got` where their source's was
    /// `expected`, each two lanes. Raises Invalid if it had ended.
    #[pyo3(signature = (error = None, cancelled = false, integrity = None))]
    fn done(
        &self,
        error: Option<String>,
        cancelled: bool,
        integrity: Option<Corruption>,
    ) -> PyResult<()> {
        let result = match (cancelled, error, integrity) {
            (true, _, _) => Err(crate::Error::Cancelled),
            (false, Some(msg), _) => Err(crate::Error::Backend {
                name: self.backend.clone(),
                msg,
            }),
            (false, None, Some((desc, expected, got))) => Err(crate::Error::Integrity {
                desc,
                expected: Sum::Device([expected.0, expected.1]),
                got: Sum::Device([got.0, got.1]),
            }),
            (false, None, None) => Ok(()),
        };
        if self.end(result) {
            Ok(())
        } else {
            Err(exc::Invalid::new_err("the batch has ended"))
        }
    }
}

enum Call {
    Post(Batch, Completion, BatchHeld),
    Cancel(BatchId),
}

/// The batches a backend holds: posted to it and not ended.
#[derive(Default)]
struct Batches {
    held: Mutex<usize>,
    ended: Condvar,
}

impl Batches {
    /// Waits until no batch is held, or `deadline`: whether none is.
    fn wait_none(&self, deadline: Instant) -> bool {
        let mut held = self.held.lock().unwrap();
        while *held > 0 {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            held = self.ended.wait_timeout(held, left).unwrap().0;
        }
        true
    }
}

/// A batch of [`Batches`], counted until dropped.
struct BatchHeld(Arc<Batches>);

impl BatchHeld {
    fn new(of: &Arc<Batches>) -> Self {
        *of.held.lock().unwrap() += 1;
        Self(of.clone())
    }
}

impl Drop for BatchHeld {
    fn drop(&mut self) {
        *self.0.held.lock().unwrap() -= 1;
        self.0.ended.notify_all();
    }
}

/// The Python backends of the module's agents, which [`shutdown`] closes.
static BACKENDS: Mutex<Vec<Weak<PyBackend>>> = Mutex::new(Vec::new());
/// The name and object of each Python backend dropped before [`shutdown`], which [`shutdown`]
/// closes as it does the backends still held. Nothing is added once [`EXITING`] is set, which
/// [`shutdown`] does with this lock held.
static RETIRED: Mutex<Vec<(String, Py<PyAny>)>> = Mutex::new(Vec::new());

/// A backend written in Python: its batches and cancels go, in order, to a thread of its own that
/// calls the object with the GIL, once per batch.
struct PyBackend {
    name: String,
    pairs: Vec<Pair>,
    /// Where peers' backends of its name read what it lends, if it lends.
    address: Option<String>,
    /// Whether the object has `alloc_pinned`.
    allocates: bool,
    obj: PyOwner,
    /// The calls to the thread; `None` once the backend is closed.
    calls: Mutex<Option<mpsc::Sender<Call>>>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// The regions the object has been told of and not told gone, by id.
    told: Mutex<HashMap<u64, RegionInfo>>,
    batches: Arc<Batches>,
}

/// A backend dropped before [`shutdown`] has no agent or region left to reach it, but its object's
/// own threads run on, and one still in a device runtime's calls when the interpreter finalizes
/// is ended by an unwind of its stack that crashes. The object goes to [`RETIRED`] for
/// [`shutdown`] to close.
impl Drop for PyBackend {
    fn drop(&mut self) {
        let Some(obj) = self.obj.0.take() else { return };
        let mut retired = RETIRED.lock().unwrap();
        if EXITING.load(Ordering::SeqCst) {
            drop(retired);
            drop_attached(obj);
        } else {
            retired.push((self.name.clone(), obj));
        }
    }
}

/// Calls `obj`'s `close()`, if it has one, attached to the interpreter: whether the object's
/// threads have ended, `None` if the module has shut down. A `close()` that returns nothing has
/// ended them.
fn close_object(obj: &Py<PyAny>) -> Option<bool> {
    attached(|py| {
        let closed = obj.bind(py).hasattr("close").and_then(|has| {
            if !has {
                return Ok(true);
            }
            let got = obj.call_method0(py, "close")?;
            Ok(got.extract::<Option<bool>>(py)?.unwrap_or(true))
        });
        closed.unwrap_or_else(|e| {
            e.write_unraisable(py, None);
            true
        })
    })
}

impl PyBackend {
    fn start(
        name: String,
        pairs: Vec<Pair>,
        address: Option<String>,
        allocates: bool,
        obj: Py<PyAny>,
    ) -> PyResult<Self> {
        let (tx, rx) = mpsc::channel();
        let called = Python::attach(|py| obj.clone_ref(py));
        let backend = name.clone();
        let thread = std::thread::Builder::new()
            .name(format!("tpu-xfer-{name}"))
            .spawn(move || serve(&backend, called, rx))
            .map_err(|e| exc::Error::new_err(format!("backend {name}'s thread: {e}")))?;
        Ok(Self {
            name,
            pairs,
            address,
            allocates,
            obj: PyOwner(Some(obj)),
            calls: Mutex::new(Some(tx)),
            thread: Mutex::new(Some(thread)),
            told: Mutex::default(),
            batches: Arc::default(),
        })
    }

    /// Calls the backend object's `method` with region `r`'s info, and the Python object that
    /// keeps the region's memory if `owner` is one, there and then.
    fn tell(&self, method: &str, r: &RegionInfo, owner: Option<&PyOwner>) {
        let obj = self.obj.0.as_ref().expect("held until the backend goes");
        attached(|py| {
            let owner = owner.and_then(|o| o.0.as_ref()).map(|o| o.clone_ref(py));
            let info = info_dict(py, r, owner);
            let told = info.and_then(|info| obj.call_method1(py, method, (info,)));
            if let Err(e) = told {
                e.write_unraisable(py, None);
            }
        });
    }

    /// Readies the backend for the interpreter's exit, after which it calls its object no more:
    /// ends its thread once the calls queued have reached the object, waits until `deadline`
    /// for the batches the object holds to end, calls the object's `close()` if it has one,
    /// and tells the object of every region it holds as gone, unless its `close()` returned
    /// False: its threads may still touch those regions' memory, so they stay registered for the
    /// process's exit. Called detached from the interpreter.
    fn close(&self, deadline: Instant) {
        drop(self.calls.lock().unwrap().take());
        if let Some(thread) = self.thread.lock().unwrap().take() {
            thread.join().expect("a backend's thread does not panic");
        }
        if !self.batches.wait_none(deadline) {
            eprintln!(
                "tpu_xfer: backend {}'s batches had not ended at exit; its regions go regardless",
                self.name
            );
        }
        // The object's own threads end before its regions go and before the interpreter
        // finalizes: the interpreter ends a thread that waits for it then by unwinding the
        // thread's stack, which crashes the process where that stack is in a device runtime's
        // frames, and a thread still moving a region's bytes would touch memory being freed.
        let obj = self.obj.0.as_ref().expect("held until the backend goes");
        if close_object(obj) == Some(false) {
            eprintln!(
                "tpu_xfer: backend {}'s close() left threads running at exit: its regions \
                 stay registered, for the process's exit to free",
                self.name
            );
            return;
        }
        let told = std::mem::take(&mut *self.told.lock().unwrap());
        let mut told: Vec<RegionInfo> = told.into_values().collect();
        told.sort_by_key(|r| r.id);
        for r in &told {
            self.tell("deregister", r, None);
        }
    }

    /// Sends `call` to the thread, unless the backend is closed: `call` is then dropped, and a
    /// batch it holds ends as one dropped unended.
    fn send(&self, call: Call) {
        if let Some(calls) = &*self.calls.lock().unwrap() {
            // A send fails only once the thread is gone, which ends with the process.
            let _ = calls.send(call);
        }
    }
}

fn info_dict<'py>(
    py: Python<'py>,
    r: &RegionInfo,
    owner: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("id", r.id)?;
    d.set_item("kind", r.kind.name())?;
    d.set_item("address", r.addr)?;
    d.set_item("nbytes", r.len)?;
    d.set_item("piece", r.piece)?;
    d.set_item("device", r.device)?;
    d.set_item("owner", owner)?;
    Ok(d)
}

/// Hands `calls` to `obj` until the backend is gone or closed, on a thread Python knows by the
/// thread's name.
fn serve(name: &str, obj: Py<PyAny>, calls: mpsc::Receiver<Call>) {
    attached(|py| {
        let named = (py.import("threading"))
            .and_then(|t| t.call_method0("current_thread"))
            .and_then(|t| t.setattr("name", format!("tpu-xfer-{name}")));
        if let Err(e) = named {
            e.write_unraisable(py, None);
        }
    });
    while let Ok(call) = calls.recv() {
        attached(|py| {
            let called = match call {
                Call::Post(batch, done, held) => post(py, name, &obj, batch, done, held),
                Call::Cancel(id) => obj.call_method1(py, "cancel", (id.0,)).map(drop),
            };
            if let Err(e) = called {
                e.write_unraisable(py, None);
            }
        });
    }
    drop_attached(obj);
}

/// Hands `batch` to `obj`'s `post`; a post that raises ends its batch as failed.
fn post(
    py: Python<'_>,
    name: &str,
    obj: &Py<PyAny>,
    batch: Batch,
    done: Completion,
    held: BatchHeld,
) -> PyResult<()> {
    let completion = Py::new(
        py,
        PyCompletion {
            backend: name.to_string(),
            done: Mutex::new(Some((done, held))),
        },
    )?;
    let timeout_s = (batch.deadline)
        .saturating_duration_since(tokio::time::Instant::now())
        .as_secs_f64();
    let moves = (batch.moves.iter())
        .map(|m| {
            let span = |s: &Span| Py::new(py, PySpan::of(py, s));
            let src = match &m.src {
                Source::Local(s) => span(s)?.into_any(),
                Source::Remote {
                    addr,
                    uuid,
                    token,
                    at,
                    len,
                } => {
                    let remote = PyRemoteSpan {
                        address: addr.clone(),
                        uuid: *uuid,
                        token: token.to_vec(),
                        offset: *at,
                        nbytes: *len,
                    };
                    Py::new(py, remote)?.into_any()
                }
            };
            Ok((src, span(&m.dst)?))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let batch = PyBatch {
        id: batch.id.0,
        moves,
        timeout_s,
        deferred: batch.deferred,
    };
    if let Err(e) = obj.call_method1(py, "post", (batch, completion.clone_ref(py))) {
        completion.get().end(Err(crate::Error::Backend {
            name: name.to_string(),
            msg: format!("its post raised {e}"),
        }));
        return Err(e);
    }
    Ok(())
}

impl Backend for PyBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn pairs(&self) -> &[Pair] {
        &self.pairs
    }

    fn register(&self, r: &RegionInfo, owner: &(dyn Any + Send + Sync)) {
        if self.calls.lock().unwrap().is_none() {
            return;
        }
        self.told.lock().unwrap().insert(r.id, *r);
        self.tell("register", r, owner.downcast_ref::<PyOwner>());
    }

    fn deregister(&self, r: &RegionInfo) {
        let held = self.told.lock().unwrap().remove(&r.id);
        if held.is_some() {
            self.tell("deregister", r, None);
        }
    }

    fn address(&self) -> Option<String> {
        self.address.clone()
    }

    fn allocates(&self) -> bool {
        self.allocates
    }

    fn alloc_pinned(
        &self,
        bytes: u64,
        node: Option<u32>,
        device: u32,
    ) -> Result<(usize, Box<dyn Any + Send + Sync>), crate::Error> {
        let obj = self.obj.0.as_ref().expect("held until the backend goes");
        let got = attached(|py| {
            let got = obj.call_method1(py, "alloc_pinned", (bytes, node, device))?;
            got.extract::<(usize, Py<PyAny>)>(py)
        });
        let failed = |msg: String| crate::Error::Backend {
            name: self.name.clone(),
            msg,
        };
        match got {
            Some(Ok((addr, owner))) => Ok((addr, Box::new(PyOwner(Some(owner))))),
            Some(Err(e)) => Err(failed(format!("its alloc_pinned raised {e}"))),
            None => Err(failed("the interpreter is exiting".into())),
        }
    }

    fn lend(
        &self,
        uuid: u64,
        span: &Span,
        deadline: tokio::time::Instant,
    ) -> Result<(), crate::Error> {
        let obj = self.obj.0.as_ref().expect("held until the backend goes");
        let left = deadline.saturating_duration_since(tokio::time::Instant::now());
        let timeout_s = left.as_secs_f64();
        let lent = attached(|py| {
            let span = Py::new(py, PySpan::of(py, span))?;
            obj.call_method1(py, "lend", (uuid, span, timeout_s))
                .map(drop)
        });
        let failed = |msg: String| crate::Error::Backend {
            name: self.name.clone(),
            msg,
        };
        match lent {
            Some(Ok(())) => Ok(()),
            Some(Err(e)) => Err(failed(format!("its lend raised {e}"))),
            None => Err(failed("the interpreter is exiting".into())),
        }
    }

    fn unlend(&self, uuid: u64) {
        let obj = self.obj.0.as_ref().expect("held until the backend goes");
        attached(|py| {
            if let Err(e) = obj.call_method1(py, "unlend", (uuid,)) {
                e.write_unraisable(py, None);
            }
        });
    }

    fn post(&self, batch: Batch, done: Completion) {
        let held = BatchHeld::new(&self.batches);
        self.send(Call::Post(batch, done, held));
    }

    fn cancel(&self, batch: BatchId) {
        self.send(Call::Cancel(batch));
    }
}

/// The TPU PCI functions of the sysfs tree at `sys_root` ([`crate::topology::Device`]): each one's
/// address and NUMA node (None: it reports none), by address.
#[pyfunction]
#[pyo3(signature = (sys_root = "/sys"))]
fn tpu_functions(sys_root: &str) -> Vec<(String, Option<u32>)> {
    let t = crate::topology::Topology::read_from(Path::new(sys_root), &[]);
    (t.devices().iter())
        .map(|d| (d.pci.clone(), d.node))
        .collect()
}

/// This host's network as the agent sees it: `{"interfaces", "nics", "tcp_streams",
/// "runtime_workers"}`, every interface (`{"name", "kind", "pci", "driver", "speed_mbps", "mtu",
/// "numa_node", "addrs", "rx_queues", "tx_queues"}`, kind one of physical, virtual, veth, bridge
/// and loopback), the names of the data NICs, the streams to each peer an agent's tcp pulls take
/// by default, and the worker threads the agents' runtime starts with by default
/// ([`crate::tcp::workers_for`]).
#[pyfunction]
fn network<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let t = crate::topology::Topology::read();
    let interfaces = PyList::empty(py);
    for n in t.interfaces() {
        let d = PyDict::new(py);
        d.set_item("name", &n.name)?;
        let kind = serde_json::to_value(n.kind).expect("a kind encodes");
        d.set_item("kind", kind.as_str())?;
        d.set_item("pci", &n.pci)?;
        d.set_item("driver", &n.driver)?;
        d.set_item("speed_mbps", n.speed_mbps)?;
        d.set_item("mtu", n.mtu)?;
        d.set_item("numa_node", n.node)?;
        let addrs: Vec<String> = n.addrs.iter().map(ToString::to_string).collect();
        d.set_item("addrs", addrs)?;
        d.set_item("rx_queues", n.rx_queues)?;
        d.set_item("tx_queues", n.tx_queues)?;
        interfaces.append(d)?;
    }
    let nics: Vec<crate::topology::Nic> = t.nics().cloned().collect();
    let d = PyDict::new(py);
    d.set_item("interfaces", interfaces)?;
    let names: Vec<&str> = nics.iter().map(|n| n.name.as_str()).collect();
    d.set_item("nics", names)?;
    let streams = crate::tcp::default_streams(&nics, t.devices().len());
    d.set_item("tcp_streams", streams)?;
    d.set_item("runtime_workers", default_workers(&nics))?;
    Ok(d)
}

/// The NUMA node most of the resident pages of `nbytes` at `address` are on, of up to 64 pages
/// sampled evenly (move_pages); None if none is resident.
#[pyfunction]
fn node_of(address: usize, nbytes: u64) -> Option<u32> {
    crate::topology::node_of(address, nbytes)
}

/// The CPUs each worker thread of an agent of `threads_per_node` workers a node is pinned to, by
/// NUMA node: a physical core each, the node's first cores in order, or, on a node of fewer cores
/// than workers, all the node's CPUs ([`crate::topology::Node::worker_cpus`]). Only CPUs this
/// thread may run on are among them; a node with none runs its workers unpinned.
#[pyfunction]
#[pyo3(signature = (threads_per_node = THREADS_PER_NODE))]
fn worker_cpus(threads_per_node: usize) -> BTreeMap<u32, Vec<Vec<usize>>> {
    let t = crate::topology::Topology::read();
    (t.nodes().iter())
        .map(|n| (n.id, n.worker_cpus(threads_per_node)))
        .collect()
}

/// The CPUs of NUMA node `node`, or of every node, on physical cores that no worker thread of an
/// agent of `threads_per_node` workers a node is pinned to ([`worker_cpus`]), in order: none on a
/// node whose workers are pinned to all its CPUs, or for a node the host lacks. Only CPUs this
/// thread may run on are among them.
#[pyfunction]
#[pyo3(signature = (node = None, threads_per_node = THREADS_PER_NODE))]
fn worker_free_cpus(node: Option<u32>, threads_per_node: usize) -> Vec<usize> {
    let t = crate::topology::Topology::read();
    let mut cpus: Vec<usize> = (t.nodes().iter())
        .filter(|n| node.is_none_or(|id| id == n.id))
        .flat_map(|n| n.worker_free_cpus(threads_per_node))
        .collect();
    cpus.sort_unstable();
    cpus
}

/// Copies `nbytes` at `src` to `dst`, addresses of memory the caller owns that do not overlap, in
/// parts of `part_bytes` one after another, with the GIL released: each part with non-temporal
/// stores if `streaming`, whatever its size, as the `memcpy` backend copies one of
/// `STREAM_BYTES` or more; else with `ptr::copy`, glibc's memmove.
#[pyfunction]
#[pyo3(name = "_copy_parts")]
fn copy_parts(
    py: Python<'_>,
    src: usize,
    dst: usize,
    nbytes: usize,
    part_bytes: usize,
    streaming: bool,
) {
    py.detach(|| {
        for at in (0..nbytes).step_by(part_bytes) {
            let len = part_bytes.min(nbytes - at);
            let (s, d) = ((src + at) as *const u8, (dst + at) as *mut u8);
            // SAFETY: the caller's word that both ranges are its own and apart.
            unsafe {
                if streaming {
                    crate::memcpy::stream(s, d, len);
                } else {
                    std::ptr::copy(s, d, len);
                }
            }
        }
    });
}

/// A Python buffer lent to the pulls of a raw baseline, released attached ([`HeldBuffer`]).
struct LentBuffer(HeldBuffer);

impl AsRef<[u8]> for LentBuffer {
    fn as_ref(&self) -> &[u8] {
        let b = self.0 .0.as_ref().expect("held until dropped");
        // SAFETY: the buffer's bytes, which its exporter keeps in place while it is held, and
        // which its owner does not write while they are lent (`_ChunkServer.arm`).
        unsafe { std::slice::from_raw_parts(b.buf_ptr() as *const u8, b.len_bytes()) }
    }
}

/// A writable Python buffer a raw pull lands in (`_ChunkClient.pull_into`).
struct Landing(PyBuffer<u8>);

impl crate::tcp::Dest for Landing {
    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: `pull_into` checked the buffer writable and C-contiguous; `self` keeps it
        // alive, and its owner does not touch it while the pull runs.
        unsafe { std::slice::from_raw_parts_mut(self.0.buf_ptr() as *mut u8, self.0.len_bytes()) }
    }
}

fn token_of(token: &[u8]) -> PyResult<crate::tcp::Token> {
    (token.try_into()).map_err(|_| PyValueError::new_err("a token is 16 bytes"))
}

fn writable(buffer: &PyBuffer<u8>) -> PyResult<()> {
    if buffer.readonly() || !buffer.is_c_contiguous() {
        return Err(PyValueError::new_err("not a writable C-contiguous buffer"));
    }
    Ok(())
}

/// The chunk transport's server beneath the `tcp` backend, without an agent, on the module's
/// runtime: for raw baselines in benchmarks alone, not an API.
#[pyclass(module = "tpu_xfer._native", name = "_ChunkServer", frozen)]
struct PyChunkServer(crate::tcp::ChunkServer);

#[pymethods]
impl PyChunkServer {
    /// Listens on `bind` (`host:port`, port 0 picks one).
    #[new]
    fn new(py: Python<'_>, bind: &str) -> PyResult<Self> {
        let got = py.detach(|| runtime().block_on(crate::tcp::ChunkServer::start(bind)));
        got.map(Self).map_err(|e| py_err(e.into()))
    }

    /// `host:port`.
    #[getter]
    fn address(&self) -> String {
        self.0.addr.to_string()
    }

    /// Lends `buffer`, a C-contiguous buffer its owner does not write meanwhile, to `uses` pulls
    /// of the whole of it under `uuid` that give the 16-byte `token`, for `timeout_s`.
    #[pyo3(signature = (uuid, token, buffer, timeout_s, uses = 1))]
    fn arm(
        &self,
        uuid: u64,
        token: &[u8],
        buffer: PyBuffer<u8>,
        timeout_s: f64,
        uses: u32,
    ) -> PyResult<()> {
        if !buffer.is_c_contiguous() {
            return Err(PyValueError::new_err("not a C-contiguous buffer"));
        }
        let lent = Arc::new(LentBuffer(HeldBuffer(Some(buffer))));
        let deadline = crate::tcp::after(timeout_s);
        (self.0).arm_uses(uuid, token_of(token)?, lent, deadline, uses);
        Ok(())
    }
}

/// The chunk transport's client beneath the `tcp` backend, `streams` streams of stripes to each
/// server, without an agent, on the module's runtime: for raw baselines in benchmarks alone, not an
/// API.
#[pyclass(module = "tpu_xfer._native", name = "_ChunkClient", frozen)]
struct PyChunkClient(crate::tcp::ChunkClient);

#[pymethods]
impl PyChunkClient {
    #[new]
    fn new(streams: usize) -> PyResult<Self> {
        if streams == 0 {
            return Err(PyValueError::new_err("a chunk client needs a stream"));
        }
        Ok(Self(crate::tcp::ChunkClient::new(streams)))
    }

    /// Opens the streams to the server at `address` (`host:port`) that are not open yet.
    fn connect(&self, py: Python<'_>, address: &str) -> PyResult<()> {
        let client = self.0.clone();
        let got = py.detach(|| runtime().block_on(client.connect(address)));
        got.map_err(|e| py_err(e.into()))
    }

    /// Lands the whole of arm `uuid` of the server at `address`, given its `token`, in `dest`, a
    /// writable C-contiguous buffer of the arm's bytes, within `timeout_s`, with the GIL
    /// released; returns once nothing writes `dest` any more.
    fn pull_into(
        &self,
        py: Python<'_>,
        address: &str,
        uuid: u64,
        token: &[u8],
        dest: PyBuffer<u8>,
        timeout_s: f64,
    ) -> PyResult<()> {
        writable(&dest)?;
        let (client, addr, token) = (self.0.clone(), address.to_string(), token_of(token)?);
        let deadline = crate::tcp::after(timeout_s);
        let landing = Landing(dest);
        let task = runtime().spawn(async move {
            client
                .pull_into(&addr, uuid, token, landing, deadline)
                .await
        });
        let got = py.detach(|| runtime().block_on(task));
        let (landing, got) = got.map_err(|e| exc::Error::new_err(format!("a pull's task: {e}")))?;
        // The buffer is released here, attached.
        drop(landing);
        got.map(drop).map_err(|e| py_err(e.into()))
    }
}

fn seg_err(e: KvStoreError) -> PyErr {
    let msg = e.to_string();
    match e {
        KvStoreError::Invalid(_) => exc::Invalid::new_err(msg),
        KvStoreError::NotFound(_) => exc::NotFound::new_err(msg),
        KvStoreError::Conflict(_) => exc::Conflict::new_err(msg),
        KvStoreError::Integrity { .. } => exc::IntegrityError::new_err(msg),
        KvStoreError::Busy(_) => exc::Busy::new_err(msg),
        KvStoreError::Unavailable(_) => exc::Unavailable::new_err(msg),
        KvStoreError::Denied(_) => exc::Denied::new_err(msg),
    }
}

fn stream_named(name: &str) -> PyResult<Stream> {
    Stream::named(name).ok_or_else(|| exc::Invalid::new_err(format!("no stream {name:?}")))
}

/// A segment's key ([`SegmentKey`]); `stream` is `"blocks"` or `"state"`.
#[pyclass(module = "tpu_xfer._native", name = "SegmentKey", frozen, eq, hash)]
#[derive(PartialEq, Eq, Hash)]
struct PySegmentKey(SegmentKey);

#[pymethods]
impl PySegmentKey {
    #[new]
    fn new(
        run: String,
        weight_version: u64,
        kv_spec: String,
        engine: String,
        host: u32,
        stream: &str,
        seq: u64,
    ) -> PyResult<Self> {
        let key = SegmentKey {
            run,
            weight_version,
            kv_spec,
            engine,
            host,
            stream: stream_named(stream)?,
            seq,
        };
        key.check().map_err(seg_err)?;
        Ok(Self(key))
    }

    #[getter]
    fn run(&self) -> String {
        self.0.run.clone()
    }

    #[getter]
    fn weight_version(&self) -> u64 {
        self.0.weight_version
    }

    #[getter]
    fn kv_spec(&self) -> String {
        self.0.kv_spec.clone()
    }

    #[getter]
    fn engine(&self) -> String {
        self.0.engine.clone()
    }

    #[getter]
    fn host(&self) -> u32 {
        self.0.host
    }

    #[getter]
    fn stream(&self) -> &'static str {
        self.0.stream.name()
    }

    #[getter]
    fn seq(&self) -> u64 {
        self.0.seq
    }

    fn __repr__(&self) -> String {
        format!("SegmentKey({})", self.0)
    }
}

/// The segments of a run whose leading fields are those given ([`SegmentPrefix`]).
#[pyclass(module = "tpu_xfer._native", name = "SegmentPrefix", frozen)]
struct PySegmentPrefix(SegmentPrefix);

#[pymethods]
impl PySegmentPrefix {
    #[new]
    #[pyo3(signature = (
        run, weight_version = None, kv_spec = None, engine = None, host = None, stream = None,
        seq = None
    ))]
    fn new(
        run: String,
        weight_version: Option<u64>,
        kv_spec: Option<String>,
        engine: Option<String>,
        host: Option<u32>,
        stream: Option<&str>,
        seq: Option<u64>,
    ) -> PyResult<Self> {
        let prefix = SegmentPrefix {
            run,
            weight_version,
            kv_spec,
            engine,
            host,
            stream: stream.map(stream_named).transpose()?,
            seq,
        };
        prefix.check().map_err(seg_err)?;
        Ok(Self(prefix))
    }

    /// The prefix of `key` alone.
    #[staticmethod]
    fn of(key: &PySegmentKey) -> Self {
        Self(SegmentPrefix::from(&key.0))
    }

    fn __repr__(&self) -> String {
        format!("SegmentPrefix({:?})", self.0)
    }
}

fn meta_dict(py: Python<'_>, m: SegmentMeta) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("key", PySegmentKey(m.key))?;
    d.set_item("nbytes", m.bytes)?;
    d.set_item("crc32c", m.crc32c)?;
    Ok(d)
}

/// The parts of a put's data: a bytes-like object's bytes, copied; a host `Region`'s, `Desc`'s
/// or `DescList`'s bytes, lent in place ([`Region::lend`]).
fn parts_of(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<Vec<Bytes>> {
    // SAFETY: the bytes a put is lent, which its caller writes none of until it returns
    // (`SegmentStore.put`), by when the put has dropped every part.
    let lend = |r: &Region, offset, len| unsafe { r.lend(offset, len) }.map_err(py_err);
    if let Ok(r) = data.cast::<PyRegion>() {
        let r = &r.get().0;
        return Ok(vec![lend(r, 0, r.len())?]);
    }
    // The lent bytes of the blocks of `desc`, in order, once they are known to be in `region`.
    let blocks = |region: &Region, desc: &Desc| -> PyResult<Vec<Bytes>> {
        desc.check_shape(region.len()).map_err(py_err)?;
        desc.blocks()
            .map(|b| lend(region, b.offset, b.len))
            .collect()
    };
    if let Ok(d) = data.cast::<PyDesc>() {
        let d = d.get();
        return blocks(&d.region, &d.desc);
    }
    if let Ok(l) = data.cast::<PyDescList>() {
        let l = l.get();
        let mut parts = Vec::new();
        for d in &l.list.0 {
            let region = l.regions.iter().find(|r| r.id() == d.region);
            parts.extend(blocks(region.expect("a list keeps its regions"), d)?);
        }
        return Ok(parts);
    }
    let buffer = PyBuffer::<u8>::get(data).map_err(|_| {
        PyTypeError::new_err("a put's data is bytes-like, a Region, a Desc or a DescList")
    })?;
    Ok(vec![Bytes::from(buffer.to_vec(py)?)])
}

/// A store of KV segments ([`KvSegmentStore`]), each call made with the GIL released.
#[pyclass(module = "tpu_xfer._native", name = "SegmentStore", frozen)]
struct PySegmentStore(Arc<dyn KvSegmentStore>);

#[pymethods]
impl PySegmentStore {
    /// Segments in this process's memory.
    #[staticmethod]
    fn local() -> Self {
        Self(Arc::new(LocalSegments::new()))
    }

    /// Segments in memory, at the costs of a slower backend: each request waits `first_byte_s`,
    /// a put its bytes over `write_bytes_per_s` and a get over `read_bytes_per_s`; past
    /// `requests_per_s` requests in a second a request is `Busy`, and a segment past
    /// `max_segment_bytes` is refused. Its caps say it survives `survives` (`"process"`,
    /// `"host"`, `"slice"` or `"region"`).
    #[staticmethod]
    #[pyo3(signature = (
        *, survives = "process", write_bytes_per_s = None, read_bytes_per_s = None,
        first_byte_s = 0.0, max_segment_bytes = u64::MAX, requests_per_s = None
    ))]
    fn fake(
        survives: &str,
        write_bytes_per_s: Option<f64>,
        read_bytes_per_s: Option<f64>,
        first_byte_s: f64,
        max_segment_bytes: u64,
        requests_per_s: Option<u32>,
    ) -> PyResult<Self> {
        let survives = Survives::named(survives)
            .ok_or_else(|| exc::Invalid::new_err(format!("no failure {survives:?}")))?;
        let knobs = FakeKnobs {
            survives,
            write_bytes_per_s,
            read_bytes_per_s,
            first_byte: secs(first_byte_s),
            max_segment_bytes,
            requests_per_s,
        };
        Ok(Self(Arc::new(FakeSegments::new(knobs, |_, _| None))))
    }

    /// Segments as objects under `root`: `gs://bucket/prefix` (credentials from the
    /// environment), or a local directory, which exists.
    #[staticmethod]
    fn objects(root: &str) -> PyResult<Self> {
        let objects = Objects::open(root, &HttpOptions::default(), Arc::default());
        let objects = objects.map_err(|e| seg_err(e.into()))?;
        Ok(Self(Arc::new(GcsSegments::new(objects))))
    }

    /// Writes `data` as segment `key`, create-only: the same bytes again succeed, other bytes
    /// raise `Conflict`. `data` is bytes-like (copied), or a host `Region`, `Desc` or `DescList`
    /// (its descriptors in order), whose bytes go to the store in place: the caller writes none
    /// of them until the put returns.
    fn put(&self, py: Python<'_>, key: &PySegmentKey, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let parts = parts_of(py, data)?;
        let (store, key) = (&self.0, &key.0);
        let put = py.detach(|| runtime().block_on(store.put(key, &parts)));
        drop(parts);
        put.map_err(seg_err)
    }

    /// The segment's bytes, or with `range` (`(start, end)`), those bytes of it, unchecked.
    #[pyo3(signature = (key, range = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &PySegmentKey,
        range: Option<(u64, u64)>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let (store, key) = (&self.0, &key.0);
        let got = py.detach(|| {
            runtime().block_on(async {
                match range {
                    Some((start, end)) => store.get_range(key, start..end).await,
                    None => store.get(key).await,
                }
            })
        });
        Ok(PyBytes::new(py, &got.map_err(seg_err)?))
    }

    /// `{"key", "nbytes", "crc32c"}` of the segment, or `None` if there is none.
    fn head<'py>(
        &self,
        py: Python<'py>,
        key: &PySegmentKey,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let (store, key) = (&self.0, &key.0);
        let got = py.detach(|| runtime().block_on(store.head(key)));
        got.map_err(seg_err)?.map(|m| meta_dict(py, m)).transpose()
    }

    /// The segments under `prefix`, in key order, as `head` gives them (`crc32c` where the
    /// store's list reports it).
    fn list<'py>(
        &self,
        py: Python<'py>,
        prefix: &PySegmentPrefix,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let (store, prefix) = (&self.0, &prefix.0);
        let got = py.detach(|| runtime().block_on(store.list(prefix)));
        (got.map_err(seg_err)?.into_iter())
            .map(|m| meta_dict(py, m))
            .collect()
    }

    /// Deletes every segment under `prefix`; returns the bytes freed.
    fn delete(&self, py: Python<'_>, prefix: &PySegmentPrefix) -> PyResult<u64> {
        let (store, prefix) = (&self.0, &prefix.0);
        let got = py.detach(|| runtime().block_on(store.delete(prefix)));
        got.map_err(seg_err)
    }

    /// What the store survives, its largest segment, and its rates and request limit where it
    /// knows them.
    fn caps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let caps = self.0.caps();
        let d = PyDict::new(py);
        d.set_item("survives", caps.survives.name())?;
        d.set_item("max_segment_bytes", caps.max_segment_bytes)?;
        d.set_item("write_bytes_per_s", caps.write_bytes_per_s)?;
        d.set_item("read_bytes_per_s", caps.read_bytes_per_s)?;
        d.set_item("first_byte_s", caps.first_byte.map(|t| t.as_secs_f64()))?;
        d.set_item("requests_per_s", caps.requests_per_s)?;
        Ok(d)
    }
}

/// Reads the first `len(dest)` bytes of the object at `url` (`gs://bucket/key`, or a path) into
/// `dest`, a writable C-contiguous buffer, in ranged GETs of `range_bytes`, at most `in_flight`
/// at once, each body landed where its range goes with its CRC-32C taken, as the `object`
/// backend's reads land; with the GIL released, on the module's runtime; returns the seconds.
/// The GETs go through the store of `url`'s bucket or directory that the module keeps from call
/// to call, its client and connections reused as an agent's are; with `fresh`, through a store
/// made for the call alone. Without an agent and checking no sum: for raw baselines in
/// benchmarks alone, not an API.
#[pyfunction]
#[pyo3(name = "_get_ranges", signature = (url, dest, range_bytes, in_flight, fresh = false))]
fn get_ranges(
    py: Python<'_>,
    url: &str,
    dest: PyBuffer<u8>,
    range_bytes: u64,
    in_flight: usize,
    fresh: bool,
) -> PyResult<f64> {
    static KEPT: OnceLock<crate::object::Stores> = OnceLock::new();
    writable(&dest)?;
    if range_bytes == 0 || in_flight == 0 {
        return Err(PyValueError::new_err(
            "range_bytes and in_flight are positive",
        ));
    }
    let made = crate::object::Stores::default();
    let stores = if fresh {
        &made
    } else {
        KEPT.get_or_init(crate::object::Stores::default)
    };
    let (objects, key) = stores.object(url).map_err(py_err)?;
    let (ptr, len) = (dest.buf_ptr() as usize, dest.len_bytes() as u64);
    let got = py.detach(|| {
        runtime().block_on(async move {
            let t0 = Instant::now();
            let permits = Arc::new(tokio::sync::Semaphore::new(in_flight));
            let mut reads = tokio::task::JoinSet::new();
            for r in crate::object::ranges(len, range_bytes) {
                let (objects, key, permits) = (objects.clone(), key.clone(), permits.clone());
                reads.spawn(async move {
                    let _permit = permits.acquire_owned().await.expect("never closed");
                    let body = objects.get_range(&key, r.clone()).await;
                    let body = body.map_err(|e| e.to_string())?;
                    let n = (r.end - r.start) as usize;
                    // SAFETY: the range's own bytes of `dest`, which the caller keeps alive and
                    // untouched until every read has ended; ranges are disjoint.
                    let at = unsafe {
                        std::slice::from_raw_parts_mut((ptr + r.start as usize) as *mut u8, n)
                    };
                    let times = crate::object::LandTimes::default();
                    let landed = crate::object::land(body, at, &times).await;
                    landed.map(drop).map_err(|e| format!("{key} {r:?}: {e:?}"))
                });
            }
            // Every read is waited for, whatever fails, before `dest` is given back.
            let mut failed = None;
            while let Some(r) = reads.join_next().await {
                let r = r.map_err(|e| e.to_string()).and_then(|r| r);
                if let Err(e) = r {
                    failed.get_or_insert(e);
                }
            }
            failed.map_or(Ok(t0.elapsed().as_secs_f64()), Err)
        })
    });
    got.map_err(exc::IoError::new_err)
}

/// Writes `src`, a C-contiguous buffer its owner does not write meanwhile, as the object at `url`
/// (`gs://bucket/key`, or a path), as the `object` backend writes one: a multipart upload of
/// `PART_BYTES` parts, several at once; with the GIL released, on the module's runtime; returns
/// the seconds. Without an agent: for raw baselines in benchmarks alone, not an API.
#[pyfunction]
#[pyo3(name = "_put_object")]
fn put_object(py: Python<'_>, url: &str, src: PyBuffer<u8>) -> PyResult<f64> {
    if !src.is_c_contiguous() {
        return Err(PyValueError::new_err("not a C-contiguous buffer"));
    }
    let (objects, key) = crate::object::Stores::default()
        .object(url)
        .map_err(py_err)?;
    let data = Bytes::from_owner(LentBuffer(HeldBuffer(Some(src))));
    let got = py.detach(|| {
        runtime().block_on(async move {
            let t0 = Instant::now();
            let put = objects.put(&key, &[data]).await;
            put.map(|()| t0.elapsed().as_secs_f64())
                .map_err(|e| format!("{key}: {e}"))
        })
    });
    got.map_err(exc::IoError::new_err)
}

/// A server of host regions as the values of keys, read-only, which peers read as
/// `grpc://host:port/key` objects: on the module's runtime, until dropped.
#[pyclass(module = "tpu_xfer._native", name = "GrpcServer", frozen)]
struct PyGrpcServer(crate::object::grpc::GrpcServer);

#[pymethods]
impl PyGrpcServer {
    /// Listens on `listen` (`host:port`, port 0 picks one).
    #[new]
    #[pyo3(signature = (listen = "127.0.0.1:0"))]
    fn new(py: Python<'_>, listen: &str) -> PyResult<Self> {
        let got = py.detach(|| runtime().block_on(crate::object::grpc::GrpcServer::bind(listen)));
        got.map(Self).map_err(py_err)
    }

    /// `host:port`.
    #[getter]
    fn address(&self) -> String {
        self.0.addr().to_string()
    }

    /// Serves `nbytes` (default: to its end) of the host `region` from `offset` as the value of
    /// `key`, in place, replacing any value the key holds; returns the key's new version, which
    /// is its generation. The caller writes none of those bytes until `withdraw` of the key has
    /// returned, or the key is published again and the reads of the earlier value have ended.
    #[pyo3(signature = (key, region, offset = 0, nbytes = None))]
    fn publish(
        &self,
        key: &str,
        region: &PyRegion,
        offset: u64,
        nbytes: Option<u64>,
    ) -> PyResult<u64> {
        let nbytes = nbytes.unwrap_or_else(|| region.0.len().saturating_sub(offset));
        // SAFETY: the caller's word, as the docstring says.
        let published = unsafe { self.0.publish(key, &region.0, offset, nbytes) };
        published.map_err(py_err)
    }

    /// Stops serving `key` and waits for the reads of its value to end; whether it was served.
    fn withdraw(&self, py: Python<'_>, key: &str) -> bool {
        py.detach(|| runtime().block_on(self.0.withdraw(key)))
    }
}

/// How long [`shutdown`] waits for the batches the module's backends hold to end.
const EXIT_GRACE: Duration = Duration::from_secs(30);

/// Readies the module for the interpreter's exit, which `tpu_xfer` registers it for with
/// `atexit`, so that it runs before the interpreter finalizes: closes every Python backend
/// ([`PyBackend::close`]), its thread ended and the DMA mappings of its pools gone while the
/// devices' client is still there, and the object of every backend dropped before
/// ([`RETIRED`]); then no thread attaches to the interpreter through the module again.
#[pyfunction]
#[pyo3(name = "_shutdown")]
fn shutdown(py: Python<'_>) {
    let backends: Vec<Arc<PyBackend>> = (BACKENDS.lock().unwrap().drain(..))
        .filter_map(|b| b.upgrade())
        .collect();
    py.detach(|| {
        let deadline = Instant::now() + EXIT_GRACE;
        for b in &backends {
            b.close(deadline);
        }
        loop {
            let mut retired = RETIRED.lock().unwrap();
            let Some((name, obj)) = retired.pop() else {
                EXITING.store(true, Ordering::SeqCst);
                break;
            };
            drop(retired);
            if close_object(&obj) == Some(false) {
                eprintln!("tpu_xfer: backend {name}'s close() left threads running at exit");
            }
            drop_attached(obj);
        }
        while ATTACHED.load(Ordering::SeqCst) > 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
    });
}

/// The worker threads of the runtime the module's agents run on, which this starts.
#[pyfunction]
#[pyo3(name = "_runtime_workers")]
fn runtime_workers() -> usize {
    runtime().metrics().num_workers()
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_function(wrap_pyfunction!(runtime_workers, m)?)?;
    m.add_function(wrap_pyfunction!(shutdown, m)?)?;
    m.add_function(wrap_pyfunction!(tpu_functions, m)?)?;
    m.add_function(wrap_pyfunction!(node_of, m)?)?;
    m.add_function(wrap_pyfunction!(network, m)?)?;
    m.add_function(wrap_pyfunction!(worker_cpus, m)?)?;
    m.add_function(wrap_pyfunction!(worker_free_cpus, m)?)?;
    m.add_function(wrap_pyfunction!(copy_parts, m)?)?;
    m.add_function(wrap_pyfunction!(get_ranges, m)?)?;
    m.add_function(wrap_pyfunction!(put_object, m)?)?;
    m.add_class::<PyChunkServer>()?;
    m.add_class::<PyChunkClient>()?;
    m.add_class::<PyGrpcServer>()?;
    m.add_class::<PyAgent>()?;
    m.add_class::<PyRegion>()?;
    m.add_class::<PyDesc>()?;
    m.add_class::<PyDescList>()?;
    m.add_class::<PyPeer>()?;
    m.add_class::<PyGrant>()?;
    m.add_class::<PyRemote>()?;
    m.add_class::<PyRemoteSpan>()?;
    m.add_class::<PyRemotes>()?;
    m.add_class::<PyCopies>()?;
    m.add_class::<PyReq>()?;
    m.add_class::<PyPosted>()?;
    m.add_class::<PyCopiesWatch>()?;
    m.add_class::<PyNotifications>()?;
    m.add_class::<PySpan>()?;
    m.add_class::<PyBatch>()?;
    m.add_class::<PyCompletion>()?;
    m.add_class::<DeviceBuffer>()?;
    m.add_class::<PySegmentKey>()?;
    m.add_class::<PySegmentPrefix>()?;
    m.add_class::<PySegmentStore>()?;
    crate::dist::python::register(m)?;
    relay::register(m)?;
    // The bytes of a chunk of a request that moves through a ring, unless its options say.
    m.add("CHUNK_BYTES", crate::agent::CHUNK_BYTES)?;
    m.add("Error", py.get_type::<exc::Error>())?;
    m.add("Invalid", py.get_type::<exc::Invalid>())?;
    m.add("Busy", py.get_type::<exc::Busy>())?;
    m.add("Revoked", py.get_type::<exc::Revoked>())?;
    m.add("DeadlineExceeded", py.get_type::<exc::DeadlineExceeded>())?;
    m.add("Cancelled", py.get_type::<exc::Cancelled>())?;
    m.add("IntegrityError", py.get_type::<exc::IntegrityError>())?;
    m.add("TransformError", py.get_type::<exc::TransformError>())?;
    m.add("IoError", py.get_type::<exc::IoError>())?;
    m.add("NotFound", py.get_type::<exc::NotFound>())?;
    m.add("PeerFailed", py.get_type::<exc::PeerFailed>())?;
    m.add("BackendError", py.get_type::<exc::BackendError>())?;
    m.add("Conflict", py.get_type::<exc::Conflict>())?;
    m.add("Unavailable", py.get_type::<exc::Unavailable>())?;
    m.add("Denied", py.get_type::<exc::Denied>())?;
    m.add("WireMismatch", py.get_type::<exc::WireMismatch>())?;
    Ok(())
}
