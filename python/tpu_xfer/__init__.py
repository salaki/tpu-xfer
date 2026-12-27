"""A data-movement library for TPU hosts. An `Agent` per process registers memory (host memory,
pinned pools, files, objects of GCS and local directories, and with `tpu_xfer_jax`'s backend,
device memory), which gives descriptor lists; grants peers reads and writes of them; and moves
bytes between them in requests, each planned once and posted any number of times, every wait with
the GIL released.

    agent = Agent("engine-0", listen="0.0.0.0:0")
    pool = agent.alloc_pinned(nbytes, piece_bytes=512 << 20)
    f = agent.register_file("/mnt/disk/ckpt.bin", nbytes)
    report = agent.request(f.descs(), pool.descs(chunk_bytes=64 << 20)).post().wait()

A `SegmentStore` keeps KV segments outside the engine under `SegmentKey`s, create-only, in this
process's memory, in a fake, or as objects of GCS or a local directory:

    store = SegmentStore.objects("gs://bucket/sessions/run-1")
    store.put(SegmentKey("run-1", 7, spec, "engine-0", 0, "blocks", 0), pool.desc(0, nbytes))

The package imports no jax: the HBM client is the package `tpu_xfer_jax`.
"""

import atexit
import ctypes

import numpy as np

from tpu_xfer import _native
from tpu_xfer._native import (
    CHUNK_BYTES,
    Agent,
    BackendError,
    Batch,
    Busy,
    Cancelled,
    Completion,
    Conflict,
    Copies,
    CopiesWatch,
    DeadlineExceeded,
    Denied,
    Desc,
    DescList,
    DeviceBuffer,
    Error,
    Grant,
    GrpcServer,
    IntegrityError,
    Invalid,
    IoError,
    NotFound,
    Notifications,
    Peer,
    PeerFailed,
    Posted,
    Region,
    Remote,
    Remotes,
    RemoteSpan,
    Req,
    Revoked,
    SegmentKey,
    SegmentPrefix,
    SegmentStore,
    Span,
    TransformError,
    Unavailable,
    WireMismatch,
    network,
    node_of,
    tpu_functions,
    worker_cpus,
    worker_free_cpus,
)

__all__ = [
    "CHUNK_BYTES",
    "Agent",
    "BackendError",
    "Batch",
    "Busy",
    "Cancelled",
    "Completion",
    "Conflict",
    "Copies",
    "CopiesWatch",
    "DeadlineExceeded",
    "Denied",
    "Desc",
    "DescList",
    "DeviceBuffer",
    "Error",
    "Grant",
    "GrpcServer",
    "IntegrityError",
    "Invalid",
    "IoError",
    "NotFound",
    "Notifications",
    "Peer",
    "PeerFailed",
    "Posted",
    "Region",
    "Remote",
    "RemoteSpan",
    "Remotes",
    "Req",
    "Revoked",
    "SegmentKey",
    "SegmentPrefix",
    "SegmentStore",
    "Span",
    "TransformError",
    "Unavailable",
    "WireMismatch",
    "host_array",
    "mismatches",
    "network",
    "node_of",
    "tpu_functions",
    "worker_cpus",
    "worker_free_cpus",
]

# At exit, before the interpreter finalizes: every Python backend closed (its thread ended, its
# batches waited for, its regions let go while the devices' client is still there), and
# no thread of the module's attached to the interpreter after.
atexit.register(_native._shutdown)


def host_array(at, dtype=np.uint8) -> np.ndarray:
    """The host bytes of `at`, a host `Region` or a `Span` of one, as a 1-D numpy array of
    `dtype` over them, without a copy. The array does not keep the memory alive: the region (or
    the batch of the span) must outlive it."""
    nbytes = at.nbytes
    if at.kind not in ("host", "pinned") or nbytes % np.dtype(dtype).itemsize:
        raise Invalid(f"no {np.dtype(dtype)} array of {nbytes} bytes of {at.kind} memory")
    if nbytes == 0:
        return np.zeros(0, dtype)
    raw = (ctypes.c_uint8 * nbytes).from_address(at.address)
    return np.frombuffer(raw, np.uint8).view(dtype)


def mismatches(report: dict) -> list[dict]:
    """The entries of a deferred request's `report["sums"]` whose descriptor landed with a sum
    other than the one it was expected to have, each `{"desc", "got", "expected"}`; entries with
    no expected sum are not among them. Empty if every expected sum matched, and for a request
    that was not deferred."""
    return [s for s in report["sums"] if s["expected"] is not None and s["expected"] != s["got"]]
