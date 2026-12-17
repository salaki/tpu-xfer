# tpu-xfer

A data-movement library for TPU hosts. It moves large tensors, model weights and KV caches between
TPU HBM, host memory (pageable or pinned), local disk, GCS and the memory of peer hosts, at the
rate of the path underneath: the DMA engines, the NICs, the disk or the object store.

## Purpose

Training and serving on TPUs keep moving the same large buffers between the same few places: a
checkpoint from GCS or disk into HBM, weights from one host's memory to many others, KV from one
engine's HBM to another's. Done by hand, each move is a chain of copies, and each hop waits for the
one before it. tpu-xfer gives every place one model. A process registers its memory once, and a
request names a source and a destination. The library picks the backend for that pair of memory
kinds. Where no single backend moves the pair, it pipelines the move in chunks through a ring of
pinned host memory, so that the hops overlap. Every byte is checked against its sum as it lands.
The library runs inside the caller's process. There is no daemon.

The shape follows NIXL's: an **agent** per process; **registration** of memory regions, which
gives **descriptor lists**; **metadata** that the caller carries between agents; **grants** that let
a peer read or write a descriptor list; and asynchronous **requests**, planned once and posted any
number of times, with completion, cancel, deadlines and **notifications**.

The project has three parts:

| Part | Name | What |
|---|---|---|
| Rust crate | `tpu-xfer` (lib `tpu_xfer`) | the agent, the request engine, and the `memcpy`, `tcp`, `disk` and `object` backends |
| Python package | `tpu-xfer` (import `tpu_xfer`) | the crate's Python bindings, an abi3 wheel. It imports no jax |
| HBM client | `tpu-xfer-jax` (import `tpu_xfer_jax`) | the `hbm` backend (HBM to and from pinned host memory) and the device checksum, in pure Python over JAX |

## Install

Requirements:
- Linux on x86_64 (the wheel is `manylinux_2_28_x86_64`);
- CPython 3.12 or 3.13;
- for HBM moves, a TPU host with exactly the JAX stack below.

None of the packages is published yet: neither Python package is on PyPI, the crate is not on
crates.io, and its manifest has `publish = false`. Until the release, build from source or depend on
a commit of the repository.

### Versions

The versions are pinned, and every dependency is a public release, from PyPI or crates.io:

| What | Version | Pinned by |
|---|---|---|
| `tpu-xfer`, `tpu-xfer-jax` | 0.0.1 | `Cargo.toml` and each package's `pyproject.toml` |
| `jax`, `jaxlib` | 0.12.1, exactly | `packages/tpu-xfer-jax/pyproject.toml`, checked at import (`PINS`) |
| `libtpu` | 0.0.53.1, exactly | the `tpu` extra of `tpu-xfer-jax`, checked at import where installed |
| Python | 3.12, 3.13 | `requires-python`; the wheel is abi3 |
| `numpy` | 1.26 or later | each package's `pyproject.toml` |
| Rust toolchain | 1.99.1 | `rust-toolchain.toml`, and `rust-version` in `Cargo.toml` |
| tokio, object_store, pyo3, crc32c | 1.54.1, 0.14.2, 0.30.1, 0.6.8 | `Cargo.lock` |
| numpy and the test tools, for development | as locked | `uv.lock` |

`tpu_xfer_jax` checks the installed `jax`, `jaxlib` and `libtpu` when it is imported. On a mismatch,
it raises `ImportError` and names each package, the version found and the version required. A CPU
host has no `libtpu`, and the check passes without it.

### What the HBM client relies on

The HBM client relies on these behaviours of the pinned jax, jaxlib and libtpu. Each is reached
through a public entry point, but none is documented as stable, so the client checks the pins at
import, and a new release needs a TPU run before its pins move:
- **A pinned pool's slot is imported without a copy.** `jax.dlpack.from_dlpack(..., copy=False)`
  imports host memory offered as DLPack's `kDLTPUHost` (20 in DLPack's `dlpack.h`) as a
  `pinned_host` array, once the memory is registered for DMA with `Client.dma_map` (and released
  with `Client.dma_unmap`) of the device's `client`. jax 0.12.1's changelog describes the
  `kDLTPUHost` import; `dma_map` and `dma_unmap` are typed in jaxlib 0.12.1's stubs
  (`jaxlib/_jax/__init__.pyi`) and wrap PJRT's public `PJRT_Client_DmaMap` and
  `PJRT_Client_DmaUnmap` (`xla/pjrt/c/pjrt_c_api.h`); jax's own
  `tests/array_interoperability_test.py` (`testTpuHostBufferDmaMap`) uses them together.
- **A move out of a device lands in its slot itself.** The client copies a region's words into
  its slot, imported as above, by a `jax.jit` program that donates the slot (`donate_argnums`)
  and returns a `pinned_host` array of its shape (`out_shardings`; jax's "Memory spaces and host
  offloading" guide). On a TPU, XLA aliases the output to the donated slot, so the DMA writes the
  slot and no host copy follows. Donation only allows the alias, so the client checks each
  output's address: where it is not the slot, as on CPU, the output is copied into the slot and
  counted in `HbmBackend.counters["slot_copies"]`.
- **A `pinned_host` array's buffer pointer is a host address.** `jax.Array.unsafe_buffer_pointer`
  is declared on `jax.Array`, and the client compares it with the slot's address and copies out
  of the memory at that address.
- **`CLIENT_OPTIONS` is a libtpu client option.** `pinned_host_allocation_mode: recycle` reuses a
  freed `pinned_host` buffer for the next of its size, which libtpu 0.0.53.1 parses but no
  release documents. It is passed through jax's documented `jax_pjrt_client_create_options`.
  Nothing sets it but a caller, through `client_create_options`.

### From source

```sh
git clone https://github.com/salaki/tpu-xfer tpu-xfer && cd tpu-xfer
uv sync --group dev                  # builds the extension into .venv, with both packages
scripts/build_xfer_wheel.sh "$(git rev-parse HEAD)" dist   # both wheels, checked in fresh venvs
cargo build --release --features gcs # the crate alone
```

The Python dependencies come from PyPI and are locked in `uv.lock`.

### From a commit of the repository

Building `tpu-xfer` from a commit builds its extension, which needs the Rust toolchain.

```toml
# Cargo.toml
[dependencies]
tpu-xfer = { git = "https://github.com/salaki/tpu-xfer", rev = "<sha>", features = ["gcs"] }
```

```toml
# pyproject.toml, with uv
[tool.uv.sources]
tpu-xfer = { git = "https://github.com/salaki/tpu-xfer", rev = "<sha>" }
tpu-xfer-jax = { git = "https://github.com/salaki/tpu-xfer", rev = "<sha>", subdirectory = "packages/tpu-xfer-jax" }
```

### After the release: PyPI and crates.io

Once the packages are published, at the version in their metadata, 0.0.1:

```sh
pip install tpu-xfer                 # host memory, disk, GCS and peers; no jax
pip install "tpu-xfer-jax[tpu]"      # adds HBM moves on a TPU host (brings jax, jaxlib, libtpu)
pip install tpu-xfer-jax             # the HBM client on a CPU host, for tests (no libtpu)
```

```toml
[dependencies]
tpu-xfer = { version = "0.0.1", features = ["gcs"] }
```

### Crate features

| Feature | What it enables |
|---|---|
| `gcs` | the `object` backend: objects of GCS and of local directories |
| `fake-gcs` | `object::fake`, an in-process fake GCS for tests (implies `gcs`) |
| `python` | the PyO3 bindings; only the wheel's build enables it |

The crate needs a tokio runtime: an `Agent` is made within one and runs its tasks on it.

## Quick start

### Python: a peer's host memory into pinned memory

```python
import numpy as np
import tpu_xfer as xfer

# Two agents. Across hosts, each runs in its own process and the metadata and grant travel as bytes.
src = xfer.Agent("src", listen="0.0.0.0:0")
dst = xfer.Agent("dst", listen="0.0.0.0:0")

data = np.random.default_rng(0).integers(0, 256, 64 << 20, dtype=np.uint8)
region = src.register_host(data)  # pageable host memory, in place
grant = src.expose(region.descs(chunk_bytes=8 << 20))  # one read, within 30 s by default

peer = dst.load_remote(src.local_meta())  # the peer, from its metadata bytes
pool = dst.alloc_pinned(64 << 20, piece_bytes=8 << 20)
report = dst.request(xfer.Remote(peer, grant), pool.descs(chunk_bytes=8 << 20)).post().wait()

assert np.array_equal(xfer.host_array(pool), data)
print(report["bytes"], report["seconds"])
```

`Grant.to_bytes()` and `Grant.from_bytes()` carry a grant to another process, as `local_meta()` and
`load_remote()` carry an agent.

### Python: a file on local disk into HBM

```python
import jax
import numpy as np
import tpu_xfer as xfer
import tpu_xfer_jax as xjax

nbytes = 1 << 30
device = jax.local_devices()[0]
agent = xfer.Agent("loader")
agent.add_backend(xjax.HbmBackend(client=device.client))

# A device region is a 1-D uint32 array of whole 4 KiB pages; reshape or bitcast it on the device.
(hbm,) = agent.register_device(jax.device_put(np.zeros(nbytes // 4, np.uint32), device))
ckpt = agent.register_file("/mnt/disk/ckpt.bin", nbytes, direct=True)

# No backend moves disk to HBM directly, so the request runs through a ring of pinned memory.
agent.request(ckpt.descs(), hbm.descs(), chunk_bytes=64 << 20).post().wait()
weights = hbm.owner.array  # the array the bytes landed in
```

### Rust

```rust
use std::time::Duration;

use tpu_xfer::{Agent, AgentConfig, ExposeOpts, ReqOpts, Side};

#[tokio::main]
async fn main() -> Result<(), tpu_xfer::Error> {
    let cfg = AgentConfig {
        listen: Some("127.0.0.1:0".into()),
        ..AgentConfig::default()
    };
    let src = Agent::new("src", cfg.clone())?;
    let dst = Agent::new("dst", cfg)?;

    let region = src.register_vec(vec![7u8; 64 << 20]);
    let grant = src.expose(&region.descs(), ExposeOpts::read(Duration::from_secs(30)))?;

    let peer = dst.load_remote(&src.local_meta())?;
    let pool = dst.alloc_pinned(64 << 20, 8 << 20, None)?;
    let req = dst.request(
        Side::Remote(peer, grant),
        Side::Local(pool.descs()),
        ReqOpts::new(Duration::from_secs(30)),
    )?;
    let report = req.post()?.done().await?;
    println!("{} bytes in {:.3} s", report.bytes, report.seconds);
    Ok(())
}
```

## API

### Python: `tpu_xfer`

Every call that waits releases the GIL.

| Name | Kind | Description |
|---|---|---|
| `Agent(name, listen=None, max_posted=1024, threads_per_node=24, tcp_streams=None, memcpy_part_bytes=4 MiB, chunk_crc=True, nics=None, runtime_workers=None)` | class | One per process: registers memory, grants peers access to it, and plans requests. With `listen` (`ip:port`) it serves its grants and takes writes. `runtime_workers` sets the worker threads of the runtime the process's transfers run on, which the first agent starts (by default `network()["runtime_workers"]`) |
| `Agent.name`, `Agent.stats()` | property, method | The agent's name; its age, TCP streams, bytes and rates per NIC, memcpy parts and CRC time |
| `Agent.alloc_pinned(nbytes, piece_bytes=512 MiB, numa=None)` | method | Pinned host memory in DMA pieces, bound to a NUMA node (by default, the TPUs' node) and faulted in there |
| `Agent.alloc_device_pools(bytes_per_device, piece_bytes=512 MiB)` | method | One pinned pool per NUMA node of the TPUs, sized per device on the node |
| `Agent.register_host(buffer)` | method | Registers a C-contiguous buffer of pageable memory in place; a read-only buffer is a source only |
| `Agent.register_host_ptr(address, nbytes, owner, pinned=False, piece_bytes=None)` | method | Registers host memory that `owner` keeps alive, such as another library's pinned buffer |
| `Agent.register_file(path, nbytes, direct=False, write=False)` | method | Registers a file; `direct` for `O_DIRECT`, `write` to create and grow it |
| `Agent.register_object(url, nbytes=None)` | method | Registers an object (`gs://bucket/key`, or a path in a local directory); a looked-up GCS object is read at its generation |
| `Agent.register_device(array, nodes=None, backend=None)` | method | Registers each addressable shard of a 1-D uint32 jax array as a device region |
| `Agent.add_backend(backend)` | method | Adds a Python backend (for example `tpu_xfer_jax.HbmBackend`) for the memory-kind pairs it declares |
| `Agent.local_meta()`, `Agent.load_remote(meta)` | method | This agent's metadata as bytes; a `Peer` from a peer's metadata |
| `Agent.connect(peer, timeout_s=30.0)` | method | Opens the streams to a peer ahead of the first request |
| `Agent.expose(descs, deadline_s=30.0, uses=1, write=False, pending=False)` | method | A `Grant` of `uses` reads (or writes) of a descriptor list; a `pending` grant is readable per descriptor as each lands |
| `Agent.landed(grant, descs, sums=None)` | method | Arms descriptors of a pending grant whose bytes have landed |
| `Agent.expose_pending(sizes, deadline_s=30.0, uses=1, via=None)` | method | A grant of descriptors with no memory behind them yet; `land` binds and arms each |
| `Agent.land(grant, i, desc, sum=None)` | method | Binds descriptor `i` of a pending grant to memory holding its bytes, and arms it |
| `Agent.withdraw(grant, descs)` | method | Takes armed descriptors back; returns once no read uses their memory |
| `Agent.revoke(grant)` | method | Ends a grant |
| `Agent.request(src, dst, deadline_s=30.0, verify="sums", notify=None, chunk_bytes=None, ring=None, have=None, source_stall_s=None)` | method | Plans a `Req` between two sides: a `DescList`, `Remote`, `Remotes` or (source only) `Copies` |
| `Agent.notifications()` | method | The agent's `Notifications` queue |
| `Region` | class | A registered region: `id`, `nbytes`, `kind`, `address`, `owner`, `numa_node()`, `desc(offset, nbytes, crc32c=None, device_sum=None)`, `descs(offset=0, nbytes=None, chunk_bytes=None)` |
| `Desc` | class | `nbytes` at `offset` of a region, with an optional `crc32c` or `device_sum`; `with_sum()` returns a copy with a sum |
| `DescList(descs)` | class | Descriptors of one memory kind, in order; supports `len`, indexing, `+` and `nbytes` |
| `Peer` | class | Another agent, from its metadata; `name` |
| `Grant` | class | A peer's leave to read or write a descriptor list; `to_bytes()`, `Grant.from_bytes(b)`, `nbytes` |
| `Remote(peer, grant)` | class | A request side: one peer's grant |
| `Remotes([(peer, grant), ...])` | class | A request side: several peers' grants, read at once as one list, striped across the peers |
| `Copies([...])` | class | A request source: copies of one list held by several peers, shared among them; a descriptor is read again from another copy if its copy fails or it lands corrupt |
| `Req.post()` | method | Starts a planned request; raises `Busy` past the agent's admission limit, or while the request has a post in flight |
| `Posted.status()`, `Posted.wait(timeout_s=None)`, `Posted.cancel()` | method | Progress; the report once every byte has landed and checked; cancel |
| `Posted.copies()`, `Posted.copies_watch()`, `Posted.fail_source(source, why)` | method | For a read of copies: per-descriptor progress, a watch of it, and failing a source at once |
| `CopiesWatch.state()`, `CopiesWatch.changes()`, `CopiesWatch.changed(timeout_s=None)` | method | The state of a read of copies, what changed since the last `changes()` (built with the GIL held only for the change), and a wait for its next change |
| `Notifications.try_recv()`, `Notifications.recv(timeout_s=None)` | method | The next `(peer, bytes)` that a peer sent with a request that landed |
| `DeviceBuffer(array)` | class | The owner of a device region: its single-device array, replaced by each landing |
| `Batch`, `Span`, `RemoteSpan`, `Completion` | class | What a Python backend is given: a batch of `(src, dst)` moves, and the handle on which it reports bytes landed, sums and its end |
| `SegmentStore.local()`, `.fake(...)`, `.objects(root)` | class | A create-only store of KV segments: in memory, in a fake with set rates and limits, or as objects under `gs://bucket/prefix` or a local directory |
| `SegmentStore.put/get/head/list/delete/caps` | method | Write a segment (create-only), read it whole or a range, look it up, list or delete under a prefix, and the store's capabilities |
| `SegmentKey(run, weight_version, kv_spec, engine, host, stream, seq)` | class | A segment's key; `stream` is `"blocks"` or `"state"` |
| `SegmentPrefix(run, ...)` | class | The segments of a run whose leading key fields match; `SegmentPrefix.of(key)` |
| `host_array(at, dtype=np.uint8)` | function | A host `Region` or `Span` as a numpy array, with no copy |
| `network()` | function | The host's interfaces, its data NICs, the default TCP streams per peer, and the default runtime workers |
| `tpu_functions(sys_root="/sys")` | function | The TPU PCI functions and the NUMA node of each |
| `node_of(address, nbytes)` | function | The NUMA node that most of a buffer's resident pages are on |
| `worker_cpus(threads_per_node=24)`, `worker_free_cpus(node=None, threads_per_node=24)` | function | The CPUs an agent's worker threads are pinned to, and the physical cores left free |
| `CHUNK_BYTES` | constant | The default chunk size of a request through a ring (64 MiB) |

Exceptions all derive from `tpu_xfer.Error`:

| Exception | Raised when |
|---|---|
| `Invalid` | a call is refused as made: a descriptor outside its region, an unknown region, a pair that no route moves |
| `Busy` | admission refuses a post, the request has a post in flight, or a store is past its request rate |
| `Revoked` | the peer refuses the grant: unknown, consumed, expired or revoked |
| `DeadlineExceeded`, `Cancelled` | the request passed its deadline, or was cancelled |
| `IntegrityError` | a descriptor landed with a sum other than its expected one |
| `IoError`, `NotFound` | an I/O error; a file or object that is not there |
| `PeerFailed`, `BackendError` | the peer failed; a backend failed |
| `WireMismatch` | a peer runs another wire version of the library |
| `Conflict`, `Unavailable`, `Denied` | segment stores: a put of other bytes under an existing key; a failure worth retrying; refused credentials |

### Python: `tpu_xfer_jax`

| Name | Kind | Description |
|---|---|---|
| `HbmBackend(thread_name=..., puts_in_flight=2, h2d_in_flight=2, client=None, import_pinned=import_pinned)` | class | The `hbm` backend: pinned host memory to and from HBM, as batched memory-kind `jax.device_put`s on a thread of its own; pass it to `Agent.add_backend` |
| `HbmBackend.to_host(copies, done=None)`, `.call(fn)`, `.stop()`, `.close(timeout_s=30.0)` | method | Use outside an agent: queue device-to-host copies or a call on the backend's thread; stop it |
| `HbmBackend.counters`, `.timings` | attribute | The backend thread's counters, `slot_copies` among them (the moves out of a device whose output was copied into its slot, not aliased to it); the last batches' timings |
| `PoolMapping(client, pool, start=True)` | class | Registers a pinned pool for a device's DMA, piece by piece, on a thread of its own |
| `import_pinned(slot, device)` | function | A slot of a mapped pool as a `pinned_host` jax array, with no copy |
| `to_device(pinned, device)` | function | A `pinned_host` array put to a device's HBM |
| `put_waves(puts, in_flight)` | function | `(array, sharding)` puts issued in waves of one per device, a few waves in flight |
| `device_numa(devices, sys_root="/sys", log_dir=None, wait_s=0.0)` | function | Each device's TPU PCI function and NUMA node, as far as the host tells them; libtpu's log is read only from `log_dir` |
| `client_create_options(current)` | function | A value of jax's `jax_pjrt_client_create_options` with `CLIENT_OPTIONS` added, for `jax.config.update` before the first device is used |
| `checksum(x, starts=None)` | function | The device checksum of an array's bits as they lie in memory, NaN payloads and denormals among them, equal to `checksum_host` of the same bytes (on a TPU, for every array but float16 ones and narrow float scalars): `uint32[2]`, the same for every sharding and layout; the sums of an array's tiles add up to the array's. Called on an array sharded over several devices, it sums each shard on its device. `checksum.lower(x)` lowers the program that a call on `x` runs, so that the call reuses what its compile built, and a program that traces `checksum` compiles for the TPU of its own devices, on a CPU host too. Inside a traced program on a TPU, a bfloat16 or 8-bit float array must be one device's or a shard in `shard_map`, since jax partitions no Pallas kernel |
| `canonical_checksum(x, starts=None)` | function | `checksum` of the bits with denormals made signed zero and NaNs the quiet NaN (bfloat16 and float32), by integer ops on the exact bits: of the values as a TPU program that computes with them leaves them, the same on every platform |
| `element_sums(words, index, valid)` | function | Part of an array's checksum from some of its elements, for use inside a traced program |
| `checksum_host(x, starts=None)` | function | The same checksum in numpy, equal to the device result |
| `check_versions()`, `PINS` | function, constant | The version check run at import, and the exact `jax`, `jaxlib` and `libtpu` versions it requires |
| `PUTS_IN_FLIGHT`, `H2D_PUTS_IN_FLIGHT`, `CLIENT_OPTIONS` | constant | The backend's defaults |

### Rust: crate `tpu_xfer`

Items at the crate root:

| Item | Kind | Description |
|---|---|---|
| `Agent` | struct | One per process. `new(name, AgentConfig)`, `name`, `topology`, `stats`, `alloc_pinned`, `alloc_device_pools`, `add_backend` |
| `Agent::register_host` / `register_host_readonly` (unsafe), `register_vec`, `register_file`, `register_object` (async, feature `gcs`), `register_device`, `register_device_for` | methods | Register host memory by pointer, an owned `Vec`, a file, an object, or device memory that an added backend moves |
| `Agent::local_meta`, `load_remote`, `connect` (async) | methods | Metadata out, a `Peer` in, and opening streams ahead of time |
| `Agent::expose`, `expose_pending`, `landed`, `landed_summed`, `land`, `land_summed`, `withdraw` (async), `revoke` | methods | Grants: whole, pending and armed per descriptor, taken back, ended |
| `Agent::request(src, dst, ReqOpts)`, `notifications` | methods | Plan a `Req`; the notification queue |
| `AgentConfig` | struct | `listen`, `max_posted`, `threads_per_node`, `memcpy_part_bytes`, `tcp_streams`, `nics`, `chunk_crc`; implements `Default` |
| `Region`, `RegionId` | struct | A registered region (`id`, `len`, `kind`, `numa_node`, `desc`, `descs`, unsafe `lend`) and its id |
| `Desc`, `DescList` | struct | `len` bytes at `offset` of a region with an optional `Sum`; descriptors in order |
| `HostKind`, `FileMode` | enum, struct | Pageable or pinned (with its DMA piece size); a file's direct-I/O and write flags |
| `Sum`, `Verify` | enum | A CRC-32C or a two-lane device checksum; whether a request checks sums |
| `Peer`, `LocalAddr`, `Grant` | struct | Another agent and its addresses; a serializable grant (`bytes`) |
| `ExposeOpts` | struct | A grant's life, uses, write flag, pending flag and lending backend; `read`, `write`, `via` |
| `Side` | enum | A request side: `Local`, `Remote`, `Remotes` (striped across peers) or `Copies` (several copies, with failover) |
| `ReqOpts` | struct | `timeout`, `verify`, `notify`, `chunk_bytes`, `ring`, `have`, `source_stall`; `ReqOpts::new(timeout)` |
| `Req`, `Posted`, `Status` | struct, enum | A planned request (`post`); a post (`status`, async `done`, `cancel`, `copies`, `copies_watch`, `fail_source`); its state |
| `Report`, `HopReport`, `NicBytes` | struct | What a request did: bytes, seconds, per-NIC bytes, per-hop batches, ring waits, per-source reports |
| `SourceReport`, `Corrupt`, `CopiesState`, `CopiesWatch` | struct | Progress and results of a read of copies |
| `copies_in_flight`, `copies_armed`, `COPIES_IN_FLIGHT`, `COPIES_IN_FLIGHT_BYTES` | fn, const | The in-flight bounds of a read of copies |
| `Stats`, `NicStats`, `PartTimes` | struct | An agent's counters since it was made |
| `Notif`, `Notifications` | struct | A peer's bytes sent with a landed request; the queue (`recv` async, `try_recv`) |
| `Error` | enum | `Invalid`, `Busy`, `Revoked`, `Deadline`, `Cancelled`, `Integrity`, `Io`, `PeerFailed`, `Backend`, `Wire`; `kind()` gives a stable name |
| `Priority` | enum | A transfer class for the chunk scheduler: `Foreground`, `Predicted`, `Weights`, `Background` |
| `WIRE_VERSION` | const | The wire version between agents; agents of two versions refuse each other |

Public modules:

| Module | Description |
|---|---|
| `backend` | The extension point: the `Backend` trait (`name`, `pairs`, `register`, `deregister`, `post`, `cancel`, and `address`, `lend` and `unlend` for lending to peers), `MemKind`, `Pair`, `RegionInfo`, `Span`, `Source`, `Move`, `Batch`, `BatchId`, `Progress`, `Completion`, and `NullBackend` |
| `tcp` | The host-to-host chunk transport: `ChunkServer`, `ChunkClient`, the `tcp` backend `TcpBackend`, stream counts (`STREAMS`, `MAX_STREAMS`, `streams_for`) |
| `object` (feature `gcs`) | Objects of GCS and local directories: `Objects`, `ObjectInfo`, `HttpOptions`, ranged reads (`ranges`, `land`, `RANGE_BYTES`, `MAX_REQUESTS`), throttling totals; `object::fake` with `fake-gcs` |
| `segments` | Stores of KV segments: the `KvSegmentStore` trait, `SegmentKey`, `SegmentPrefix`, `SegmentMeta`, `Stream`, `Survives`, `StoreCaps`, and the `local`, `fake` and `gcs` stores |
| `pool` | `Pool`: page-aligned slots in one mapping, optionally on one NUMA node, cut in pieces for DMA |
| `route` | A route cost model over routes of the caller's own type: `Route`, `Figures`, `RouteTable`, `RouteEstimate`, `RouteStats`, `estimate` |
| `sched` | A per-host chunk scheduler: strict classes, deficit round-robin within a class, per-consumer caps (`SchedConfig`, `HostSched`, `Permit`, `Joined`) |
| `sums` | Integrity sums: the device checksum computed on the host (`run_sum`, `Lanes`) and CRC-32C combination (`crc32c_concat`) |
| `topology` | The host as sysfs gives it: `Topology`, NUMA `Node`s and their CPUs, TPU `Device`s, `Nic`s and `NicKind` |

### Usage rules (0.0.1)

These hold in Python and in Rust:
- **A request has one post in flight at a time.** A post while an earlier post of the same request
  has not ended is refused with `Busy`, and the message names the request. Once that post has
  ended (done, failed, cancelled or past its deadline), the request may be posted again. To move
  the same bytes several times at once, plan a request for each move.
- **A request keeps its memory alive.** No call releases a registered region. Its memory is
  freed, and each backend told of it lets it go, only once the region's handles and every request
  and grant on it are dropped. Dropping the handles while a post on the region is in flight does
  not cut the post short. From then on, a new request on the region is refused with `Invalid`,
  and the region's grants end, as `revoke` ends them. Memory registered by address
  (`register_host_ptr`, or the unsafe Rust `register_host`) is kept only through its `owner`: the
  region keeps the `owner` alive, and the `owner` must keep the memory valid.
- **No two descriptors that a request writes may overlap, and none may overlap the request's
  source.** tpu-xfer does not check this. A request's moves run in parallel, so bytes that two
  moves write, or that one move writes while another reads them, are undefined. The same holds
  for the descriptors of a write grant.

## Features

- **One agent per process, no daemon.** Register memory once. Plan a request once and post it any
  number of times. No allocation, mapping or connection happens per request.
- **Five memory kinds:** pageable host memory, pinned host memory, local files, objects (GCS or a
  local directory), and TPU HBM (through `tpu_xfer_jax`).
- **Multi-hop routes.** A pair that no backend moves runs as two hops through a ring of pinned host
  memory, in chunks. The hops overlap, so a two-hop request takes about its slowest hop, but for
  the two rings named in "Known limits": pageable → HBM and GCS → HBM.
- **Cross-host TCP:** each chunk is striped over many streams to a peer (32 per NIC by default, up
  to 128), and over both NICs on two-NIC hosts. A peer's HBM is read through the peer's own ring.
- **Grants:** a random token, a use count and a deadline per grant, and revocable. Write grants.
  Pending grants are readable descriptor by descriptor as their bytes land, so a host can forward
  bytes while it still receives them.
- **Reads of copies.** One list can be read from several peers that each hold a copy, and the
  copies share the work. A descriptor is read again from another copy when its copy fails, stalls
  or lands corrupt. Progress can be watched, and a source can be failed by hand.
- **End-to-end integrity.** Each descriptor's CRC-32C is taken during the pass that lands its
  bytes. For device memory, the device checksum is computed in the program that writes the bytes.
  A mismatch names the descriptor. The checksum sums each element's bits as they lie, on a TPU
  too: there, bfloat16 and the 8-bit floats are read by a Pallas kernel through an unsigned integer
  view, since a v5p's XLA kernels convert them to f32 and back, which flushes bfloat16 denormals
  and quiets its NaNs. Mosaic takes no float16 operand on a v5p and no scalar, so the checksum of
  a float16 array or of a narrow float scalar on a TPU is still of the bits XLA's conversion
  leaves. An array passed to `checksum` is read in its own layout; inside a traced program, one
  that is the program's input in a layout other than row-major is first copied by XLA, and that
  copy flushes and quiets as well.
- **Completion, cancel, deadlines, admission and notifications** on every request.
- **NUMA-aware.** Pinned pools are placed on the TPUs' node. Worker threads are pinned per node and
  copy on the node of the memory they read. Large copies use non-temporal stores.
- **Disk:** `O_DIRECT` reads and writes, aligned as the filesystem requires.
- **GCS:** ranged GETs, many in flight, each landing in place with its CRC-32C. Throttled requests
  are retried. A looked-up object is read at its generation, so a replaced object fails the read
  instead of mixing bytes. Writes are multipart uploads.
- **Pluggable backends:** the Rust `Backend` trait, or any Python object that follows the backend
  protocol (`Agent.add_backend`).
- **KV segment store:** create-only segments in memory, in a fake, or as objects.
- **Building blocks:** a route cost model, a per-host chunk scheduler, and the host's NUMA and NIC
  topology.
- **Versioned wire.** Agents of different wire versions refuse each other with a clear error.
- **Python:** an abi3 wheel. Every wait releases the GIL, and the core package imports no jax.

## Supported pairs

29 source-to-destination pairs are supported: 21 on one host and 8 across hosts. Each one is
accepted by the planner and covered by a CPU test.

Legend:
- **D**: one batch on one backend;
- **R**: two hops through a ring of local pinned memory;
- **P**: the peer stages its HBM through its own pinned ring, then TCP;
- **–**: not supported.

**On one host** (rows: source; columns: destination; "object" is GCS or a local directory):

| from \ to | pageable | pinned | disk | object | HBM |
|---|---|---|---|---|---|
| **pageable** | D | D | D | D | R |
| **pinned** | D | D | D | D | D |
| **disk** | D | D | R | – | R |
| **object** | D | D | R | – | R |
| **HBM** | R | D | R | – | – |

**Across hosts** (a read into this host. A write to a peer is the peer's read of a one-use grant, so
each cross-host pair is listed once):

| from \ to (local) | pageable | pinned | HBM | disk |
|---|---|---|---|---|
| **peer host memory** (pinned or pageable) | D | D | R | R |
| **peer HBM** | P | P | P + R | P + R |

Backends: `memcpy` (host to host in one process), `disk`, `object`, `tcp` (host to host across
processes or hosts) and `hbm` (pinned to and from HBM, in `tpu_xfer_jax`). Two processes on one
host reach each other over loopback TCP.

## Performance

Every supported pair, measured in one TPU v5p-16 job of two hosts. Each pair ran once untimed as a
warm-up, then in 3 timed rounds; the table gives the median, and the landed bytes were checked by
CRC-32C (for the HBM pairs, against the source). Each baseline is the raw or JAX-native path for
the same bytes, timed in the same round on warm connections and clients. The ratio is the median
of each round's tpu-xfer rate over that round's baseline, so it can differ from the ratio of the two
medians where the baseline varies between rounds, as GCS does. For a two-hop pair, the baseline is
its slower hop alone.

All rates are GB/s on one host (host 0). Each host has two sockets with two chips on each. The
rates depend on three facts of these hosts:
- the local disk is a 100 GiB network persistent disk that reads and writes at about 0.18 GB/s, so
  every pair with a disk is disk-bound;
- the bucket is in the same region as the hosts;
- the pod has one virtual Ethernet NIC (a veth), so every cross-host pair runs over one NIC.

Sizes: 8 GiB a host (2 GiB a chip) for the HBM pairs, 4 GiB for host memory and GCS writes, 16 GiB
for GCS reads and cross-host pairs, 512 MiB for any pair with a disk; 64 MiB chunks through rings.
These are the rates we measured, not guarantees. Other hosts, disks, buckets and networks will
differ.

| Pair | tpu-xfer | Same-job baseline | Ratio |
|---|---|---|---|
| pinned → HBM | 111.2 | `jax.device_put` loop: 116.3; the same loop from tpu-xfer's pool: 115.6 | 0.957x; 0.962x |
| HBM → pinned | 109.7 | `jax.device_put` loop: 111.9 | 0.98x |
| pageable → HBM † | 79.7 | `jax.device_put` loop: 116.3; tpu-xfer pinned → HBM: 111.2 | 0.685x; 0.716x |
| pageable → HBM, from a buffer just written † | 80.8 | `jax.device_put` loop: 116.3; tpu-xfer pinned → HBM: 111.2 | 0.695x; 0.727x |
| HBM → pageable | 68.5 | `jax.device_put` loop: 111.9 | 0.612x |
| disk → HBM | 0.183 | `O_DIRECT` reads: 0.183 | 1.0x |
| GCS → HBM | 4.53 | ranged GETs: 10.90 | 0.416x |
| pageable → pinned | 88.3 | node-local copy, 24 threads: 91.4 | 0.969x |
| pinned → pageable | 88.2 | node-local copy: 91.3 | 0.966x |
| pinned → pinned | 88.9 | node-local copy: 91.6 | 0.967x |
| pageable → pageable | 89.0 | node-local copy: 90.7 | 0.981x |
| disk → pinned | 0.183 | `O_DIRECT` reads: 0.183 | 1.0x |
| pinned → disk | 0.182 | `O_DIRECT` writes: 0.175 | 1.04x |
| disk → pageable | 0.183 | `O_DIRECT` reads: 0.183 | 1.0x |
| pageable → disk | 0.183 | `O_DIRECT` writes: 0.175 | 1.046x |
| GCS → pinned | 9.16 | ranged GETs: 10.90 | 0.985x |
| pinned → GCS | 0.689 | a multipart upload: 0.951 | 0.683x |
| GCS → pageable | 9.48 | ranged GETs: 10.90 | 0.968x |
| pageable → GCS | 0.785 | a multipart upload: 0.951 | 0.851x |
| disk → disk | 0.092 | the disk read and written at once: 0.094 | 0.979x |
| GCS → disk | 0.176 | `O_DIRECT` writes: 0.175 | 1.006x |
| HBM → disk | 0.180 | `O_DIRECT` writes: 0.175 | 1.029x |
| peer host → pinned | 18.9 | plain TCP: 18.1 | 1.025x |
| peer host → pageable | 21.2 | plain TCP: 18.1 | 1.105x |
| peer host → HBM | 20.7 | plain TCP: 18.1 | 1.078x |
| peer host → disk | 0.182 | `O_DIRECT` writes: 0.175 | 1.04x |
| peer HBM → pinned | 21.1 | plain TCP: 18.1 | 1.102x |
| peer HBM → pageable | 21.2 | plain TCP: 18.1 | 1.107x |
| peer HBM → HBM | 20.5 | plain TCP: 18.1 | 1.071x |
| peer HBM → disk | 0.182 | `O_DIRECT` writes: 0.175 | 1.04x |

† Below the release bar for pageable → HBM: at least 75 GB/s and at least 0.8x tpu-xfer's pinned →
HBM. See "Known limits".

The baselines: the `jax.device_put` loop puts 32 MiB at a time from `pinned_host` memory, 2 in
flight a chip; ranged GETs are 16 MiB, 512 in flight, through one client; plain TCP is 32 streams,
one Python thread each, timed once 8 GiB have already landed on the same streams. Plain TCP timed
from its first connect ran at 13.1 GB/s in the same job.

## Known limits

- **Pageable → HBM runs at about 0.69–0.73x of pinned → HBM:** about 80 GB/s against 111 on a v5p
  host (77–81 GB/s on the two hosts measured), below the release bar of 0.8x. The source buffer
  sits in one socket's memory. That socket serves every read of the copy into the pinned ring, and
  also the ring's writes and DMA reads for the two chips attached to it: about two bytes of memory
  traffic for each byte moved, which bounds the rate. Where the rate matters, keep the source in
  pinned memory.
- **GCS → HBM runs at 4.5 GB/s, 0.42x a direct read of the object into host memory** (10.9 GB/s).
  The ring's 16 slots of 64 MiB are each read as 4 GETs of 16 MiB, so the ring keeps 64 GETs in
  flight, against 512 for a direct read.
- **GCS writes run at 0.69–0.79 GB/s, 0.68–0.85x a raw multipart upload of the same bytes** (0.95
  GB/s): pinned → GCS 0.69 (0.68x), pageable → GCS 0.79 (0.85x). The cause is not yet diagnosed.
- **A cross-host request on v5p runs at 19–21 GB/s on streams that have just carried traffic, and
  at about 13 GB/s on streams that are new or have been idle for a few seconds.** Every TCP flow on
  these pods ramps up over its first second or so, plain TCP included: 18.1 GB/s once its streams
  carry traffic, 13.1 timed from the first connect.
- **TCP is the only network transport.** There is no RDMA backend, and no `ici` transport for HBM
  → HBM within a slice. HBM → HBM on one host is not supported.
- **No ring route ends in an object.** An object is written in one upload, so HBM → GCS, disk → GCS
  and GCS → GCS are refused. Each takes two requests, through host memory.
- **No disk or GCS at a peer.** Grants cover memory only. A peer's file is two requests: the peer
  loads it into its memory, and this host reads that memory.
- **No WRITE into a peer's HBM.** The peer reads instead. A grant of device memory is one read over
  TCP.
- **No shared memory between processes on one host:** they use loopback TCP.
- **A tcp read's cost per descriptor grows with the descriptors in a request:** about 26 µs a
  descriptor at 2,048 descriptors of 64 KiB on v5p, about 79 µs at 32,768. The read makes one
  blocking wait for each descriptor's arm, all at once, each on a stream of its own. The `memcpy`
  path stays at about 3 µs a descriptor. Prefer fewer, larger descriptors.
- **In a read of copies, a slow source that stays live holds back the other sources.** A failed
  source is dropped at once. A slow one is not.
- **`tpu_xfer_jax` runs with one JAX stack only:** `jax` and `jaxlib` 0.12.1, and `libtpu`
  0.0.53.1.
- **Linux x86_64 and CPython 3.12–3.13 only.**
- **No compatibility across wire versions:** agents of different wire versions refuse each other.
- **Unstable API:** it may change before 0.1.

## Backlogged features

| Feature | Status | Notes |
|---|---|---|
| `ici` transport | Not started | HBM → HBM within a slice, over the inter-chip interconnect |
| RDMA backend | Not started | One-hop HBM → remote HBM where the platform exposes RDMA. The TPU hosts measured here show no RDMA device |
| Shared-memory backend | Not started | Two processes on one host at memcpy rates, or with no copy at all, in place of loopback TCP |
| Peer segment store with a write-behind queue | Not started | KV segments held at a peer and written back to an object store in the background |
| Warm-up arm | Proposed | Each chunk server keeps a warm-up arm, so a pair's TCP streams reach line rate before the first real pull |
| io_uring disk backend | Not started | Would replace the disk backend's thread pool if it falls short of raw disk rates |
| C ABI | Not started | A C header over the agent, for runtimes outside Rust and Python |
| More GETs in flight for GCS → HBM | Not started | A ring whose source is an object keeps about 512 GETs in flight, as a direct read does, by cutting each 64 MiB chunk into 32 GETs of 2 MiB. Today the ring keeps 64 GETs of 16 MiB in flight and runs at 0.42x a direct read. First, measure raw GETs of 2 MiB, to see whether GETs that small reach the rate of 16 MiB GETs |
| Split-ring routing for pageable sources | Not started | For a chip on the source's socket, every other chunk of a pageable → HBM request goes through the ring on the other socket, so that each socket carries about 1.5 bytes of memory traffic for each byte moved, not 2. The predicted ceiling is 118–126 GB/s, above pinned → HBM's 111; it has not been measured |
| Arm-ready-ordered tcp pulls | Not started | A tcp read's cost per descriptor flat in its descriptors. Today a read waits for every descriptor's arm at once, each wait on a stream of its own: about 26 µs a descriptor at 2,048 descriptors on v5p, 79 µs at 32,768. Bounding the waits at once to the read's streams makes it flat (11–13 µs a descriptor from 256 to 32,768 descriptors on a CPU host), but a bound on waits that block can deadlock against a lender that arms in its own order, as a lent ring does once its slots are full. A bound free of deadlock needs pulls started in the order the arms come, from a watch of the read's arms, or an arm query that neither blocks nor holds a stream, behind a wire bump. A watch is sent again for the arms still pending, so a grant armed one descriptor at a time costs O(pending²) bytes of watches |
| Backend capability flags and a versioned backend ABI | Partly done, after 0.0.1 | Flags a caller can query for what each backend does (as NIXL's backends report remote, local, notification and cancel support), and a version of the `Backend` trait and the Python backend protocol that `add_backend` checks for an exact match, so that a backend built for another version is refused at once. Today a backend declares only the memory-kind pairs it moves and whether it lends to peers, a segment store reports its capabilities (`caps`), a peer's metadata says whether it answers watches of arms, and only the wire between agents is versioned with an exact match (`WIRE_VERSION`) |
| Strided descriptor lists | Not started, after 0.0.1 | One descriptor for blocks of one size at a fixed stride, the shape of paged KV, planned as one entry rather than one per block: llm-d found that the cost per descriptor dominates at 10k descriptors, and a tcp read's cost per descriptor here grows with the number of descriptors. Today descriptors that follow on from each other on both sides are coalesced into one run, on ring routes and in the `memcpy` backend, but blocks with gaps between them stay one descriptor each |
| Cost estimate per backend | Partly done, after 0.0.1 | An optional estimate of a move's cost from each backend, for the planner to choose between the backends and routes of a pair. Today the `route` module estimates the cost of routes the caller defines, from static figures and observed rates, but backends give no estimate, and the planner takes the last added backend that moves the pair |
| One telemetry schema | Not started, after 0.0.1 | One schema for every exporter, with latency histograms and a trace id per transfer, so that a slow transfer can be followed across agents and backends. Today the counters come in separate shapes and nothing exports them: `Agent.stats()`, each request's report, and `HbmBackend.counters` and `.timings` |
| Benchmarks in two layers | Partly done, after 0.0.1 | A raw sweep of each pair and backend over sizes and descriptor counts, and a benchmark sized from a model's KV blocks, layers and batch, as NIXL splits NIXLBench and KVBench. Today the `chunk_diag` example sweeps the TCP chunk transport against plain TCP on one host; nothing sweeps the other backends or sizes a run from a model |

## Contributing

Contributions are welcome. `CONTRIBUTING.md` says how to build and test the code, what a pull
request needs and how pull requests merge. Report a vulnerability privately, as `SECURITY.md`
describes.

## How to cite

If you use tpu-xfer in research or in a published system, please cite it. `CITATION.cff` in this
repository has the citation metadata, and `NOTICE` has the attribution notice. The entry below
takes its author from `CITATION.cff`.

```bibtex
@software{tpu_xfer,
  title   = {tpu-xfer: A Data-Movement Library for TPU Hosts},
  author  = {<Author One> and <Author Two>},
  version = {0.0.1},
  url     = {https://github.com/salaki/tpu-xfer},
  year    = {2026},
}
```

## License

Licensed under the Apache License, Version 2.0. See `LICENSE`. The licenses of the Rust crates
the `tpu_xfer` extension links are in `THIRD_PARTY_LICENSES`.

## Acknowledgements

The agent, registration, descriptor-list and notification model follows NIXL, the NVIDIA Inference
Xfer Library. tpu-xfer is built on tokio, object_store, PyO3, maturin, crc32c, numpy and JAX. We
thank their authors and maintainers.
