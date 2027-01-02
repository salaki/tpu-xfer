# tpu-xfer

[![PyPI tpu-xfer](https://img.shields.io/pypi/v/tpu-xfer?label=tpu-xfer&cacheSeconds=3600)](https://pypi.org/project/tpu-xfer/)
[![PyPI tpu-xfer-jax](https://img.shields.io/pypi/v/tpu-xfer-jax?label=tpu-xfer-jax&cacheSeconds=3600)](https://pypi.org/project/tpu-xfer-jax/)
[![crates.io](https://img.shields.io/crates/v/tpu-xfer?cacheSeconds=3600)](https://crates.io/crates/tpu-xfer)
[![docs.rs](https://img.shields.io/docsrs/tpu-xfer?cacheSeconds=3600)](https://docs.rs/tpu-xfer)
[![CI](https://github.com/salaki/tpu-xfer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/salaki/tpu-xfer/actions/workflows/ci.yml)
[![Python versions](https://img.shields.io/pypi/pyversions/tpu-xfer?cacheSeconds=3600)](https://pypi.org/project/tpu-xfer/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/salaki/tpu-xfer/blob/main/LICENSE)
[![Status: 0.x](https://img.shields.io/badge/status-0.x-orange)](https://github.com/salaki/tpu-xfer#known-limits)

**tpu-xfer moves large buffers (checkpoints, model weights, KV caches) between TPU HBM, host
memory, local disk, GCS and other hosts, as checked, pipelined transfers inside your own process.**
On a TPU host, bytes get into and out of HBM through host memory, and reach other hosts through the
NIC. Done by hand, a move such as GCS → HBM, or one host's weights → many hosts, is a chain of
copies, each waiting for the one before it. tpu-xfer plans the whole chain as one request and runs
its hops in parallel, aiming at the rate of the path underneath: the DMA engines, the NICs, the disk
or the object store. The pairs where it falls short are listed under [Known limits](#known-limits).
For Python (an abi3 wheel) and Rust.

## Why tpu-xfer

- **One model for every place.** Register memory once: pageable or pinned host memory, files,
  objects (GCS, gRPC key-value servers, local directories) and TPU HBM. A request names a source and
  a destination, and the library picks the route for that pair.
- **Every byte checked.** By default each descriptor's CRC-32C is taken as its bytes land, and for
  HBM a device checksum is taken in the program that writes them. A mismatch fails the request and
  names the descriptor.
- **No daemon.** An agent runs inside your process. Nothing is deployed, and a request, planned once
  and posted any number of times, allocates, maps and connects nothing per post.
- **Pipelined multi-hop.** A pair that no single backend moves (disk → HBM, GCS → HBM, a peer's HBM
  → HBM) runs in chunks through rings of pinned host memory, so that the hops overlap.
- **Across hosts.** Each chunk is striped over many TCP streams, and over both NICs on two-NIC
  hosts. A peer reads only what a grant allows: a random token, a use count and a deadline.
- **NIXL-shaped.** It follows NIXL's agent, registration, descriptor and notification model, and
  targets TPU hosts and JAX: metadata and grants that you carry between agents, and asynchronous
  requests with completion, cancel, deadlines and notifications.
- **Python and Rust.** Every wait in Python releases the GIL, and the core package imports no jax.
  The HBM client is a second package, `tpu-xfer-jax`, pure Python over JAX.
- **Extensible.** A Rust `Backend` trait or any Python object that follows the backend protocol adds
  a memory-kind pair, and a transform stage decodes zstd, or runs your own Rust transform, as bytes land.
- **Measured, with the misses listed.** Every supported pair was timed against the raw path for the
  same bytes in the same TPU v5p job, and again between two v7x hosts and between two v6e hosts, and the rates of the newer
  features are given for v5p, v6e and v7x ([Performance](#performance)). The pairs and features that
  fall short are in [Known limits](#known-limits).

## When to use it, and when not

Use it when:
- you load checkpoints or weights from disk, GCS or another host into TPU HBM, or write them back,
  and want one checked path in place of a hand-written loop of `jax.device_put`, threads and copies;
- you move buffers between TPU hosts (weights to many hosts, a KV cache from one engine to another)
  and want the transfer verified end to end;
- you want a library inside the serving or training process, with no service to run.

Know before you adopt it:
- **Linux x86_64 and CPython 3.12 or 3.13 only.** The wheel is `manylinux_2_28_x86_64`.
- **HBM moves need the exact JAX stack:** `jax` and `jaxlib` 0.12.1, and `libtpu` 0.0.53.1 on a TPU
  host. `tpu_xfer_jax` raises `ImportError` on any other version. Host memory, disk, GCS and peers
  need no jax.
- **TCP is the only network transport.** There is no RDMA backend and no ICI transport. The v5p
  and v6e pods measured have one NIC per host, and a cross-host request ran at 19–21.5 GB/s on warm streams on v5p
  and at 18.1–20.5 GB/s on v6e ([Known limits](#known-limits)). A v7x host has two NICs: a read of a peer's host memory ran at
  46.8 GB/s between two of them when its descriptors were 1 GiB, and at 26.7 GB/s when they were
  64 MiB with no window ([Performance](#performance)).
- **Some pairs are slower than the raw path:** pageable ↔ HBM, GCS → HBM and GCS writes. Each is
  listed, with its numbers, under [Known limits](#known-limits).
- **It moves bytes and does not schedule them:** there is no discovery or cluster service, and the
  caller carries metadata and grants between processes. It is not a collective-communication library.
- **Before 1.0, a minor version may change the API** (0.1 to 0.2, not 0.1.0 to 0.1.1), and agents
  of different wire versions refuse each other.

## Contents

- [Install](#install) and [Quick start](#quick-start)
- [Purpose](#purpose) and [Usage in brief](#usage-in-brief)
- [Installation details](#installation-details): versions, what the HBM client relies on, building
  from source, crate features
- [API](#api): Python `tpu_xfer`, Python `tpu_xfer.dist`, Python `tpu_xfer_jax`, Rust crate `tpu_xfer`,
  usage rules
- [Features](#features) and [Supported pairs](#supported-pairs)
- [Experimental backends](#experimental-backends)
- [Performance](#performance), [Known limits](#known-limits) and [Backlogged features](#backlogged-features)
- [Contributing](#contributing), [How to cite](#how-to-cite), [License](#license)

For coding agents that use the library: [Usage in brief](#usage-in-brief) lists the rules that break
code when missed, and [`llms.txt`](https://github.com/salaki/tpu-xfer/blob/main/llms.txt) indexes this README.
To change the library, see [`AGENTS.md`](https://github.com/salaki/tpu-xfer/blob/main/AGENTS.md).

## Install

Requirements:
- Linux on x86_64 (the wheel is `manylinux_2_28_x86_64`);
- CPython 3.12 or 3.13;
- for the crate, Rust 1.99.1 or later (its `rust-version`);
- for HBM moves, a TPU host with exactly the JAX stack below.

The Python packages are on PyPI and the crate is on crates.io:

```sh
pip install tpu-xfer                 # host memory, disk, GCS and peers; no jax
pip install "tpu-xfer-jax[tpu]"      # adds HBM moves on a TPU host (brings jax, jaxlib, libtpu)
pip install tpu-xfer-jax             # the HBM client on a CPU host, for tests (no libtpu)
```

```toml
# Cargo.toml
[dependencies]
tpu-xfer = { version = "0.1.1", features = ["gcs"] }
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

Which package to install for each need:

| Need | Install | Import |
|---|---|---|
| Moves between host memory, files, GCS and peers' host memory, from Python | `pip install tpu-xfer` | `tpu_xfer` |
| Moves to and from TPU HBM as well, on a TPU host | `pip install "tpu-xfer-jax[tpu]"` | `tpu_xfer`, `tpu_xfer_jax` |
| Tests of HBM code on a CPU host | `pip install tpu-xfer-jax` | `tpu_xfer`, `tpu_xfer_jax` |
| Moves between host memory, files, GCS and peers' host memory, from Rust | `tpu-xfer` (feature `gcs` for GCS) and `tokio`, as in the `Cargo.toml` above | crate `tpu_xfer` |

To build the packages yourself instead, see [From source](#from-source) and
[From a commit of the repository](#from-a-commit-of-the-repository).

## Quick start

The first program needs no TPU and no jax. CI runs these programs on CPU.
`python/tests/test_readme.py` runs the Python ones, the disk → HBM one with a file of its own and
CPU's stand-in for the pinned import, and says how it checks every other block of this README. The Rust one is `examples/quick_start.rs`
(`cargo run --example quick_start`), which `tests/readme_quick_start.rs` runs and compares with
the block here.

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
agent.add_backend(xjax.HbmBackend())  # before the pools: it allocates them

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
    // One piece: `descs()` is one descriptor over the region, and no descriptor may cross a piece.
    let pool = dst.alloc_pinned(64 << 20, 64 << 20, None, None)?;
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

## Usage in brief

Which package to install for each need is in [Install](#install), and the versions and the other
ways to install are in [Installation details](#installation-details).

The crate's own backends move no HBM: the HBM backend is `tpu_xfer_jax`'s, in Python.

The rules that break code when missed:
- **Add the HBM backend before allocating pinned memory.** Call
  `agent.add_backend(tpu_xfer_jax.HbmBackend())` first, then `alloc_pinned(..., device=d)`.
  Before the backend is added, `device` has no effect: the pool is the agent's own memory, and
  its moves to and from HBM take one more host copy, through a ring. So does a pool allocated
  with no `device`.
- **No descriptor may cross a piece of pinned memory.** A request with one is refused with
  `Invalid` ("crosses a ...-byte piece"). Python's `Region.descs()` cuts its descriptors at the
  pieces. Rust's `Region::descs` is one descriptor over the whole region: give the pool one
  piece, as the Rust quick start does, or cut the descriptors with `Region::desc`.
- **A request has one post in flight at a time.** Posting it again before the earlier post has
  ended raises `Busy`. Plan one request for each move that runs at once.
- **A grant is one read within 30 s by default.** A second read, or a read past the grant's
  deadline, is refused with `Revoked`. Python's `expose` takes `uses` and `deadline_s`, Rust's
  takes them in `ExposeOpts`.
- **An agent that peers in other processes read from or write into needs `listen`**
  (`"ip:port"`; port 0 picks one). Without it, the agent serves no grants to other processes.
- **New or idle TCP streams run slower for their first second on v5p and v6e.** Call `agent.warm_up(peer)`
  right before a read whose first seconds matter: it opens the streams as `connect` does and then
  carries traffic over them, and the streams are as slow again after about 2 s of idle. On v5p it
  raised a first pull from 11.3 to 18.6 GB/s and on v6e from 10.1 to 17.7; on v7x it made no difference beyond the noise
  ([Known limits](#known-limits)).
- **Open a broadcast's links before its first large payload.** A relay reads from a source over
  the streams that `load_remote` opens in the background, so the first chunk between two hosts
  that have carried no traffic waits for them: on v5p it took 2.1–3.1 s, against 0.03–0.1 s
  between the same hosts later, and the first round of a 3-hop chain of 16 GiB took 3.4–4.6 s,
  against 1.3–1.6 s. Call `agent.connect(peer)` for each peer a node reads from before the
  broadcast, or `agent.warm_up(peer)` right before it; whether `connect` alone removes the wait
  has not been measured.
- **A device region is a 1-D uint32 array of whole 4 KiB pages,** each addressable shard of it;
  `register_device` refuses anything else with `Invalid`. Reshape or bitcast the array on the
  device. A move into a device region replaces the region's array: read the bytes from
  `region.owner.array`, not from the array that was registered.
- **`tpu_xfer_jax` imports only with `jax` and `jaxlib` 0.12.1 and, where it is installed,
  `libtpu` 0.0.53.1,** exactly. Any other version raises `ImportError`, naming each package, the
  version found and the version required.
- **On a CPU host, `HbmBackend` needs an `import_pinned`.** CPU jax has no import of host memory
  as a `pinned_host` array without a copy, so tests give the backend an `import_pinned` that
  copies the slot, as `python/tests/test_tpu_xfer_jax.py` does.

Where the rest is: [Quick start](#quick-start) for whole programs, which CI runs on CPU;
[API](#api) for every class, function and Rust item; [Usage rules](#usage-rules-011) for memory
lifetimes and overlapping descriptors; [Supported pairs](#supported-pairs) for what moves in one
hop and what goes through a ring; [Known limits](#known-limits); and
[docs.rs](https://docs.rs/tpu-xfer) for the crate's documentation.

## Installation details

### Versions

The versions are pinned, and every dependency is a public release, from PyPI or crates.io:

| What | Version | Pinned by |
|---|---|---|
| `tpu-xfer`, `tpu-xfer-jax` | 0.1.1 | `Cargo.toml` and each package's `pyproject.toml` |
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
- **The pinned memory a device moves is jax's own, allocated for that device.** The HBM backend
  allocates each device's pools and rings as `pinned_host` arrays of that device, each the output
  of a `jax.jit` program of no input, `jax.lax.empty` to a sharding of
  `memory_kind="pinned_host"` (`empty_pinned`), so that no host bytes are copied into it; on a
  TPU, jax lowers `jax.lax.empty` to XLA's `AllocateBuffer`. The host reads and writes the arrays
  at their `jax.Array.unsafe_buffer_pointer()`. The client maps no memory for DMA itself, and
  calls no jaxlib binding.
- **A slot of such an array is imported without a copy, on the device that allocated the array
  only.** `jax.dlpack.from_dlpack(..., copy=False)` imports host memory offered as DLPack's
  `kDLTPUHost` (20 in DLPack's `dlpack.h`) as a `pinned_host` array of the device named; jax
  0.12.1's changelog describes the `kDLTPUHost` import. Own-device imports only, as measured on a
  v5p host on 19 December 2026 under each of libtpu's `pinned_host` allocation modes: a device imports a
  whole array, its first page and a page inside it, and moves in place both ways through the
  import; every other device of the host refuses the same slots ("data must be already DMA mapped
  for the given location"), and a larger premapped buffer changes nothing. So the client imports
  a slot only on the device whose `pinned_host` array holds it, and asserts it. A move between a
  device and pinned memory allocated for another device, or not allocated by the backend, runs
  through a ring that the backend allocated for the device: one more host copy, with no import
  across devices. The same measurement found that `jax.device_put` of one device's import into
  another device's HBM works but runs at 2.5–2.9 GB/s, against 26.3–26.6 GB/s into the same
  device's (64 MiB puts).
- **A move out of a device lands in its slot itself.** The client copies a region's words into
  its slot, imported as above, by a `jax.jit` program that donates the slot (`donate_argnums`)
  and returns a `pinned_host` array of its shape (`out_shardings`; jax's "Memory spaces and host
  offloading" guide). On a TPU, XLA aliases the output to the donated slot, so the DMA writes the
  slot and no host copy follows. Donation only allows the alias, so the client checks each
  output's address: where it is not the slot, as on CPU, the output is copied into the slot and
  counted in `HbmBackend.counters["slot_copies"]`.
- **A `pinned_host` array's buffer pointer is a host address.** `jax.Array.unsafe_buffer_pointer`
  is declared on `jax.Array`. The agent's pools and rings are the memory at that address, and the
  client compares it with a slot's address and copies out of the memory at that address.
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

### Crate features

| Feature | What it enables |
|---|---|
| `gcs` | the `object` backend: objects of GCS and of local directories |
| `fake-gcs` | `object::fake`, an in-process fake GCS for tests (implies `gcs`) |
| `grpc` | `grpc://` objects: the keys of key-value servers of TensorStore's gRPC protocol, and `object::grpc::GrpcServer`, which serves registered host memory (implies `gcs`) |
| `fake-grpc` | `object::grpc::fake`, an in-process fake gRPC key-value server for tests (implies `grpc`) |
| `python` | the PyO3 bindings; only the wheel's build enables it (implies `gcs` and `grpc`) |

The crate needs a tokio runtime: an `Agent` is made within one and runs its tasks on it.

## API

### Python: `tpu_xfer`

Every call that waits releases the GIL.

The package ships type stubs (`py.typed`; the extension's are `_native.pyi`).

| Name | Kind | Description |
|---|---|---|
| `Agent(name, listen=None, max_posted=1024, threads_per_node=24, tcp_streams=None, memcpy_part_bytes=4 MiB, chunk_crc=True, nics=None, runtime_workers=None, ring_slots_per_device=2, tcp_window_bytes=None)` | class | One per process: registers memory, grants peers access to it, and plans requests. With `listen` (`ip:port`) it serves its grants and takes writes. `runtime_workers` sets the worker threads of the runtime the process's transfers run on, which the first agent starts (by default `network()["runtime_workers"]`). `ring_slots_per_device` sets the slots of the agent's rings per device a ring serves (each of the HBM backend's rings serves one device), at least the moves the HBM backend keeps in flight per device. `tcp_window_bytes` bounds the bytes the agent has pulled from one peer over tcp and not landed, over all its reads (at least 1 KiB; by default no bound): a pull asks the peer for the bytes of a part of itself only once the window has room, in the order the peer's arms are made, and a descriptor longer than the window is pulled in parts of at most the window, one after the other |
| `Agent.name`, `Agent.stats()` | property, method | The agent's name; its age, TCP streams, the most peers its tcp reads pull from at once (`tcp_sources`), bytes and rates per NIC, memcpy parts, CRC time and stripes asked for again (`tcp_retries`) |
| `Agent.alloc_pinned(nbytes, piece_bytes=512 MiB, numa=None, device=None)` | method | Pinned host memory in pieces, bound to a NUMA node (by default, the TPUs' node) and faulted in there. Once an HBM backend is added, the memory for a `device` given (a jax device) is a `pinned_host` array that the backend allocates for that device (the region's `owner`), placed on the node and in huge pages as the agent's own memory is, as far as the kernel moves the pages jax faulted in: it moves to and from that device in one hop, and to and from other devices through a ring. Without a `device` it is the agent's own memory, which moves to and from devices through a ring |
| `Agent.register_host(buffer)` | method | Registers a C-contiguous buffer of pageable memory in place; a read-only buffer is a source only |
| `Agent.register_host_ptr(address, nbytes, owner, pinned=False, piece_bytes=None)` | method | Registers host memory that `owner` keeps alive, such as another library's pinned buffer. The HBM backend moves none of it directly: its moves to and from HBM run through a ring |
| `Agent.register_file(path, nbytes, direct=False, write=False)` | method | Registers a file; `direct` for `O_DIRECT`, `write` to create and grow it |
| `Agent.register_object(url, nbytes=None)` | method | Registers an object (`gs://bucket/key`, `grpc://host:port/key`, or a path in a local directory); a looked-up object is read at its generation, which GCS and gRPC servers report |
| `Agent.register_objects(urls, nbytes=None)` | method | `register_object` of each url, looked up at once: the keys of many servers that one request reads. `nbytes` is a size, or None, for each url |
| `Agent.register_device(array, nodes=None, backend=None)` | method | Registers each addressable shard of a 1-D uint32 jax array as a device region |
| `Agent.add_backend(backend)` | method | Adds a Python backend (for example `tpu_xfer_jax.HbmBackend`) for the memory-kind pairs it declares |
| `Agent.local_meta()`, `Agent.load_remote(meta)` | method | This agent's metadata as bytes; a `Peer` from a peer's metadata |
| `Agent.connect(peer, timeout_s=30.0)` | method | Opens the streams to a peer ahead of the first request |
| `Agent.warm_up(peer, bytes_per_stream=1 GiB, seconds=1.0, timeout_s=30.0)` | method | Brings the streams to a peer up to speed before the first request: opens them, then takes the peer's warm-up arm over each (zeros, discarded) until a stream has carried `bytes_per_stream` bytes or `seconds` have passed, checked between requests of 8 MiB, so each stream carries at least one. Returns `{"bytes", "seconds", "streams"}`. The bytes are in no stats, and no grant notices them. A peer of this process needs none |
| `Agent.expose(descs, deadline_s=30.0, uses=1, write=False, pending=False)` | method | A `Grant` of `uses` reads (or writes) of a descriptor list; a `pending` grant is readable per descriptor as each lands |
| `Agent.landed(grant, descs, sums=None)` | method | Arms descriptors of a pending grant whose bytes have landed |
| `Agent.expose_pending(sizes, deadline_s=30.0, uses=1, via=None)` | method | A grant of descriptors with no memory behind them yet; `land` binds and arms each |
| `Agent.land(grant, i, desc, sum=None)` | method | Binds descriptor `i` of a pending grant to memory holding its bytes, and arms it |
| `Agent.withdraw(grant, descs)` | method | Takes armed descriptors back; returns once no read uses their memory |
| `Agent.revoke(grant)` | method | Ends a grant |
| `Agent.request(src, dst, deadline_s=30.0, verify="sums", notify=None, chunk_bytes=None, ring=None, have=None, source_stall_s=None, transform=None)` | method | Plans a `Req` between two sides: a `DescList`, `Remote`, `Remotes` or (source only) `Copies`. `verify` is `"sums"` (each sum checked as its bytes land, a mismatch failing the request), `"none"`, or `"deferred"` (no sum compared: the report's `sums` hold each destination descriptor's landed sum and expected one). `transform="zstd"` decodes each source descriptor into the destination descriptor of the same index |
| `Agent.notifications()` | method | The agent's `Notifications` queue |
| `Region` | class | A registered region: `id`, `nbytes`, `kind`, `address`, `owner`, `numa_node()`, `desc(offset, nbytes, crc32c=None, device_sum=None)`, `desc_strided(offset, nbytes, stride, count)`, `descs(offset=0, nbytes=None, chunk_bytes=None)` |
| `Desc` | class | `count` blocks of `block_nbytes` at `offset + i * stride` of a region (`count` is 1 for a plain descriptor; `nbytes` is the bytes of every block), with an optional `crc32c` or `device_sum` on a plain one; `with_sum()` returns a copy with a sum |
| `DescList(descs)` | class | Descriptors of one memory kind, in order; supports `len`, indexing, iteration and `+` over its descriptors, and `nbytes` and `nblocks` over their blocks |
| `Peer` | class | Another agent, from its metadata; `name` |
| `Grant` | class | A peer's leave to read or write a descriptor list; `to_bytes()`, `Grant.from_bytes(b)`, `nbytes` |
| `Remote(peer, grant)` | class | A request side: one peer's grant |
| `Remotes([(peer, grant), ...])` | class | A request side: several peers' grants, read at once as one list, striped across the peers |
| `Copies([...])` | class | A request source: copies of one list held by several peers, shared among them; a descriptor is read again from another copy if its copy fails or it lands corrupt |
| `Req.post()` | method | Starts a planned request; raises `Busy` past the agent's admission limit, or while the request has a post in flight |
| `Posted.status()`, `Posted.wait(timeout_s=None)`, `Posted.cancel()` | method | Progress; the report once every byte has landed and checked; cancel. The report holds `bytes` landed, `source_bytes` read, and of a deferred request `sums`, per destination descriptor `{"desc", "got", "expected"}` |
| `mismatches(report)` | function | The entries of a deferred request's `report["sums"]` whose descriptor landed with a sum other than its expected one |
| `Posted.copies()`, `Posted.copies_watch()`, `Posted.fail_source(source, why)` | method | For a read of copies: per-descriptor progress, a watch of it, and failing a source at once |
| `CopiesWatch.state()`, `CopiesWatch.changes()`, `CopiesWatch.changed(timeout_s=None)` | method | The state of a read of copies, what changed since the last `changes()` (built with the GIL held only for the change), and a wait for its next change |
| `Notifications.try_recv()`, `Notifications.recv(timeout_s=None)` | method | The next `(peer, bytes, verified)` that a peer sent with a request that landed; of a write into a write grant, `verified` lists the indices of the grant's descriptors whose landed bytes matched their sums, else it is empty. Code that unpacked `peer, data = notifications.recv()` unpacks `peer, data, verified = notifications.recv()`, or `peer, data, *_ = ...` |
| `GrpcServer(listen="127.0.0.1:0")` | class | Serves host regions as the values of keys, read-only, for peers to read as `grpc://host:port/key` objects: `address`, `publish(key, region, offset=0, nbytes=None)` (in place; returns the key's version, which is its generation; the caller writes none of those bytes until `withdraw` has returned for the key, or a later `publish` of it has and the reads of the earlier value have ended), `withdraw(key)` (waits for the reads of the key's value to end; whether it was served). Dropping the server stops it |
| `DeviceBuffer(array)` | class | The owner of a device region: its single-device array, replaced by each landing |
| `Batch`, `Span`, `RemoteSpan`, `Completion` | class | What a Python backend is given: a batch of `(src, dst)` moves (and `deferred`, whether the agent compares none of its sums), and the handle on which it reports bytes landed, sums and its end |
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
| `TransformError` | a request's transform failed on a descriptor, whose index is the error's `desc` |
| `IoError`, `NotFound` | an I/O error; a file or object that is not there |
| `PeerFailed`, `BackendError` | the peer failed; a backend failed |
| `WireMismatch` | a peer runs another wire version of the library |
| `Conflict`, `Unavailable`, `Denied` | segment stores: a put of other bytes under an existing key; a failure worth retrying; refused credentials |

### Python: `tpu_xfer.dist`

Broadcast, scatter and many-to-many, built from the agent's grants and reads. The module runs no
thread, port or channel of its own: a broadcast's plan is a state machine whose orders and events
are JSON the caller carries between processes (`examples/broadcast_tree.py` is the whole loop).
A value that travels is a dataclass with `to_dict`/`from_dict` and `to_bytes`/`from_bytes`; an
event, an order or a report is a dict whose `kind` names its variant, with durations in seconds
and bytes as hex.

| Name | Kind | Description |
|---|---|---|
| `Chunks(lens, content="")`, `Chunks.even(total, chunk_bytes=128 MiB, content="")` | class | The payload's chunk grid, the same on every node: the unit in which a broadcast is pipelined, checked and repaired. `content` is the caller's fingerprint of the payload |
| `PeerSpec(id, meta=b"", place=[], have=[], leaf_only=False)` | class | A peer of a broadcast: its agent's `local_meta()`, where it is (coarse to fine, so that an edge stays inside the longest shared prefix), the chunks it already holds, and whether it is never given children |
| `Tree.chain(n)`, `.star(n)`, `.fan_out(n, k)`, `.host_first(peers, k)`, `.grouped(peers, k)`, `.children(i)`, `.depth(i)`, `.height()` | class | Who each peer reads from at the start: a chain, a star, a heap-ordered tree of fan-out `k`, a tree that keeps edges inside a shared `place` prefix first, or one that enters each group of `place` (an engine of `["zone", "engine", "host"]`) by one edge. A tree is data: `Tree(parent)` takes any forest |
| `Layout(chunks, peers, tree, fan_out)`, `.reads()`, `.add_peer(p, starved=())`, `.remove(id)` | class | The topology of a broadcast, with the placement of a late joiner, a replacement holder or a replacement root |
| `relay(agent, params, dest)`, `relays(agent, id_prefix)` | function | Starts one peer's side of a broadcast over `dest`, one host descriptor per chunk in the process's own memory; lists a process's relays by broadcast id. A relay checks every chunk, so its agent must take the CRC-32C of bytes as they land (`chunk_crc`, on by default); a root of kind `held` holds every chunk, whatever its `have` says |
| `RelayParams`, `RelayInfo` | class | What a plan tells a process to start a relay with; what `relays` reports of a relay: state, chunks held, sources and open edges |
| `Relay.add_source(source, peer, grant)`, `.drop_source(source, why)`, `.open_edge(child)`, `.close_edge(child)`, `.land(chunk, crc32c=None)`, `.commit()`, `.fail(why)`, `.watch()`, `.wait()`, `.close()` | class | A relay reads from its sources, arms each chunk for its children once it has landed and been checked, and reports what happens as events. `land` and `commit` are of a root whose bytes the caller lands: `commit` is refused, naming the first chunk not landed, until every chunk has, and the last chunk is armed for children only then. `fail` ends a relay of any kind and revokes its edges. `drop_source` of a source that has failed already is not an error. The report's `bytes` are those landed from sources, its `egress` the bytes armed for each child, and its `phases` when bytes landed, held chunks were summed and chunks were armed for children, as seconds from the start with the CRC-32C seconds taken; the logger `tpu_xfer.dist` writes one such line for each relay at debug level, the first time its report is read |
| `Broadcast(id, chunks, peers, tree, root, opts=None)`, `.start()`, `.on_event(peer, event)`, `.on_grant(holder, child, grant)`, `.add_peer(p)`, `.mark_suspect(peer)`, `.cancel(peer=None)`, `.report()`, `.snapshot()`, `Broadcast.resume(snapshot, survey)` | class | The coordinator's plan: events in, orders out, no I/O. `add_peer` brings in a late joiner, a replacement holder or a replacement root; a coordinator that died is replaced by `resume` from a snapshot and a survey of the nodes |
| `BroadcastOpts(fan_out=2, repairs_per_holder=2, max_sources=4, stall=None, deadline=3600.0)` | class | How a broadcast repairs and times itself. `stall` (seconds) fails a source that has landed nothing for that long while another source is live, so it must be longer than a source takes to land its first chunk; a relay never fails its last live source for a stall. `deadline` closes each relay that long after it starts |
| `scatter(agent, id, parts, timeout=600.0, uses=1, pending=False)`, `ScatterOffer` | function, class | One source offers a different descriptor list to each peer; with `pending`, a peer reads each descriptor only once `agent.landed` arms it |
| `exchange(agent, id, me, n, concurrency)`, `Exchange.offer(to, descs, timeout=600.0, uses=1, pending=False)`, `.pull(source, peer, grant, into)`, `.run()`, `Exchange.schedule(n, me)` | function, class | Many-to-many: each node offers a part to every other and pulls its own, with at most `concurrency` reads in flight. A failed pair is reported, and the rest complete. Each pull has a deadline of 600 s from its post, whatever the life of its grant |

### Python: `tpu_xfer_jax`

| Name | Kind | Description |
|---|---|---|
| `HbmBackend(thread_name=..., puts_in_flight=2, h2d_in_flight=2, import_pinned=import_pinned)` | class | The `hbm` backend: pinned host memory to and from HBM, as batched memory-kind `jax.device_put`s on a thread of its own; pass it to `Agent.add_backend` before allocating the agent's pools |
| `HbmBackend.alloc_pinned(nbytes, node, device)` | method | The agent's backend protocol: the pinned memory of a device's pools and rings, a `pinned_host` array of that device (`device`, its jax `id`) that `empty_pinned` allocates, and its address; its bytes are unspecified |
| `HbmBackend.to_host(copies, done=None)`, `.call(fn)`, `.stop()`, `.close(timeout_s=30.0)` | method | Use outside an agent: queue device-to-host copies or a call on the backend's thread; stop it |
| `HbmBackend.counters`, `.timings` | attribute | The backend thread's counters, `writes` (programs that wrote moves into a device region, moves grouped or joined into one counted once), `spans` (their `dynamic_update_slice`s) and `slot_copies` (the moves out of a device whose output was copied into its slot, not aliased to it) among them; the last batches' timings |
| `empty_pinned(words, device)` | function | An uninitialized 1-D uint32 `pinned_host` array of a device's, made by a program of no input, with no host bytes copied into it |
| `import_pinned(slot, device)` | function | A slot of host memory the device's DMA reaches, such as a `pinned_host` array of that device's, as a `pinned_host` jax array, with no copy |
| `to_device(pinned, device)` | function | A `pinned_host` array put to a device's HBM |
| `put_waves(puts, in_flight)` | function | `(array, sharding)` puts issued in waves of one per device, a few waves in flight |
| `device_numa(devices, sys_root="/sys", log_dir=None, wait_s=0.0)` | function | Each device's TPU PCI function and NUMA node, as far as the host tells them, for all of the host's local devices: the devices of one chip, where a chip has several, share them; libtpu's log is read only from `log_dir` |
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
| `Agent` | struct | One per process. `new(name, AgentConfig)`, `name`, `topology`, `stats`, `alloc_pinned`, `add_backend` |
| `Agent::register_host` / `register_host_readonly` (unsafe), `register_vec`, `register_file`, `register_object` and `register_objects` (async, feature `gcs`), `register_device`, `register_device_for` | methods | Register host memory by pointer, an owned `Vec`, a file, an object, or device memory that an added backend moves |
| `Agent::local_meta`, `load_remote`, `connect` (async), `warm_up` (async) | methods | Metadata out, a `Peer` in, opening streams ahead of time, and bringing them up to speed (`warm_up(peer, bytes_per_stream, seconds)` gives the `tcp::Warmed` it carried) |
| `Agent::expose`, `expose_pending`, `landed`, `landed_summed`, `land`, `land_summed`, `withdraw` (async), `revoke` | methods | Grants: whole, pending and armed per descriptor, taken back, ended |
| `Agent::request(src, dst, ReqOpts)`, `notifications` | methods | Plan a `Req`; the notification queue |
| `AgentConfig` | struct | `listen`, `max_posted`, `threads_per_node`, `memcpy_part_bytes`, `tcp_streams` (by default from the host's NICs: 32 to 128 on a host with a TPU, and 2 to 4, a queue of the NIC, on a host with none), `nics`, `chunk_crc`, `tcp_window_bytes`; implements `Default` |
| `Region`, `RegionId` | struct | A registered region (`id`, `len`, `kind`, `numa_node`, `desc`, `desc_strided`, `descs`, unsafe `lend`) and its id |
| `Desc`, `DescList` | struct | `count` blocks of `len` bytes at `offset + i * stride` of a region, with an optional `Sum` on a plain one (`count` 1); `nbytes` and `blocks`. Descriptors in order, with `nbytes` and `nblocks` |
| `HostKind`, `FileMode` | enum, struct | Pageable or pinned (with its DMA piece size); a file's direct-I/O and write flags |
| `Sum`, `Verify` | enum | A CRC-32C or a two-lane device checksum; whether a request checks sums as bytes land (`Sums`), not at all (`None`), or leaves the comparison to its caller (`Deferred`) |
| `Peer`, `LocalAddr`, `Grant` | struct | Another agent and its addresses; a serializable grant (`bytes`) |
| `ExposeOpts` | struct | A grant's life, uses, write flag, pending flag and lending backend; `read`, `write`, `via` |
| `Side` | enum | A request side: `Local`, `Remote`, `Remotes` (striped across peers) or `Copies` (several copies, with failover) |
| `ReqOpts` | struct | `timeout`, `verify`, `notify`, `chunk_bytes`, `ring`, `have`, `source_stall`, `transform`; `ReqOpts::new(timeout)` |
| `Req`, `Posted`, `Status` | struct, enum | A planned request (`post`); a post (`status`, async `done`, `cancel`, `copies`, `copies_watch`, `fail_source`); its state |
| `Report`, `HopReport`, `NicBytes` | struct | What a request did: bytes landed and bytes read from the source, seconds, per-NIC bytes, per-hop batches, ring waits, per-source reports, and of a deferred request each destination descriptor's landed sum (`sums`, `Report::mismatches`) |
| `LandedSum` | struct | A destination descriptor's landed sum and the sum it was expected to have, if any |
| `SourceReport`, `Corrupt`, `CopiesState`, `CopiesWatch` | struct | Progress and results of a read of copies |
| `copies_in_flight`, `copies_armed`, `COPIES_IN_FLIGHT`, `COPIES_IN_FLIGHT_BYTES` | fn, const | The in-flight bounds of a read of copies |
| `Stats`, `NicStats`, `PartTimes` | struct | An agent's counters since it was made |
| `Notif`, `Notifications` | struct | A peer's bytes sent with a landed request, and of a write into a write grant, the indices of the grant's descriptors whose landed bytes matched their sums (`verified`); the queue (`recv` async, `try_recv`) |
| `Error` | enum | `Invalid`, `Busy`, `Revoked`, `Deadline`, `Cancelled`, `Integrity`, `Transform`, `Io`, `PeerFailed`, `Backend`, `Wire`; `kind()` gives a stable name |
| `Priority` | enum | A transfer class for the chunk scheduler: `Foreground`, `Predicted`, `Weights`, `Background` |
| `WIRE_VERSION` | const | The wire version between agents, 3. Agents of two versions refuse each other: an agent of 0.0.2, of wire version 2, neither reads from nor serves this one |

Public modules:

| Module | Description |
|---|---|
| `backend` | The extension point: the `Backend` trait (`name`, `pairs`, `register`, `deregister`, `post`, `cancel`, and `address`, `lend` and `unlend` for lending to peers), `MemKind`, `Pair`, `RegionInfo`, `Span`, `Source`, `Move`, `Batch`, `BatchId`, `Progress`, `Completion`, and `NullBackend` |
| `tcp` | The host-to-host chunk transport: `ChunkServer`, `ChunkClient`, the `tcp` backend `TcpBackend`, stream counts (`STREAMS`, `MAX_STREAMS`, `streams_for`, `default_streams`), and the warm-up of streams (`Warmed`, `WARM_REQUEST_BYTES`) |
| `object` (feature `gcs`) | Objects of GCS, local directories and gRPC key-value servers: `Objects`, `ObjectInfo`, `HttpOptions`, ranged reads (`ranges`, `land`, `RANGE_BYTES`, `MAX_REQUESTS`, `GRPC_MAX_REQUESTS`), throttling totals; `object::fake` with `fake-gcs`; `object::grpc` with `grpc`: `GrpcServer` (`bind`, `addr`, unsafe `publish`, `withdraw`), and `object::grpc::fake` with `fake-grpc` (`FakeKv`) |
| `segments` | Stores of KV segments: the `KvSegmentStore` trait, `SegmentKey`, `SegmentPrefix`, `SegmentMeta`, `Stream`, `Survives`, `StoreCaps`, and the `local`, `fake` and `gcs` stores |
| `pool` | `Pool`: page-aligned slots in one mapping, optionally on one NUMA node, cut in pieces for DMA |
| `route` | A route cost model over routes of the caller's own type: `Route`, `Figures`, `RouteTable`, `RouteEstimate`, `RouteStats`, `estimate` |
| `sched` | A per-host chunk scheduler: strict classes, deficit round-robin within a class, per-consumer caps (`SchedConfig`, `HostSched`, `Permit`, `Joined`) |
| `sums` | Integrity sums: the device checksum computed on the host (`run_sum`, `Lanes`), the CRC-32C the library takes (`crc32c`, `crc32c_append`) and CRC-32C combination (`crc32c_concat`) |
| `transform` | The transform stage's extension point: the `Transform` trait (`apply(index, input, output)`), its `TransformError`, and `Zstd`, which decodes a zstd frame into a destination descriptor of exactly the decoded length |
| `topology` | The host as sysfs gives it: `Topology`, NUMA `Node`s and their CPUs, TPU `Device`s, `Nic`s and `NicKind` |

### Usage rules (0.1.1)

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
- **A write into a peer's grant is checked against the grant's sums, and is all or nothing.** The
  agent that gave a write grant checks each landed descriptor that has a sum in the grant against
  it (a CRC-32C only unless the agent was made with `chunk_crc=False`), as well as against the
  writer's sums. One descriptor that lands with another sum fails the whole write with `Integrity`
  and notifies nothing, however many descriptors landed before it; the bytes of its region are
  undefined until a write lands, and the grant's use is given back, so the same grant takes the
  next write. A notification of a write lists the descriptors that were checked (`Notif::verified`
  in Rust).
- **A stripe whose stream fails is asked for again.** A read over tcp that loses a stream, by a
  reset or an end of stream before or in the middle of a stripe, asks the server for the stripe
  again on a new stream, up to four attempts and while the request's deadline leaves time, once a
  probe has found the stripe's arm live at the server; a server that has no such arm, or cannot be
  reached, fails the read as before. A stream that the server closed while it was idle is replaced
  without an attempt counted. A refused arm, a wire mismatch, a cancel and a deadline are not
  retried. The request's report counts the retries (`retries`, `retried_stripes`,
  `retried_bytes`), and the agent's stats do (`tcp_retries`).
- **Idle streams are closed.** An agent closes a stream to a peer that has been idle for longer
  than four times the gap at which it has used idle streams to that peer again (at least 10 s, at
  most 5 min), and forgets a peer it holds no stream to; a server closes a client's stream that
  has waited for a request for as long, by the gaps at which its clients have used theirs again.
  A stream that is serving a request, or waiting for an arm, is never closed. The next request on
  a stream closed so opens another, as it does for a stream the peer closed, and counts no retry. A
  host with no TPU function, such as a node that serves host memory to many peers, takes by default
  2 to 4 streams to each peer (a queue of its NIC) in place of the 32 to 128 that fill a link from
  one peer, so that the streams it holds, and its peers hold to it, are a few for each peer.
- **A strided descriptor names `count` blocks of `len` bytes at `offset + i * stride`.** Its blocks'
  bytes are its bytes, in order, and a request pairs the two sides by their bytes however each is
  cut, so strides, block lengths and plain descriptors may differ between the sides. A request
  refuses an entry with `Invalid` if it has no blocks, blocks of no bytes, a stride below the block
  length (blocks that overlap), a last block past its region, a block that crosses a pinned piece,
  or a sum (a block's sum goes on a plain descriptor, or on a pending grant's descriptor). Where a
  descriptor is named by a number, as in a grant's `landed` and `land`, the number counts blocks:
  an entry's blocks are numbered after the earlier entries'. Planning expands an entry into its
  blocks: one move per block, as many arms as blocks in a grant.
- **For KV-sized moves, merge adjacent descriptors, or pack blocks into chunk-sized descriptors.** A request
  reads one arm for each source descriptor and merges none: a session of 892,928-byte blocks moved as a descriptor
  for each part of each block ran 5–22x slower than the same bytes as one descriptor, or as chunks of 16 blocks
  ([Known limits](#known-limits)).
- **No two descriptors that a request writes may overlap, and none may overlap the request's
  source.** tpu-xfer does not check this. A request's moves run in parallel, so bytes that two
  moves write, or that one move writes while another reads them, are undefined. The same holds
  for the descriptors of a write grant. Only the blocks of one strided descriptor are checked
  against each other, by their stride.

## Features

- **One agent per process, no daemon.** Register memory once. Plan a request once and post it any
  number of times. No allocation, mapping or connection happens per request.
- **Broadcast to many hosts, scatter and many-to-many (`tpu_xfer.dist`).** A payload moves from one
  holder to many peers over a chain or a tree, chunk by chunk, each node serving its children as
  its own chunks land and are checked. A peer whose source fails reads the chunks it lacks from
  other holders and keeps those it has; a late joiner, a replacement holder and a replacement root
  enter through one call, `Broadcast.add_peer`; a restarted coordinator resumes from a snapshot.
  `examples/broadcast_tree.py` runs it with one process per node, each side in at most 40 lines.
- **Five memory kinds:** pageable host memory, pinned host memory, local files, objects (GCS, a gRPC
  key-value server or a local directory), and TPU HBM (through `tpu_xfer_jax`).
- **Multi-hop routes.** A pair that no backend moves runs as two hops through a ring of pinned host
  memory, in chunks. The hops overlap, so a two-hop request takes about its slowest hop, but for
  the rings named in "Known limits": pageable → HBM, HBM → pageable and GCS → HBM.
- **Cross-host TCP:** each chunk is striped over many streams to a peer (by default 64 for each
  200 Gb/s of physical link, 64 on v5p and 128 on 7x, from 32 up to 128; 2 to 4 on a host with no
  TPU), and over both NICs on two-NIC hosts. A peer's HBM is read through the peer's own ring.
  An agent pulls from 4 peers at once, or from as many as carry 32 streams where it has fewer than
  8 streams a peer: a read striped across more peers pulls from each further peer as an earlier
  peer's pulls end.
  A read of a pending grant into host memory pulls each descriptor as its arm is made, in
  whatever order the lender arms them, from one subscription on one stream: the streams it holds
  do not grow with its descriptors. A read through a ring (into HBM) and a read with a transform
  start their chunks and pairs in descriptor order, each holding a slot while its arm is not
  made. `tcp_window_bytes` bounds the bytes pulled and not landed from a peer, and
  `Agent.warm_up` takes traffic over a pair's streams before the first request.
- **Small descriptors into HBM are written in groups.** A request into device memory through a
  ring, whose descriptors are whole pages and shorter than 1 MiB (the blocks of a paged cache),
  moves them in groups of consecutive descriptors of up to 1 MiB: a group shares one slot of the
  ring, is read in one batch (over tcp, one subscription for its arms), and is put and written
  by the HBM backend with one program, each descriptor still checked by its own sum. A request of
  tens of thousands of 16 KiB blocks is a few hundred programs, not one for each. A group lands
  once its last arm has, so a request's progress counts advance a group at a time. The HBM
  backend writes a batch's moves that are adjacent in their source (a ring's group, or a
  pinned pool's) as one program wherever they land in the device region, and those that are not
  adjacent but into one region up to 1 MiB together likewise.
- **Grants:** a random token, a use count and a deadline per grant, and revocable. Write grants.
  Pending grants are readable descriptor by descriptor as their bytes land, so a host can forward
  bytes while it still receives them.
- **Reads of copies.** One list can be read from several peers that each hold a copy, and the
  copies share the work. A descriptor is read again from another copy when its copy fails, stalls
  or lands corrupt. Progress can be watched, and a source can be failed by hand.
- **Deferred verification.** A request with `verify="deferred"` completes once its bytes have
  landed, and its report holds the sum each destination descriptor landed with and the sum it was
  expected to have, for the caller to compare when it commits. The sums are taken as the bytes
  land: a CRC-32C where a backend takes it in its pass, and the device checksum in the one program
  that writes a chunk of descriptors into device memory, not one program a descriptor. Where the
  peer's arms carry sums, the sum an arm was made with is the expected sum of a descriptor that has
  none of its own over the same bytes; the experimental `jax_transfer` backend, which checks a
  lend before its bytes land, lands them unchecked in a deferred request and reports both sums.
- **A transform stage.** A request from objects, files, peers' memory or host memory into host or
  device memory can pass each source descriptor through a CPU transform: a Rust trait, with zstd
  decoding built in. The source descriptor is the transform's whole input and the destination
  descriptor of the same index, of the length the caller gives it, is its output (a strided
  descriptor is its blocks, one pair each), so compressed
  chunks are decoded, and values cast or quantized, as they land in a pinned pool's slots, on the
  agent's pinned worker threads, with no copy loop of the caller's.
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
- **NUMA-aware.** Pinned pools are placed on the TPUs' node, or on the node named, in huge pages
  where the host has them: bound to it before their first touch, or, where the HBM backend
  allocates them, bound to it once allocated, the pages jax has already faulted in moved there
  and collapsed into huge pages, as far as the kernel moves them (on v5p, none: see "Known
  limits"). Each device's ring is placed on the device's node in the same way. Worker threads are
  pinned per node and copy on the node of the memory they read. Large copies use non-temporal
  stores.
- **Disk:** `O_DIRECT` reads and writes, aligned as the filesystem requires.
- **GCS:** ranged GETs, many in flight, each landing in place with its CRC-32C. Throttled requests
  are retried. A looked-up object is read at its generation, so a replaced object fails the read
  instead of mixing bytes. Writes are multipart uploads.
- **gRPC key-value servers:** `grpc://host:port/key` is a key of a server of TensorStore's gRPC
  protocol, read as an object: ranged reads, up to 1,024 in flight over 32 connections to each
  server, each landing in place with its CRC-32C and requested at the generation the lookup
  reported, so a replaced key fails the read. A read cut short resumes at its next byte, and
  transient failures are attempted again. One request reads ranges of keys on many servers, each
  looked up with `register_objects`; small reads, writes, lists and deletes go through
  `Objects`. A `GrpcServer` serves registered host memory, read-only, to such readers, and a
  key's generation is the server's version of its publication.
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

**On one host** (rows: source; columns: destination; "object" is GCS, a gRPC key-value server or a local directory):

| from \ to | pageable | pinned | disk | object | HBM |
|---|---|---|---|---|---|
| **pageable** | D | D | D | D | R |
| **pinned** | D | D | D | D | D |
| **disk** | D | D | R | – | R |
| **object** | D | D | R | – | R |
| **HBM** | R | D | R | – | – |

Pinned memory is one end of a **D** pair with a device's HBM where the HBM backend allocated it
for that device: the agent's pools for the device (`alloc_pinned(..., device=d)`) and its rings
once the backend is added. Other pinned memory, registered by address
(`register_host_ptr(..., pinned=True)`), allocated before the backend was added or for no device,
or allocated for another device, moves to and from HBM as pageable memory does: **R**, through a
ring the backend allocated for the device.

**Across hosts** (a read into this host. A write to a peer is the peer's read of a one-use grant, so
each cross-host pair is listed once):

| from \ to (local) | pageable | pinned | HBM | disk |
|---|---|---|---|---|
| **peer host memory** (pinned or pageable) | D | D | R | R |
| **peer HBM** | P | P | P + R | P + R |

Backends: `memcpy` (host to host in one process), `disk`, `object`, `tcp` (host to host across
processes or hosts) and `hbm` (pinned to and from HBM, in `tpu_xfer_jax`). Two processes on one
host reach each other over loopback TCP.

A request with a transform reads each source descriptor into a slot of a ring of pinned memory (none
where it is host memory already) on the node of the destination, where the transform runs, and the
transform writes the destination descriptor of the same
index, which is host memory (pageable or pinned) or device memory, where the transform's output
moves on from a slot of the device's ring. Its source is an object, a file, host memory, or the
grant of a peer of another process. The index counts blocks, as everywhere a descriptor is named
by a number: a strided descriptor is one pair for each of its blocks.

Any pair takes strided descriptors on either side, as it takes plain ones: planning expands an
entry into its blocks, so a route moves them as it moves plain descriptors. Blocks that follow on
from each other on both sides are one run (blocks at a stride equal to their length, as plain
descriptors that follow on are); blocks with gaps are one move each, and through a ring one chunk
each. An object is written whole, so a strided destination in an object must have no gaps, and a
direct file's blocks must each be aligned.

## Experimental backends

`tpu_xfer_jax.experimental` holds backends built on experimental JAX APIs. `import tpu_xfer_jax`
does not import the module, and no agent has one of its backends unless its caller adds it.

### `jax_transfer`: a peer's HBM into HBM through jax's transfer server

`JaxTransferBackend` reads a peer's device regions into this process's device regions through a
jax transfer server (`jax.experimental.transfer`), one per backend, instead of the peer's pinned
ring and tcp. Each side adds a backend. The source lends descriptors of regions bound to its
backend, and the reader reads them into regions bound to its own, in one batch:

```python
import jax
import numpy as np
import tpu_xfer as xfer
from jax.sharding import SingleDeviceSharding
from tpu_xfer_jax.experimental import JaxTransferBackend

device = jax.local_devices()[0]
# On each host: the backend on the devices' client, on an address of the host that peers reach.
agent = xfer.Agent("engine-0")
backend = JaxTransferBackend(device.client, "10.0.0.5")
agent.add_backend(backend)

# The source lends a region bound to its backend, a descriptor at a time.
x = jax.device_put(np.arange(1 << 20, dtype=np.uint32), device)
(region,) = agent.register_device(x, backend=backend.name)
grant = agent.expose_pending([(region.nbytes,)], via=backend.name)
agent.land(grant, 0, region.desc(0, region.nbytes))
meta = agent.local_meta()

# The reader, an agent of another process with a backend of its own, lands it in a region of a
# struct; the source's metadata and the grant travel to it as bytes.
peer = reader.load_remote(meta)
spec = jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=SingleDeviceSharding(device))
(into,) = reader.register_device(spec, backend=backend.name)
reader.request(xfer.Remote(peer, grant), into.descs()).post().wait()
landed = into.owner.array
```

- **What it moves.** Each lent descriptor lands whole, either in the whole of a region of its
  shape and dtype (any shape and dtype; a region of a `jax.ShapeDtypeStruct` holds the struct
  until then) or in part of a region of words (1-D uint32), written in place. A source lends a
  whole region, or part of a region of words, which is copied on the device as it is lent.
- **Integrity.** The source takes the device checksum of the raw bits it lends, as it lends them.
  The reader checks the bits that landed against it before they go in the region, and a mismatch
  fails the read with an `IntegrityError` that names the source descriptor. The descriptors' own
  device sums are checked too. The check covers the bytes from the source's device to the
  reader's, where the `tcp` route's CRC-32C covers them from host memory to host memory. A
  request with `verify="deferred"` lands the bits unchecked and reports the lend's sum as the
  expected sum of the destination descriptor. The checksum weighs each word by its index, so into
  part of a region, past its start, the backend takes one more checksum of each descriptor, at
  index 0 of its words, to report the lend's sum as it would be where they landed.
- **Deadlines, cancels and connections.** A pull still waiting at its request's deadline has its
  connection poisoned, which fails it, and a cancel poisons the request's connections. A pull that
  fails is logged and fails its request; later requests connect again. A request's pulls from a
  peer share a connection, kept idle for the next request from that peer once they have landed.
- **Versions.** jax and jaxlib 0.12.1 exactly, `tpu_xfer_jax`'s pins, checked as the module is
  imported. `jax.experimental.transfer` ships in jax and jaxlib, so the backend needs no extra.
- **Rates.** Measured on v5p on 20 December 2026, a peer's HBM into HBM, 16 GiB, in one job: 15.7–20.3 GB/s
  over five sets of 3 timed rounds, with no error, 0.80–0.97x the same pair through the peer's
  ring and tcp in the same rounds (20.3 against 21.0 GB/s with that route's default chunks), and
  0.88–1.10x plain TCP. Between two v7x hosts it ran at 20.9 GB/s, 0.47x the same pair through
  the peer's ring and tcp (44.3 GB/s), and between two v6e hosts at 19.9 GB/s, 0.99x the same pair
  through the peer's ring and tcp (19.9 GB/s), and at 19.6 GB/s, 1.08x that route (18.1 GB/s), in a repeat job.

Caveats:
- **An experimental JAX API.** jax's API compatibility policy lets anything in `jax.experimental`
  change or go in any release without warning, and jax documents `jax.experimental.transfer`
  only by its docstrings. The backend also poisons connections with a private method of jaxlib's
  (`_poison_connection`). So its pins move only once its tests pass on a new release, and its
  module is the one exception to the rule that the code uses only public jax APIs.
- **Host memory.** jaxlib registers 2 × `parallel_copies` × `transfer_bytes` of host memory for
  each server's DMA as it starts: 16 GiB at the defaults (32 copies of 256 MiB, over 16 TCP
  streams), held for the life of the process. As jaxlib 0.12.1's source reads, the server stages
  the bytes through that memory and TCP at both ends: no path skips host memory.
- **No arm is taken back.** jaxlib's server cannot take an arm back, and drops an expired one only
  as it takes the next, which the backend makes it do every second. A descriptor withdrawn, or of
  a grant ended, stays readable with the bytes it was lent with until its grant's deadline. Its
  array is held until then, so a region's array lent whole must not be donated meanwhile, and the
  descriptor is not lent again before then.
- **One read of each lend.** A lent descriptor is read once and whole: a request that splits one
  across destination descriptors is refused.

| Name | Kind | Description |
|---|---|---|
| `JaxTransferBackend(client, host, transports=16, parallel_copies=32, transfer_bytes=256 MiB, pulls=64)` | class | The `jax_transfer` backend, its server on `client` at `host`, its pulls on `pulls` threads; pass it to `Agent.add_backend` |
| `JaxTransferBackend.address`, `.armed()`, `.sweep()` | attribute, method | The server's address, which the agent's metadata carries; the arms not yet swept; a sweep now |
| `JaxTransferBackend.connects`, `.sweeps`, `.poisoned` | attribute | The connections made (spares among them), the sweeps that dropped expired arms, the connections poisoned |
| `check_versions()` | function | The version check run at import |

## Performance

Every supported pair, measured in TPU v5p-16 jobs of two hosts. The pairs between HBM and pinned
or pageable memory, peer host → HBM, peer HBM → pinned and peer HBM → HBM were measured in one job
on 20 December 2026, every other pair in one job on 16 December 2026. Each pair ran once untimed as a warm-up, then in 3
timed rounds; the table gives the median, and the landed bytes were checked by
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

![Paired horizontal bar charts, in three panels with their own scales (host memory and HBM; across hosts and GCS reads; disk and GCS writes), of tpu-xfer's rate in GB/s against its same-job baseline for each pair, on TPU v5p-16.](https://raw.githubusercontent.com/salaki/tpu-xfer/main/docs/img/throughput.svg)

![Dot plot of tpu-xfer's rate over its same-job baseline's for each pair, with lines at 1.0x and at the 0.8x release bar. Four pairs fall below the bar: pageable → HBM at 0.713x, HBM → pageable at 0.604x, GCS → HBM at 0.416x and pinned → GCS at 0.683x. Every other pair is between 0.851x and 1.164x.](https://raw.githubusercontent.com/salaki/tpu-xfer/main/docs/img/ratio.svg)

![A grid of the 29 supported pairs among pageable memory, pinned memory, disk, objects and HBM: 21 on one host and 8 read into one host from a peer's memory or HBM, each marked D (one batch), R (two hops through a ring) or P (the peer stages through its own ring).](https://raw.githubusercontent.com/salaki/tpu-xfer/main/docs/img/pairs-matrix.svg)

The charts draw the table below, which stays the source of truth: its numbers are in
`docs/img/data/pairs.csv`, and `docs/img/make_charts.py` redraws the charts from that file. A pair
is below the release bar where its ratio is under 0.8x.

| Pair | tpu-xfer | Same-job baseline | Ratio |
|---|---|---|---|
| pinned → HBM | 111.0 | `jax.device_put` loop: 116.1; the same loop from tpu-xfer's pool: 115.4 | 0.956x; 0.962x |
| HBM → pinned | 106.7 | `jax.device_put` loop: 109.6 | 0.974x |
| pageable → HBM † | 82.7 | `jax.device_put` loop: 116.1; tpu-xfer pinned → HBM: 111.2 | 0.713x; 0.745x |
| pageable → HBM, from a buffer just written † | 82.7 | `jax.device_put` loop: 116.1; tpu-xfer pinned → HBM: 111.2 | 0.712x; 0.745x |
| HBM → pageable | 66.0 | `jax.device_put` loop: 109.6 | 0.604x |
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
| peer host → HBM | 21.0 | plain TCP: 18.4 | 1.15x |
| peer host → disk | 0.182 | `O_DIRECT` writes: 0.175 | 1.04x |
| peer HBM → pinned | 21.5 | plain TCP: 18.4 | 1.164x |
| peer HBM → pageable | 21.2 | plain TCP: 18.1 | 1.107x |
| peer HBM → HBM | 21.0 | plain TCP: 18.4 | 1.144x |
| peer HBM → disk | 0.182 | `O_DIRECT` writes: 0.175 | 1.04x |

† Below the release bar for pageable → HBM: at least 75 GB/s and at least 0.8x tpu-xfer's pinned →
HBM. See "Known limits".

The baselines: the `jax.device_put` loop puts 32 MiB at a time from `pinned_host` memory, 2 in
flight a chip; ranged GETs are 16 MiB, 512 in flight, through one client; plain TCP is 32 streams,
one Python thread each, timed once 8 GiB have already landed on the same streams. Plain TCP timed
from its first connect ran at 13.1 GB/s in the job on 16 December 2026.

### Pairs on v7x

The 29 pairs ran once more in a job on 23 December 2026 on a v7x slice of 16 hosts, on two of its
hosts: the host measured and one peer, while the other 14 held. A v7x host has 4 chips of two
devices each (8 devices), 224 CPUs and two 200 Gb/s NICs. The method is the one above, with 3
timed rounds, sizes of 4 to 32 GiB (512 MiB for any pair with a disk) in 64 MiB chunks, and each
baseline timed in the same job. Run-to-run variation on these pods is 15–20%, so a difference under 20% is not claimed. The disk pairs (0.12–0.34 GB/s, 0.94–1.04x their baselines) are disk-bound, and
the four copies within host memory ran at 107.6–109.2 GB/s, 0.89–0.97x their node-local copy baselines. The bucket is in the same region as the slice.

| Pair | tpu-xfer | Same-job baseline | Ratio |
|---|---|---|---|
| pinned → HBM | 203.0 | `jax.device_put` loop: 224.7; the same loop from tpu-xfer's pool: 222.8 | 0.903x; 0.91x |
| HBM → pinned | 178.6 | `jax.device_put` loop: 181.1 | 0.984x |
| pageable → HBM † | 94.9 | `jax.device_put` loop: 224.7; the pool into HBM: 211.7 | 0.423x; 0.448x |
| HBM → pageable | 81.6 | `jax.device_put` loop: 181.1 | 0.451x |
| GCS → HBM | 11.5 | ranged GETs: 14.3 | 0.967x (rounds from 0.739x to 1.014x) |
| GCS → pinned; GCS → pageable | 15.5; 15.9 | ranged GETs: 14.3 | 1.149x; 1.188x |
| pinned → GCS; pageable → GCS | 1.06; 1.04 | a multipart upload: 1.28 | 0.85x; 0.83x |
| peer host → pinned; peer host → pageable | 26.7; 26.7 | plain TCP over both NICs: 47.8 | 0.559x; 0.554x |
| peer host → HBM | 39.9 | plain TCP: 47.8 | 0.836x |
| peer HBM → pinned; peer HBM → pageable | 46.9; 46.9 | plain TCP: 47.8 | 0.982x; 0.984x |
| peer HBM → HBM | 44.3 | plain TCP: 47.8 | 0.925x |

† Below the release bar for pageable → HBM, as on v5p. The peer-host rows read 32 GiB in 64 MiB
descriptors with no window, which ran slower than the same bytes in larger descriptors or with a
window (see "Known limits"); the peer-HBM rows, which use the same descriptors, did not.

Across the 16 hosts of the slice, each host working alone on its own devices, the library's
pinned → HBM rate was 203–212 GB/s (median 212; 0.90–0.95x the raw loop on each host) and its
HBM → pinned rate 166–183 GB/s (median 173). These runs show that the hosts do not slow each other
when each works alone. None of these jobs measured a transfer between more than two hosts,
so nothing here says how a rate scales with the number of hosts.

### Pairs on v6e

The 29 pairs ran twice more in two jobs on 23 December 2026, each on a v6e-8 slice of two hosts: the host
measured and one peer. A v6e host has 4 chips of one device each, 180 CPUs, one NUMA node and one
NIC (one network function; its line rate was not recorded). The method is the one above, with 3
timed rounds and each baseline timed in the same job, but at smaller sizes than on v7x: 4 GiB for
the HBM pairs (1 GiB a chip, where v7x moved 16 GiB and v5p 8 GiB) and for host memory, 16 GiB for
the cross-host pairs and GCS reads (v7x read 32 GiB from a peer's host memory), 512 MiB for any pair
with a disk, in 64 MiB chunks. Run-to-run variation on these pods is 15–20%, so a difference under
20% is not claimed. The table is of the first job, except its GCS rows, which are of the second: the first job read
and wrote a bucket in another region than the slice (its GCS rows were 1.21 GB/s for GCS → HBM, 0.212x; 5.45 and 5.65
into pinned and pageable memory; 0.205 and 0.207 for writes), the second a bucket in the slice's region. The two jobs'
other rows repeated within 1% for the copies within host memory and the HBM moves, and the cross-host rows ran 3–9% lower in the second
(18.1–18.9 GB/s, 0.997–1.04x plain TCP), inside the noise. The four copies within host memory ran at 80.8–82.0 GB/s, 0.99–1.01x their
node-local copy baselines. The disk pairs ran at 0.12–0.32 GB/s: 0.83–1.09x their baselines for the
reads of a disk and the writes to one from memory, and 0.45x, 0.70x and 0.75x for GCS → disk, HBM →
disk and peer host → disk, where rounds of the same pair were up to 1.7x apart and the disk's own
write rate ranged from 0.22 to 0.31 GB/s between rounds; in the second job those three pairs ran at 1.01x, 1.29x and 1.28x of a
disk write of 0.244.

| Pair | tpu-xfer | Same-job baseline | Ratio |
|---|---|---|---|
| pinned → HBM | 102.5 | `jax.device_put` loop: 112.2; the same loop from tpu-xfer's pool: 111.4 | 0.914x; 0.92x |
| HBM → pinned | 106.1 | `jax.device_put` loop: 115.6 | 0.921x |
| pageable → HBM † | 81.5 | `jax.device_put` loop: 112.2; the pool into HBM: 101.8 | 0.726x; 0.801x |
| HBM → pageable | 77.9 | `jax.device_put` loop: 115.6 | 0.674x |
| GCS → HBM ‡ | 7.01 | ranged GETs: 9.94 | 0.664x (rounds 0.439x to 0.829x) |
| GCS → pinned; GCS → pageable ‡ | 11.7; 11.0 | ranged GETs: 9.94 | 1.026x; 1.104x |
| pinned → GCS; pageable → GCS ‡ | 0.772; 0.770 | a multipart upload: 0.887 | 0.921x; 0.853x |
| peer host → pinned; peer host → pageable | 19.4; 20.2 | plain TCP over one NIC: 18.1 | 1.07x; 1.109x |
| peer host → HBM | 19.9 | plain TCP: 18.1 | 1.103x |
| peer HBM → pinned; peer HBM → pageable | 19.9; 20.1 | plain TCP: 18.1 | 1.102x; 1.056x |
| peer HBM → HBM | 19.9 | plain TCP: 18.1 | 1.084x |

† At the release bar for pageable → HBM (at least 75 GB/s and at least 0.8x the pool into HBM),
which the row meets by 0.1% (0.801x). In the second job the same pair ran at 81.5 GB/s, 0.799x the pool
(102.0), missing the bar by 0.1%. The same move from a buffer just written ran at 79.9 GB/s, 0.785x the
pool, in the first job and 81.4 GB/s, 0.797x, in the second: below the bar and inside the noise of the row above. The pageable → HBM row misses the bar on
v5p (0.745x the pool) and on v7x (0.448x).

‡ The second job, with the bucket in the slice's region, as v5p's and v7x's are. On v6e, GCS → HBM ran at 0.66x ranged GETs (v5p 0.42x, v7x 0.97x),
and at 0.60–0.72x the same read into pinned memory in each of its three rounds; its rounds (0.44x–0.83x) overlap
v7x's (0.74x–1.01x); see "Known limits". Every cross-host row into memory or HBM ran at
19.4–20.2 GB/s through the one NIC in the first job and at 18.1–18.9 in the second, 0.997–1.04x its plain-TCP baseline. On each of the two hosts,
working alone on its own devices, the library's pinned → HBM rate was 102.5 and 102.7 GB/s (0.91x
and 0.92x the raw loop) and its HBM → pinned rate 106.1 and 106.4. None of these jobs measured a transfer between
more than two hosts, so nothing here says how a rate scales with the number of hosts.

### A gather into one v7x host

A job on 1 January 2027 on two v7x slices of 16 hosts each read 16 GiB into the host memory of one
host from the host memory of 3 or 31 others, a part from each, at the default 128 streams a peer.
A second job that day, on one slice of 16 hosts, read the same 16 GiB from 7 others. Each read ran
once untimed as a warm-up, then in timed rounds (3 in the first job, 4 in the second); the rates
are the medians, with the bytes checked.

| Gather | GB/s | Plain TCP into the host from 31 others |
|---|---|---|
| from 3 peers | 42.9 | 48.7 |
| from 7 peers, 4 at once (the default) | 42.6 (rounds 41.4–43.6) | – |
| from 31 peers, 4 at once (the default) | 42.9 (rounds 42.9, 8.2 and 44.1) | 48.7 |
| from 31 peers, all 31 at once | 9.9 (rounds 9.8–10.1) | 48.7 |

Pulling from all 31 at once, the reader retransmitted a median of 585 TCP segments a round,
against 10 with 4 at once; the second job did not record retransmits. Some rounds ran at a third of
the rate or less with every bound tried, including all peers at once: 8.2 GB/s from 31 peers 4 at
once, 12–17 from 7 peers 3 or all 7 at once, and 5.5 in the untimed warm-up from 7 peers 2 at once.
Why is not yet known. These are two jobs with one reader each: no job measured several hosts
gathering at once, or a gather alongside other traffic.

### Features measured

These were measured in jobs on 22 and 23 December 2026 on v5p-16 (two hosts), v6e-8 (two hosts of 4 chips each) and the v7x slice above, with the blocks, descriptor counts
and sizes named in each row (16 KiB blocks, except in the rows of 892,928-byte KV blocks). The v6e jobs read 16 GiB from a peer where v7x read 32 GiB, and moved 4 GiB through HBM where v7x moved 16 GiB, so a v6e value set beside a v7x one is not at the same size. A rate is a median of 3 rounds, and the variation between pods is 15–20%. The goals set before the jobs are in the last column, a dash where a feature had none, and the misses are in
"Known limits".

| Feature | v5p | v6e | v7x | Goal |
|---|---|---|---|---|
| Scattered 16 KiB blocks into HBM over tcp, 10,000–32,000 blocks, GB/s (the rate of blocks this small: for KV-sized blocks see the rows of 892,928-byte blocks) | 0.36–0.37 (22,000 blocks a second); 0.036–0.040 before write batching | 0.36–0.44 | 0.37–0.39 | 20x the rate before batching (0.8 GB/s): **missed**, 9–10x on v5p; v6e and v7x have no run before batching |
| The same as one strided entry, rate over plain descriptors | 0.97–1.0 | 1.0–1.16 | 0.99–1.04 | within 0.1 of 1 |
| HBM write programs for those blocks (10,000 / 20,000 / 32,000) | 160 / 316 / 500 | 160 / 316 / 500 | 160 / 320 / 504 | at most one a 16 blocks: met |
| A session of 892,928-byte KV blocks (3 descriptors a block) from a peer's pinned memory into HBM over tcp, 211 / 500 / 7,800 blocks (27k / 64k / about 1M tokens), one descriptor for each part of a block, GB/s | 1.29 / 1.38 / 1.52 | 1.72 / 1.94 / 1.86 (the first round of two jobs; see below) | 1.72 / 1.56 / 1.76 | – |
| The same bytes as one descriptor (merged by the caller), GB/s, and over per-block descriptors | 9.77 / 14.0 / 10.8 (7.5 / 10.1 / 7.1x) | 10.8 / 14.1 / 11.3 (5.8 / 7.1 / 5.5x; first round of two jobs) | 17.6 / 18.6 / 39.7 (9.8 / 11.0 / 22.2x) | – |
| The same bytes in chunks of 16 blocks, one descriptor of 14.29 MB each, GB/s, and over per-block descriptors | 9.41 / 12.6 / 10.5 (7.2 / 9.1 / 6.9x) | 12.1 / 13.3 / 10.8 (6.4 / 6.7 / 5.3x; first round of two jobs) | 13.4 / 17.1 / 29.8 (7.4 / 10.0 / 16.6x) | – |
| 1,024 pending arms of 256 KiB into HBM, programs | 256 (1,024 before) | 256 (1,024 before) | 256 | at most 260: met |
| `verify="deferred"`, a pinned → HBM request of 256 descriptors, time against `verify="sums"` | 5.6x faster (256 programs to 4) | 3.7x faster (256 to 4) | 4.7x faster (256 to 8) | faster: met |
| `verify="deferred"` of weight-shaped loads (64 × 64 MiB to 1,024 × 4 MiB), rate over `sums` | 1.00 | 0.98–1.00 | 0.98–1.01 | none: it gains nothing |
| `grpc://` source, GB/s a host, a read of both hosts' servers (half of it over loopback) | 8.4 with the default 16 runtime workers; 12.8 with `runtime_workers=32` | 8.5 with the default 16 (32 workers not run) | 19.6 with the default 53 | 10.8, the loader it replaces: met at 32 workers on v5p, **missed** at the default on v5p and v6e |
| `grpc://`, each host reading the other's server only | 8.3; 10.8 with 32 workers | 5.6 and 6.5 in two jobs (the other host 6.6 and 7.1) | 14.5 | – |
| `grpc://`, 64 channels over 32 | no difference (8.25 against 8.19) | no difference (8.33 against 8.48) | 1.06x, inside the noise | – |
| `GrpcServer` read by a peer | 11.7 | 9.7 and 7.4 in two jobs | 19.2 | at least 7: met |
| zstd decode into host memory, 24 threads, GB/s a host | 20.7 (1.19x `zstandard` on 24 threads) | 30.0 (1.07x) | 23.8 (1.08x) | – |
| zstd decode while reading, decoded GB/s a host: from a `grpc://` server; from GCS | 10.2; 5.2 | 6.2 and 7.0 in two jobs; 6.6, from a bucket in the slice's region | 11.2; 6.3 | 0.9 of the source's rate: met on v5p (0.95; 1.0), **missed** on v7x (0.59; 0.34) and v6e (0.71 and 0.72 from `grpc://`; 0.79 from GCS, where the source's own rounds ranged 5.4–11.1 GB/s) |
| tcp read, us a descriptor at 32,768 descriptors over 2,048 | 2.04 (24.5 over 12.0) | 1.48, 1.33 and 1.41 in three jobs (19.4 over 13.1; 20.6 over 15.5; 19.5 over 13.8) | 2.26 and 3.19 in two jobs (29.3 and 41.0 over 12.9) | at most 1.5: **missed** on v5p and v7x; met on v6e, where 1.48 is on the bar |
| tcp read from a peer's host memory, 1 GiB descriptors, GB/s | 21.2 (one NIC) | 20.5 (one NIC; plain TCP 19.0), a 16 GiB read | 46.8 (two NICs; plain TCP 47.7), a 32 GiB read | 19–21.5 on v5p: met on v5p and v6e |
| `tcp_window_bytes`, the smallest window that keeps 0.98 of the unwindowed rate | 128 MiB | 256 MiB (128 MiB: 0.97x, inside the noise); a 16 GiB read | 128 MiB; a 32 GiB read | – |
| `Agent.warm_up`, the first 2 GiB pull after it over the pull after connecting | 1.64x (18.6 over 11.3) | 1.75x (17.7 over 10.1) | 1.10x, inside the noise (41.8 over 38.0) | 19 GB/s: **missed** by 2.4% on v5p and 6.7% on v6e |

The three rows of KV blocks are from jobs on 23 December 2026 of two hosts each (a v7x slice of 16 hosts, two of them measuring), with one pinned pool of 54,000 blocks on the source; each rate is the mean of two timed rounds,
and the destination is one contiguous window of HBM, not scattered pages. The v6e rows are the first of the two timed rounds, averaged over two jobs: in both v6e jobs the second round,
whose destination is zeroed and read back for the CRC, ran every layout at 0.3–1.1 GB/s at 211 and 500 blocks and the merged and chunked layouts at 6.9–8.3 GB/s at 7,800, because
each layout spent 0.3–0.55 s in landing that no first round did (v5p's second round spent at most 0.03 s more at 211 and 500 blocks, and v7x's none); why is not known, and whether a real landing would pay it was not tested. The first round of the two jobs agreed within 14%
(the mean of both rounds within 13%). v5p's merged and chunked rates at 211 blocks are not steady to 20%. The ratios are over one descriptor for each part of a block with the blocks in adjacent slots, which ran within 0.98–1.11x of scattered slots.

The v5p rows for write batching and `verify="deferred"` are from a job on 23 December 2026, the gRPC
rows from jobs on 22 and 23 December 2026, the zstd decode and `GrpcServer` rows from jobs on 22 December 2026, and
the v5p tcp window, `warm_up` and descriptor rows from a job on 22 December 2026, before write batching.
The v6e rows for write batching and `verify="deferred"` are from a job of two hosts on 23 December 2026, the gRPC source, transform stage and `GrpcServer`
rows from a second such job (`GrpcServer` and the read of a single server also from a rerun of it, whose GCS arm read a bucket in the slice's region and gave the decode-from-GCS value; the first job's GCS arm read a bucket in another region and decoded at 1.3 GB/s), the tcp read, window, `warm_up` and descriptor rows from a third, and the descriptor row also from the jobs of the v6e pairs above.

## Known limits

- **`tpu_xfer.dist` moves a payload between engines of the same host count only, and `Exchange`
  has no failover.** Engines with different host counts have different shard layouts, which is
  resharding and stays with the caller. A failed pair of an `Exchange` is reported and not
  retried, and a broadcast whose root fails ends `Failed` until the caller supplies another copy
  with `Broadcast.add_peer`.
- **A broadcast's plan knows a peer's chunks only as far as events and surveys tell it.** The
  chunks it reports a peer holds (`report()["peers"][i]["held"]`) are those the peer started with,
  all of them once it is complete, and what a survey of the nodes gave; between, a peer that has
  landed some chunks may hold more than the plan says.
- **Pageable → HBM and HBM → pageable run at rates that vary by host.** At 64 MiB chunks on the two
  v5p hosts measured, pageable → HBM ran at 64–83 GB/s, 0.57–0.74x of pinned → HBM's 111, below
  the release bar of 0.8x, and HBM → pageable at 52–66 GB/s. Each of these moves runs through a
  ring that the HBM backend allocates for the device as a `pinned_host` array, and libtpu puts
  that array's pages on the NUMA nodes it picks and locks them in memory as it allocates them, so
  the kernel moves none of them to the node asked for: the memory the process holds locked grew by
  the size of each allocation, and the nodes of every allocation's pages were the same after the
  move as before. So the rate depends on how the rings' pages fall across the two sockets, which
  differs from host to host. Where the rate matters, keep the source or the destination in a pool
  allocated for the device (`alloc_pinned(..., device=d)`). On the v7x host measured, pageable →
  HBM ran at 94.9 GB/s, 0.45x the pool's into HBM (211.7), and HBM → pageable at 81.6 GB/s, 0.45x
  a `jax.device_put` loop's (181.1). On the v6e hosts measured, which have one NUMA node, pageable →
  HBM ran at 81.5 GB/s, 0.80x the pool's into HBM (101.8), and HBM → pageable at 77.9 GB/s, 0.67x a
  `jax.device_put` loop's (115.6); in a repeat job pageable → HBM ran at 81.5 GB/s, 0.799x the pool's (102.0),
  where the first job's was 0.801x.
- **GCS → HBM ran at 4.5 GB/s, 0.42x a direct read of the object into host memory** (10.9 GB/s,
  on 16 December 2026). A ring reads each 64 MiB chunk into a slot of its own as 4 GETs of 16 MiB, so it keeps
  at most 4 GETs in flight for each of its slots, against 512 for a direct read. On the v7x host
  measured, GCS → HBM ran at 11.5 GB/s, 0.97x the median of its rounds against ranged GETs (the rounds ranged from
  0.74x to 1.01x), where the same read into pinned memory ran at 15.5 GB/s: the 0.42x of v5p is
  not what v7x showed, and no cause of the difference was found. On the v6e hosts measured, with the bucket in
  the hosts' region, GCS → HBM ran at 7.0 GB/s, 0.66x ranged GETs (9.9; the rounds ranged from 0.44x to 0.83x), where
  the same read into pinned memory ran at 11.7 GB/s (1.03x), and GCS → HBM was 0.60–0.72x of that in each of the three rounds; no cause was found there either. A first job on the same
  slice type, whose bucket was in another region than the hosts, measured 1.2 GB/s, 0.21x ranged GETs (5.8). The v5p and v7x hosts
  measured, and the v6e hosts of the second job, are in the bucket's region.
- **GCS writes run at 0.69–0.79 GB/s, 0.68–0.85x a raw multipart upload of the same bytes** (0.95
  GB/s): pinned → GCS 0.69 (0.68x), pageable → GCS 0.79 (0.85x). The cause is not yet diagnosed.
- **A cross-host request on v5p runs at 19–21.5 GB/s on streams that have just carried traffic, and
  at about 13 GB/s on streams that are new or have been idle for a few seconds.** Every TCP flow on
  these pods ramps up over its first second or so, plain TCP included: 18.1–18.4 GB/s once its
  streams carry traffic, 13.1 timed from the first connect. `Agent.warm_up` carries traffic over a
  pair's streams ahead of the first request, and helps only right before a pull: on v5p the first
  2 GiB pull after it ran at 18.6 GB/s against 11.3 after connecting alone (1.64x, 0.98 of the
  19 GB/s goal), and a pull 2, 5 or 10 s after the warm-up ran at 11.9, 11.8 and 11.7 GB/s, as
  slow as one on streams just connected. On a v7x host, new streams already ran at 38.0 GB/s,
  `warm_up` raised that to 41.8 (inside the noise), and pulls 2, 5 and 10 s after it ran at 41.1,
  39.2 and 36.1: the data does not show that `warm_up` helps there. On the v6e hosts, plain TCP ran at
  18.1 GB/s once its streams carried traffic and 13.2 timed from the first connect, and the first
  2 GiB pull after connecting ran at 10.1 GB/s, after `warm_up` at 17.7 (1.75x, 0.93 of the
  19 GB/s goal), and 2, 5 and 10 s after it at 10.3, 10.4 and 10.4: as slow as a pull just after
  connecting, as on v5p.
- **A tcp read's cost for each descriptor grows with the number of descriptors.** Over tcp into
  host memory, a read took 12.0 µs a descriptor at 2,048 descriptors and 24.5 µs at 32,768 on v5p
  (2.04x, where the goal was at most 1.5x), and on v7x 12.9 µs and 29.3 µs (2.26x) in one job and
  12.9 µs and 41.0 µs (3.19x) in another, with 3 timed rounds that differed by up to 1.6x at 32,768. On v6e it took 13.1 µs at 2,048
  and 19.4 µs at 32,768 (1.48x, with rounds from 1.30x to 1.52x) in one job, and 15.5 and 20.6 µs
  (1.33x) in another, and 13.8 and 19.5 µs (1.41x) in a third.
  A strided entry costs 0.97–1.05x plain descriptors a block. A read of 32,000 16 KiB blocks into
  pinned memory on v7x ran at 25,100 blocks a second, close to the 23,500 of the same blocks into
  HBM, so at that count tcp bounds a read into HBM as much as the HBM write does.
- **On a v7x host with two NICs, the rate of a cross-host read of host memory depends on its
  descriptors.** A read of 32 GiB in 1 GiB descriptors ran at 46.8 GB/s, 0.98x plain TCP over the
  same NICs (47.7). The same bytes in 64 MiB descriptors, with no window, ran at 26.7 GB/s (0.56x)
  between the same kinds of hosts in two jobs, and with `tcp_window_bytes` of 256 or 512 MiB at
  40.1–40.7 GB/s (1.5x the read with no window; the kernel's queues stayed under 150 MiB, so the window
  did not bind, and why it helps is not known). A read of a peer's HBM in 64 MiB descriptors ran at 46.9 GB/s, so the
  slow case is the peer's host memory, and the data does not say why.
- **A gather from more than 4 peers into one host is measured for one reader only.** On v7x it ran
  at 42.9 GB/s from 31 peers and 42.6 from 7 with the default of 4 peers at once, the medians of
  the timed rounds of two jobs. Some rounds ran at a third of the rate or less, with every bound
  tried including all peers at once, for a reason not yet known. Several hosts gathering at once,
  as in an all-gather, were not measured with the bound.
- **On a v6e host with one NIC, a read of 16 GiB of a peer's host memory in 64 MiB descriptors ran at
  19.4 GB/s in one job and at 13.1 in another.** The pair read in 64 MiB chunks ran at 19.4 GB/s
  (1.07x plain TCP, 18.1). The read of gate 4, with no window and with the kernel's TCP queues
  sampled while it ran, ran at 13.1 GB/s (0.69x plain TCP, 19.0 in that job), and in 1 GiB
  descriptors the same job read at 20.5. Windows of 128 to 512 MiB made no difference beyond the
  noise there (0.97–1.06x), and a window of 64 MiB, below the 55 MiB the queues held with no window,
  ran at 0.85x. The data does not say why the two reads of 64 MiB differ.
- **A device's NUMA node, where a host's TPU functions span nodes, is read from libtpu's INFO log,
  a format libtpu does not document.** jax names no device's PCI function, so `device_numa` takes
  the vfio group libtpu opened each chip through from that log (in a directory the caller names)
  and the function in each group from sysfs. Chips are taken to be numbered in the order of the
  devices' `local_hardware_id` within each `core_on_chip`, which no second source has confirmed.
  A device whose chip the log does not name is of no known node. Where the TPU functions span
  nodes, `alloc_pinned` without `numa` raises: pass the device's node as `numa`.
- **Pinned memory that the HBM backend did not allocate for a device moves to and from that device
  through a ring.** tpu-xfer maps no memory for a device's DMA, and on v5p a device imports only
  the `pinned_host` memory allocated for it: a buffer registered by address, a pool allocated
  before the backend was added or for no device, and a pool allocated for another device each
  take the extra host copy of the device's ring, as pageable memory does. A request with any such
  move runs every move of it through rings. Allocate a pool per device with
  `alloc_pinned(..., device=d)` after `add_backend`, or copy into one.
- **A host with no TPU takes 2 to 4 streams to each peer by default, and the first request after
  its streams were closed idle opens new ones.** Reading one large payload from one peer over so
  few streams was not measured against the 32 to 128 that a host with a TPU takes; give
  `tcp_streams` where such a host should fill a link from one peer. New streams run slower for
  their first second on v5p and v6e (see `warm_up`), so a request after a pause longer than the
  idle limit pays that.
- **A stripe that its server has handed to the kernel is counted sent, whether or not its reader
  got it.** The server takes a stripe's bytes from its arm when its send returns, so a stripe that
  fits the buffers of the two ends (a few MiB, which the 1 MiB stripes of a chunk cut over many
  streams do) and whose stream then fails has gone from the arm, and its retry is refused: the
  read fails as it did before retries. A stripe that does not fit them, such as a descriptor of tens of MiB over one
  stream, is asked for again whole. A stripe that lands with the wrong sum is not asked for again.
- **A deferred request is refused where the library fails over or the peer checks.** A read of
  copies fails a corrupt descriptor over to another copy, and a write into a peer's grant is checked
  by the peer, so neither takes `verify="deferred"`. A deferred request's sums are of the kind taken
  where the bytes land, a CRC-32C in host memory, a file or an object and the device checksum in
  device memory: a descriptor with a sum of the other kind is refused, and an agent made with
  `chunk_crc=False` reports no CRC-32C of bytes that landed over tcp. A source descriptor's sum is
  the expected sum of a destination descriptor only where the two cover the same bytes.
- **A group of small descriptors into HBM lands whole, and its program compiles at its first
  write.** A descriptor of a group (up to 1 MiB of descriptors that are whole pages and shorter
  than 1 MiB) lands once the group's last arm has, so a pending grant read into HBM is a group
  behind its arms, and a request's `descs_done` advances by groups. The HBM backend compiles the
  write program of a group of a new shape (the number and sizes of its parts) on its own thread
  when it first writes one, not at registration: run a request of the shape before timing it.
  Scattered blocks of 16 KiB each (10,000 to 32,000, one strided entry or plain descriptors) landed in HBM
  at 0.36–0.37 GB/s on v5p, 0.36–0.44 on v6e and 0.37–0.39 on v7x, about 22,000 blocks a second,
  in 160–504 write programs, not one a block. On v5p that is 9–10x the 0.036–0.040 GB/s of one
  program a block, and 0.45x the 20x aimed at (a block of 16 KiB took about 45 µs). These are rates of 16 KiB
  blocks: they are not the rate of a KV move of larger blocks, which is in the next bullet. The same 16 KiB blocks into
  pinned host memory took 0.8–1.5 GB/s on v5p and v6e (2.1–3.8x the HBM rate), so a larger or more
  concurrent write program might raise the rate; that was not tried. The rates are medians of 3
  timed rounds: the third round of each size ran 1.6–3.4x slower than the first two on v5p and
  1.4–2.5x on v6e, and did not on v7x, and the untimed warm-up round was slower still (3.9–8.2 s
  for 10,000 blocks).
- **A KV move's rate depends on the number and size of its descriptors, not only on its bytes, and the library does not
  merge neighbouring descriptors.** A session of 211, 500 or 7,800 KV blocks of 892,928 bytes (three parts, so three
  descriptors a block) read from a peer's pinned memory into one contiguous window of HBM over tcp ran at 1.3–2.1 GB/s on v5p,
  v6e and v7x (1,400–2,300 blocks a second), whether the blocks were in adjacent slots or not (0.98–1.11x), since each
  descriptor is an arm of its own. The same bytes as one descriptor, or as chunks of 16 blocks of 14.29 MB each, ran 5–22x
  faster (v5p 7–10x, v6e 5–7x, v7x 7–22x; 9.4–14.0, 10.8–14.1 and 13.4–39.7 GB/s), with the chunks at 0.75–1.16x the one
  descriptor. A descriptor merged away saved 110–200 µs. One descriptor for each run of adjacent blocks in the pool (nearly one for each block, the
  parts of a block merged) gained only 1.05–1.56x. A caller that moves a KV session should hand the library merged or chunk-sized
  descriptors: tpu-xfer merges none. The destination was one contiguous window in every layout, so a destination of scattered
  pages was not measured; the slots were random but ascending; two hosts measured, one pair on the v7x slice; and the v6e rates are those of the first of
  the two timed rounds, averaged over two jobs, because the second round of both jobs ran at 0.3–1.1 GB/s at 211 and 500 blocks for a cause not found (see "Features measured").
  It is not a handoff between two engines: no model ran and nothing overlapped.
- **A transform takes each descriptor whole.** A source or destination descriptor of a request with
  a transform is at most `chunk_bytes` long (64 MiB by default), the descriptors of the two sides
  pair by index, the blocks of a strided one each, and none is empty. The destination is host or device memory, never a file, an
  object or a ring of one named; the source is no device memory, no read of copies, no grant of an
  agent of this process, and no lent grant. A transform in Python is `"zstd"` only: any other is a
  Rust implementation of the trait, since a Python callable would hold the GIL on every worker
  thread. A transform that has started runs to its end, so a cancel or a deadline ends the request
  once the transforms running have; the ones not yet started never start.
- **TCP is the only network transport.** There is no RDMA backend, and no `ici` transport for HBM
  → HBM within a slice. HBM → HBM on one host is not supported.
- **No ring route ends in an object.** An object is written in one upload, so HBM → GCS, disk → GCS
  and GCS → GCS are refused. Each takes two requests, through host memory.
- **The `grpc://` source ran below the loader it replaces on v5p and v6e hosts with their default workers.**
  Both hosts of a v5p-16 read both hosts' servers (half of the bytes over loopback) at 8.4 GB/s a
  host with the agent's default 16 runtime workers, and at 12.8 with `runtime_workers=32` (the
  goal was 10.8; the three rounds of the 32-worker run were 10.7, 12.8 and 13.3), because the read
  is CPU-bound, and the 32-worker run spent 14–29% more CPU a GB. Each host reading the other's server alone ran at 8.3 and 10.8
  GB/s. A v7x host, whose default is 53 workers, read at 19.6 GB/s, and 64 channels instead of 32
  made no difference on either (8.25 against 8.19 on v5p; 1.06x on v7x, inside the noise). A v6e host, whose default is 16 workers on 180 CPUs, read at 8.5
  GB/s (8.3 with 64 channels), and each host reading the other's server alone at 5.6 and 6.6 GB/s (6.5 and 7.1 in a repeat job);
  32 workers were not run on v6e. The defaults
  (32 connections, 1,024 reads in flight, 16 MiB ranges) are otherwise untuned. Its keys are the absolute paths a server holds (`grpc://host:port/key` is the key
  `/key`), on plaintext HTTP/2 with no TLS or credentials, and a server whose keys have no leading
  `/` is not read. Creating an object only if none is there (`Objects::put_new`) is refused, and
  `Objects::delete` answers whether the key was listed just before, since the protocol's response
  does not say. A `GrpcServer` takes no writes.
- **No disk or GCS at a peer.** Grants cover memory only. A peer's file is two requests: the peer
  loads it into its memory, and this host reads that memory.
- **No WRITE into a peer's HBM.** The peer reads instead. A grant of device memory is one read over
  TCP.
- **No shared memory between processes on one host:** they use loopback TCP.
- **A strided descriptor is one entry to build, pass and check, and its blocks are planned one by
  one.** Building it, holding it (one `Desc` in Python for any number of blocks) and refusing a bad
  one take constant time, but `request` and `expose` take time linear in the blocks, a batch
  holds a move per block, and a grant holds an arm per block. A strided entry costs the same as
  plain descriptors for each block, in rate (0.97–1.05x) and in planning, which is linear in
  the blocks (a block's planning took 0.8–1.06x as long at 32,000 blocks as at 10,000).
- **Decoding zstd while reading did not keep up with the source on v7x and v6e.** Decoding into host
  memory ran at 23.8 GB/s a host on 24 threads (1.08x `zstandard` with 24 threads), but decoding
  while reading from a `grpc://` server ran at 11.2 GB/s decoded, 0.59x what the same reads
  delivered, and while reading GCS at 6.3 GB/s, 0.34x, where on v5p it kept up (0.95x and 1.0x). The
  source spent 146–154 s (GCS) and 962–975 s (gRPC) waiting for ring slots, which the transform
  frees, and no cause was found: the decode threads and the network workers may compete for CPUs. On v6e,
  decoding into host memory ran at 30.0 GB/s a host (1.07x `zstandard` with 24 threads), decoding
  while reading from a `grpc://` server at 6.2 GB/s decoded, 0.71x what the same reads delivered (7.0 GB/s, 0.72x, in a repeat job),
  and while reading GCS in the hosts' region at 6.6 GB/s, 0.79x, with the source's own rounds ranging 5.4–11.1 GB/s (a first job, whose bucket was
  in another region, decoded at 1.3 GB/s, 0.23x); the sources waited 1,321–2,079 s (gRPC) and 125–148 s
  (GCS, in region; 708–732 s cross-region) for ring slots, and no cause was found there either.
- **In a read of copies, a slow source that stays live holds back the other sources.** A failed
  source is dropped at once. A slow one is not.
- **`tpu_xfer_jax` runs with one JAX stack only:** `jax` and `jaxlib` 0.12.1, and `libtpu`
  0.0.53.1.
- **Linux x86_64 and CPython 3.12–3.13 only.**
- **No compatibility across wire versions:** agents of different wire versions refuse each other.
- **No stable API before 1.0:** a minor version (0.1 to 0.2) may change it.

## Backlogged features

| Feature | Status | Notes |
|---|---|---|
| `ici` transport | Not planned | HBM → HBM within a slice, over the inter-chip interconnect. Multi-controller JAX has no one-sided ICI path: collectives, Pallas remote copies and cross-process `jax.device_put` all need matching calls in lockstep from the processes of one `jax.distributed` cluster, and moves across slices go over DCN. To revisit if two multi-controller engines ever share one slice |
| RDMA backend | Not started | One-hop HBM → remote HBM where the platform exposes RDMA. The TPU hosts measured here show no RDMA device |
| Shared-memory backend | Not started | Two processes on one host at memcpy rates, or with no copy at all, in place of loopback TCP |
| Peer segment store with a write-behind queue | Not started | KV segments held at a peer and written back to an object store in the background |
| io_uring disk backend | Not started | Would replace the disk backend's thread pool if it falls short of raw disk rates |
| C ABI | Not started | A C header over the agent, for runtimes outside Rust and Python |
| More GETs in flight for GCS → HBM | Not started | A ring whose source is an object keeps about 512 GETs in flight, as a direct read does, by cutting each 64 MiB chunk into 32 GETs of 2 MiB. Today a ring keeps at most 4 GETs of 16 MiB in flight for each of its slots, and GCS → HBM ran at 0.42x a direct read. First, measure raw GETs of 2 MiB, to see whether GETs that small reach the rate of 16 MiB GETs |
| Split-ring routing for pageable sources | Not started | For a chip on the source's socket, every other chunk of a pageable → HBM request goes through the ring on the other socket, so that each socket carries about 1.5 bytes of memory traffic for each byte moved, not 2. The predicted ceiling is 118–126 GB/s, above pinned → HBM's 111; it has not been measured |
| Backend capability flags and a versioned backend ABI | Partly done | Flags a caller can query for what each backend does (as NIXL's backends report remote, local, notification and cancel support), and a version of the `Backend` trait and the Python backend protocol that `add_backend` checks for an exact match, so that a backend built for another version is refused at once. Today a backend declares only the memory-kind pairs it moves and whether it lends to peers, a segment store reports its capabilities (`caps`), a peer's metadata says whether it answers watches of arms, and only the wire between agents is versioned with an exact match (`WIRE_VERSION`) |
| Strided descriptors past planning | Not started | A strided entry is expanded at planning, so planning, a backend's batch and a grant's arms stay one per block. A strided move through the `Backend` trait would make planning constant in the entry's blocks. A strided arm on the wire (a count and a stride in a grant's descriptor, and a read of a range of one arm's blocks) would make a tcp read's arms, subscription rows and pulls one for the whole entry, behind a wire bump |
| Cost estimate per backend | Partly done | An optional estimate of a move's cost from each backend, for the planner to choose between the backends and routes of a pair. Today the `route` module estimates the cost of routes the caller defines, from static figures and observed rates, but backends give no estimate, and the planner takes the last added backend that moves the pair |
| One telemetry schema | Not started | One schema for every exporter, with latency histograms and a trace id per transfer, so that a slow transfer can be followed across agents and backends. Today the counters come in separate shapes and nothing exports them: `Agent.stats()`, each request's report, and `HbmBackend.counters` and `.timings` |
| Benchmarks in two layers | Partly done | A raw sweep of each pair and backend over sizes and descriptor counts, and a benchmark sized from a model's KV blocks, layers and batch, as NIXL splits NIXLBench and KVBench. Today the `chunk_diag` example sweeps the TCP chunk transport against plain TCP on one host; nothing sweeps the other backends or sizes a run from a model |

## Contributing

Contributions are welcome.
[`CONTRIBUTING.md`](https://github.com/salaki/tpu-xfer/blob/main/CONTRIBUTING.md) says how to build and test the
code, what a pull request needs and how pull requests merge, and
[`AGENTS.md`](https://github.com/salaki/tpu-xfer/blob/main/AGENTS.md) gives coding agents that change the code the
same in brief. Report a vulnerability privately, as
[`SECURITY.md`](https://github.com/salaki/tpu-xfer/blob/main/SECURITY.md) describes.

## How to cite

If you use tpu-xfer in research or in a published system, please cite it.
[`CITATION.cff`](https://github.com/salaki/tpu-xfer/blob/main/CITATION.cff) has the citation metadata, and
[`NOTICE`](https://github.com/salaki/tpu-xfer/blob/main/NOTICE) has the attribution notice. The entry below takes its
author from `CITATION.cff`.

```bibtex
@software{tpu_xfer,
  title   = {tpu-xfer: A Data-Movement Library for TPU Hosts},
  author  = {nicko},
  version = {0.1.1},
  url     = {https://github.com/salaki/tpu-xfer},
  year    = {2026},
}
```

## License

Licensed under the Apache License, Version 2.0. See [`LICENSE`](https://github.com/salaki/tpu-xfer/blob/main/LICENSE).
The licenses of the Rust crates the `tpu_xfer` extension links are in
[`THIRD_PARTY_LICENSES`](https://github.com/salaki/tpu-xfer/blob/main/THIRD_PARTY_LICENSES).

## Acknowledgements

The agent, registration, descriptor-list and notification model follows NIXL, the NVIDIA Inference
Xfer Library. tpu-xfer is built on tokio, object_store, PyO3, maturin, crc32c, numpy and JAX. We
thank their authors and maintainers.
