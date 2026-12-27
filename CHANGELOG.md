# Changelog

All notable changes to tpu-xfer, newest first. The Python packages `tpu-xfer` and `tpu-xfer-jax` and
the Rust crate `tpu-xfer` share one version. The API may change before 0.1.

## 0.0.3 (27 December 2026)

New:
- **gRPC key-value servers as a source.** An object url of the form `grpc://host:port/key` is read
  like a GCS object: ranged reads, many in flight, each checked by CRC-32C and requested at the
  generation the lookup reported. `Agent.register_objects` looks up the keys of many servers at
  once. The `grpc` crate feature turns this on, and the Python wheel has it.
- **`GrpcServer`.** Serves registered host memory, read-only, as the values of keys, to such readers.
- **A transform stage.** A request from objects, files, peers' memory or host memory into host or
  device memory can pass each source descriptor through a CPU transform as it lands. Decoding zstd
  is built in (`transform="zstd"` in Python); any other transform is a Rust implementation of the
  `Transform` trait.
- **Deferred verification.** With `verify="deferred"`, a request completes once its bytes have
  landed, and its report holds the sum each destination descriptor landed with and the sum it was
  expected to have, for the caller to compare later. `tpu_xfer.mismatches(report)` lists the
  descriptors that differ.
- **Strided descriptors.** One descriptor can name `count` blocks of the same size at a fixed
  stride (the shape of paged KV cache blocks), on either side of any pair.
- **`Agent.warm_up(peer)`.** Brings the TCP streams to a peer up to speed before the first request.
  On v5p it raised the first 2 GiB pull from 11.3 to 18.6 GB/s, and on v6e from 10.1 to 17.7, when
  called right before the pull, and the streams were slow again after about 2 s idle. On v7x it made no difference beyond the
  noise.
- **`tcp_window_bytes`.** Bounds the bytes an agent has pulled from one peer and not yet landed.
- **Type stubs.** The wheel ships `_native.pyi` and `py.typed`.
- **v7x hosts.** `device_numa` places the devices of one chip, two on a v7x, on the chip's NUMA node.

Changed:
- **Small descriptors into HBM are written in groups.** A request into device memory that reads
  whole pages shorter than 1 MiB (the blocks of a paged cache) moves them in groups of up to 1 MiB,
  one ring slot and one write program each, where each block took one program. Scattered 16 KiB
  blocks (10,000 to 32,000) landed in HBM about 9.5 times faster on v5p, from 0.036–0.040 to
  0.36–0.37 GB/s, in 160–500 programs. That is about half of the 20 times aimed at, and the same blocks
  into pinned host memory ran 2–4 times faster still. v6e (0.36–0.44 GB/s) and v7x (0.37–0.39) were
  measured after the change only. These are rates of 16 KiB blocks, not of a KV move of larger blocks (see
  "Measured" below).
- **Pulls follow the lender's arms.** A read of a pending grant into host memory pulls each
  descriptor as the lender makes it ready, in whatever order, over one subscription on one stream.
- **Wire version 3.** Agents of 0.0.2 (wire version 2) and agents of this version refuse each other
  with a clear error, so upgrade both ends of a transfer together.

Fixed:
- A process whose HBM backend outlived its agent could crash at exit, in jaxlib's unwinder, when the
  backend's thread was inside jax as the interpreter finalized (4 of 30 runs on CPU). The backend
  is now closed at the exit, and a test covers it.

Measured (the numbers are in the README's Performance section, and the misses in Known limits):
- Deferred verification takes one program for a chunk of descriptors into HBM: a pinned-to-HBM
  request of 256 descriptors ran 5.6 times faster on v5p, 3.7 on v6e and 4.7 on v7x. It gained
  nothing for weight-shaped loads (0.98–1.01 of the same loads with sums).
- A strided entry costs 0.97–1.05 times plain descriptors a block, in rate and in planning.
- The `grpc://` source ran at 8.4 GB/s a host on v5p with the default 16 runtime workers, under the
  10.8 GB/s of the loader it replaces, and at 12.8 with `runtime_workers=32`. A v6e host read at
  8.5 GB/s with its default 16 (32 workers were not run), and a v7x host at 19.6 GB/s with its
  default 53. 64 channels gave no gain over 32 on any of the three.
- A tcp read's cost for each descriptor grew with the descriptor count: from 2,048 to 32,768
  descriptors it grew 2.0 times on v5p and 2.3–3.2 times on v7x, not the 1.5 times aimed at, and
  1.3–1.5 times on v6e.
- Decoding zstd while reading kept up with the source on v5p (0.95 and 1.0 of the source's rate) and
  not on v7x (0.59 from gRPC, 0.34 from GCS) or v6e (0.71 and 0.72 from gRPC in two jobs, and 0.79 from GCS with the bucket
  in the hosts' region; 0.23 in a first job whose bucket was in another region).
- On a v7x host, a read of a peer's host memory in 64 MiB descriptors with no window ran at
  26.7 GB/s, 0.56 of plain TCP over its two NICs. In 1 GiB descriptors it ran at 46.8 GB/s, 0.98 of plain TCP.
  On a v6e host, with one NIC, a read of 16 GiB in 1 GiB descriptors ran at 20.5 GB/s, 1.08 of
  plain TCP; in 64 MiB descriptors it ran at 19.4 GB/s as a pair and at 13.1 in the window
  gate's read with no window, and windows of 128 to 512 MiB made no difference beyond the noise
  (they gave 1.5 times on v7x).
- On a v6e host with the bucket in the hosts' region, GCS → HBM ran at 0.66 of a direct read (7.0 against 9.9 GB/s, rounds 0.44–0.83;
  v5p 0.42, v7x 0.97); a first job with the bucket in another region measured 0.21 (1.2 against 5.8). Pageable → HBM ran at 81.5 GB/s,
  0.801 and 0.799 of the pool into HBM in two jobs, at the release bar. The v6e jobs read
  16 GiB from a peer and moved 4 GiB through HBM, where v7x read 32 GiB and moved 16 GiB.
- A KV move's rate depends on the number and size of its descriptors, not only on its bytes, and the
  library does not merge neighbouring descriptors: a session of 211, 500 or 7,800 blocks of 892,928
  bytes (three descriptors a block) from a peer's pinned memory into one window of HBM over tcp ran at
  1.3–2.1 GB/s with a descriptor for each part of each block, on v5p, v6e and v7x. The same bytes as
  one descriptor, or in chunks of 16 blocks, ran 5–22 times faster (v5p 7–10, v6e 5–7, v7x 7–22; 9.4–14.0,
  10.8–14.1 and 13.4–39.7 GB/s). Merge adjacent descriptors, or pack blocks into chunk-sized ones, for
  KV-sized moves. The destination was one contiguous window, so scattered pages were not measured; the
  v6e rates are those of the first timed round of two jobs, because the second round of both ran at 0.3–1.1 GB/s
  in every layout at 211 and 500 blocks.
- In each job on the 16-host v7x slice, two hosts measured, and the v6e jobs had two hosts; no job
  measured a rate across more than two hosts.

## 0.0.2 (21 December 2026)

The first release on PyPI and crates.io, published from a tag by trusted publishing.

New:
- **Pinned memory per device.** The pools and rings of each device are `pinned_host` arrays that
  JAX allocates for that device, placed on the device's NUMA node in huge pages as far as the kernel
  moves them. tpu-xfer maps no memory for DMA itself and uses no private jaxlib binding.
  `Agent.alloc_pinned(..., device=d)` allocates a pool for a device, and pinned memory that no
  device owns moves to and from HBM through a ring.
- **`jax_transfer`, an experimental backend.** `tpu_xfer_jax.experimental.JaxTransferBackend` reads
  a peer's HBM into this process's HBM through JAX's transfer server. It is off unless a caller adds
  it.
- **Exact checksums of narrow floats on a TPU.** The device checksum sums the raw bits of bfloat16
  and 8-bit float arrays, NaN payloads and denormals included. `canonical_checksum` gives the sum of
  the values as a TPU program leaves them.
- **`ring_slots_per_device`** sets the slots of each device's rings.

Changed:
- A device region's array can be read while another thread replaces it.

## 0.0.1 (16 December 2026)

The first public source release, on GitHub only: no package was uploaded to PyPI or crates.io.

- **Agents and requests.** One agent per process registers memory and plans requests that are
  posted any number of times, with completion, cancel, deadlines, admission limits and
  notifications. There is no daemon.
- **Five kinds of memory:** pageable host memory, pinned host memory, local files, objects (GCS and
  local directories) and TPU HBM, through the `memcpy`, `tcp`, `disk`, `object` and `hbm` backends.
- **Multi-hop routes.** Pairs that no backend moves directly run through a ring of pinned host
  memory, in chunks, so that the hops overlap.
- **Across hosts.** Grants let a peer read or write a descriptor list; each chunk is striped over
  many TCP streams. Reads of copies fail over between peers that hold the same bytes.
- **Checked transfers.** Each descriptor's CRC-32C is taken as it lands, and a device checksum is
  taken for HBM.
- **A KV segment store:** create-only segments in memory, in a fake, or as objects.
- **Python and Rust.** An abi3 wheel for CPython 3.12 and 3.13, whose waits release the GIL, and
  the Rust crate. The HBM client is the separate package `tpu-xfer-jax`.
- **Measured.** Every supported pair was timed against its raw baseline in one TPU v5p job.
