# Changelog

All notable changes to tpu-xfer, newest first. The Python packages `tpu-xfer` and `tpu-xfer-jax` and
the Rust crate `tpu-xfer` share one version. Before 1.0, a minor version (0.1 to 0.2) may change
the API.

## 0.1.1 (2 January 2027)

The first published release of the 0.1.0 changes below. The 0.1.0 Release run stopped at the Rust
tests, so 0.1.0 is on neither PyPI nor crates.io.

Fixed:
- `Agent.revoke` (and `Agent::revoke` in Rust) reports a live grant of device memory as revoked.
  When the grant's lending task ended between the revoke and its look at the task, the revoke
  returned false, as for a grant that had ended.
- Eleven of the crate's unit tests could fail on a CI runner, most often on one of 2 to 4 CPUs,
  because each assumed an order that the scheduler does not promise:
  - Two warm-up tests and two tests of arms consumed read the server's count of bytes sent, or of
    arms left, as soon as the client had read the bytes. The server counts a write once the
    write returns, which can be after the client has read it. The tests now wait for the count.
  - A test of many clients' idle streams expected each client to hold a stream for each of its
    two stripes. When the first stripe gives its stream back before the second takes one, the two
    stripes share a stream. Each pull in the test is now of one stripe.
  - Three tests of a source added to a read could see the read end before the source was added,
    or before a source's failure: every byte was already armed. Each now leaves part of the read
    unarmed until the step it tests has happened.
  - A test of many stripes that fail at once let its held stripes go on before it broke their
    streams, so a stripe could land whole or be counted sent, and it let the client see the
    failure a fixed 30 ms after the server's end closed. A stripe asked for again before the
    server has let go of its bytes is out of range, and is not asked for a third time. The test
    now breaks the streams first, and lets the client see the failure once the server has let go.
  - A test that a held root arms each chunk once its own sum is taken looked for the first chunks
    armed by polling, and missed them when it was not scheduled in time. It now reads the order
    the root armed the chunks in, which the relay records in test builds.
  - The thread CPU-time test spun for 0.3 s of wall time and expected 0.2 s of CPU time, which a
    loaded runner does not give one thread. The test now spins on the thread's own CPU clock.

## 0.1.0 (1 January 2027)

New:
- **Broadcast, scatter and many-to-many (`tpu_xfer.dist`, and `tpu_xfer::dist` in Rust).** Moving one
  payload to many hosts no longer needs a tree, a repair loop and a check of every hop written
  again by each framework. A payload is cut in chunks and moves down a chain, a fan-out tree or a
  star: each node arms a chunk for its children once the chunk has landed and its CRC-32C has
  matched the one its parent armed it with, so a flipped byte is caught at the next hop. A node
  whose source fails or stalls, or sends a corrupt chunk, reads the chunks it lacks from other
  holders and keeps those it has. A late joiner, a replacement holder and a replacement root enter
  through one call, `Broadcast.add_peer`; a coordinator that died is replaced by `Broadcast.resume`
  from a snapshot and a survey of the nodes. The plan is a state machine with no thread, port or
  channel: orders and events are JSON that the caller carries. `scatter` offers one source's
  descriptors to many peers, all or none, and `exchange` runs a many-to-many with a bound on the
  reads in flight, reporting a failed pair and completing the rest. `examples/broadcast_tree.py`
  runs a broadcast with one process per node.
- **`Posted::add_source`.** A source added to a read of copies that is running joins it and takes
  the descriptors not landed or in flight, so that no descriptor is read twice.
- **`Agent::relays`.** Lists the relays an agent runs, by broadcast id.
- **A relay's report says when each phase ran.** `RelayReport::phases` gives the first and last time
  chunks landed, held chunks were summed and chunks were armed for children, and the CRC-32C seconds
  taken, so that a slow hop shows whether its checksums are what it waits for. `tpu_xfer.dist` logs
  them at debug level, one line a relay. A relay's `Closed` event carries its phases as they are at
  its close, so that the chunks it armed for children that came after it completed are in them.
- **`Tree.grouped(peers, k)` (`Tree::grouped` in Rust).** A tree that enters each group of a
  `place` level, such as an engine of `["zone", "engine", "host"]`, by one edge and fans out
  inside the group, so that a broadcast over E engines crosses between engines E-1 times.
  `host_first`, which prefers the longest shared prefix for each child, can enter an engine by
  several edges.
- **`tpu_xfer_jax.empty_pinned(words, device)`.** An uninitialized `pinned_host` array of a
  device's, made by a program of no input, with no host bytes copied into it.
- **An `Exchange` logs each pull.** `tpu_xfer.dist` writes, at debug level, where each pull of an
  exchange begins and how it ends: its seconds, bytes and error, so that a pull cut by a node that
  ended can be told from one that waits.

Changed:
- **A Python notification carries the descriptors a write checked.** `Notifications.recv` and
  `try_recv` give `(peer, bytes, verified)` where they gave `(peer, bytes)`: unpack
  `peer, data, verified = notifications.recv()`, or `peer, data, *_ = notifications.recv()`.
  `verified` is as `Notif::verified` is in Rust (below).
- **A write into a peer's grant is checked against the grant's own sums.** The agent that gave a
  write grant with sums on its descriptors fails a write whose landed bytes differ from them, with
  `Integrity` and no notification, and a notification of a write lists the descriptors that were
  checked (`Notif::verified`). A write whose pull fails gives the grant's use back.
- **A stripe whose stream fails is asked for again.** A read over tcp asks for a stripe again on a
  new stream, up to four attempts, once a probe has found its arm live at the server, where it
  failed the whole read before. The server counts a stripe's bytes sent once its send has
  returned. A stream the server closed while idle is replaced without an attempt counted. The
  report counts the retries (`retries`, `retried_stripes`, `retried_bytes`), and the stats do
  (`tcp_retries`).
- **Idle streams are closed, and a host with no TPU function takes 2 to 4 streams to each peer.**
  Clients and servers close streams idle for longer than the gaps at which idle streams were used
  again, and a client forgets the peers it holds no stream to. A host with no TPU function took 32
  streams to each peer.
- **A read over tcp pulls from 4 peers at once.** A read striped across more peers (`Remotes`), or
  reads from more peers at once, pull from each further peer as an earlier peer's pulls end, where
  they pulled from every peer at once: on 7x, one host's gather of 16 GiB ran at 42 GB/s from 1 to 3
  peers and at 11 from 15 or 31. With the bound, the gather from 31 peers ran at 42.9 GB/s, against
  9.9 from all 31 at once in the same job, and from 7 peers at 42.6 in another (the medians of the
  timed rounds into one host; some rounds ran at a third of that or less, with any bound, for a
  reason not yet known). An agent of fewer than 8 streams a peer pulls from as many peers as carry
  32 streams together. `stats()["tcp_sources"]` gives the count.
- **The `crc32c` dependency takes any 0.6 release from 0.6.8**, so that a program that needs a later 0.6 can use
  one `crc32c` with this crate.

Faster:
- **CRC-32Cs are taken at four times the rate on x86_64.** The library sums three runs of a buffer
  at once with the CRC instruction, where the `crc32c` crate's kernel made a call a word: on a Xeon
  8481C one thread sums bytes in cache at 22 GB/s, from 5.3, and from memory at 10.6, from 4.9
  (`examples/crc_rate.rs`). Every CRC-32C the library takes (tcp stripes, reads of copies, disk and
  object reads) uses it; the sums are the same.
- **A relay sums the chunks it holds on several threads.** A root's held chunks, and a node's chunks
  held from the start, are summed by the agent's workers of their memory's node, several at once,
  and each chunk is armed for children as its own sum ends; they were summed one after another, so
  a 3-hop chain of v5p hosts ran at one thread's CRC-32C rate, about 5 GB/s.
- **The HBM backend allocates pinned memory with no host copy.** `HbmBackend.alloc_pinned` makes each
  pool and ring with `empty_pinned`, where it put a host array of the pool's size into the device's
  `pinned_host` memory. On a v5p host, 225 GB of pools took 16.4 s (13.8 GB/s), from 126.6 s
  (1.8 GB/s), and its moves into HBM ran at the same rate. The pools' bytes are unspecified.

Fixed:
- A read that waits at a data server for an arm of a pending grant ends at once when the grant is
  revoked; it waited until some other arm was made, or its deadline.
- A read over tcp whose link breaks fails with the stream's error. When a stripe's retry reached the
  server before the server had seen its earlier send fail, the server answered the retry out of
  range and the read failed as a bad request.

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
