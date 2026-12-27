"""Requests through a ring of pinned memory, in two hops, with tpu_xfer's HBM backend on CPU
devices: pageable memory, a file and an object into device memory and back, chunk by chunk,
checked by the device checksum where each descriptor lands; device memory into a file; a peer
process's host memory into device memory and into a file; a peer process's device memory, lent
chunk by chunk as each lands in its host memory, into this process's device memory and into a
file; a request cancelled mid-ring; and a process that exits with a request in its ring. CPU has
no kDLTPUHost import: a copy into pinned_host memory stands in for it."""

import json
import os
import subprocess
import sys
import threading
import time

import google_crc32c
import jax
import numpy as np
import pytest
import tpu_xfer as xfer
import tpu_xfer_jax as xjax
from jax.sharding import SingleDeviceSharding

CHUNK = 64 << 10


def _imported(slot, device):
    """CPU's stand-in for `xjax.import_pinned`: `slot` copied into `device`'s pinned_host
    memory."""
    return jax.device_put(np.array(slot), SingleDeviceSharding(device, memory_kind="pinned_host"))


def _words(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 2**32, n, dtype=np.uint32)


def _agent(name: str, **kw) -> xfer.Agent:
    agent = xfer.Agent(name, **kw)
    agent.add_backend(xjax.HbmBackend(import_pinned=_imported))
    return agent


def _device(agent, n: int) -> xfer.Region:
    (region,) = agent.register_device(jax.device_put(np.zeros(n, np.uint32), jax.devices()[0]))
    return region


def _summed(descs: xfer.DescList, words: np.ndarray) -> xfer.DescList:
    """`descs` of a device region, each with the device checksum of its part of `words`."""

    def summed(d):
        part = words[d.offset // 4 : (d.offset + d.nbytes) // 4]
        lanes = xjax.checksum_host(part, (d.offset // 4,))
        return d.with_sum(device_sum=(int(lanes[0]), int(lanes[1])))

    return xfer.DescList([summed(descs[i]) for i in range(len(descs))])


def test_pageable_memory_moves_into_device_memory_and_back_chunk_by_chunk():
    agent = _agent("a")
    n = 5 * CHUNK // 4 + 1024
    want = _words(n, 0)
    src = agent.register_host(want.view(np.uint8))
    hbm = _device(agent, n)

    def halves(r):
        return r.descs(chunk_bytes=2 * n)

    report = agent.request(halves(src), _summed(halves(hbm), want), chunk_bytes=CHUNK).post().wait()
    assert report["bytes"] == 4 * n
    # The ring's two hops, a batch each a chunk: 6 chunks, the last of each half shorter.
    assert [(h["backend"], h["batches"], h["bytes"]) for h in report["hops"]] == [
        ("memcpy", 6, 4 * n),
        ("hbm", 6, 4 * n),
    ]
    assert report["ring_wait_s"] >= 0
    np.testing.assert_array_equal(np.asarray(hbm.owner.array), want)
    back = np.zeros(n, np.uint32)
    agent.request(hbm.descs(), agent.register_host(back.view(np.uint8)).descs(),
                  chunk_bytes=CHUNK).post().wait()  # fmt: skip
    np.testing.assert_array_equal(back, want)
    # A device sum other than that of a descriptor's chunks where they landed fails the request.
    bad = _summed(halves(hbm), want)
    bad = xfer.DescList([bad[0], bad[1].with_sum(device_sum=(1, 2))])
    with pytest.raises(xfer.IntegrityError, match="descriptor 1"):
        agent.request(halves(src), bad, chunk_bytes=CHUNK).post().wait()


def test_an_integrity_error_names_its_descriptor_and_the_sums_expected_and_got():
    src = xfer.Agent("src", listen="127.0.0.1:0")
    dst = _agent("dst", listen="127.0.0.1:0")
    n = 2 * CHUNK // 4
    want = _words(n, 7)
    pieces = want.view(np.uint8)
    crcs = [google_crc32c.value(pieces[k * CHUNK : (k + 1) * CHUNK].tobytes()) for k in (0, 1)]
    # A peer's pieces armed with their CRC-32Cs, the second's wrong, read through a ring into
    # device memory: the error names the piece, the CRC it was armed with and the one it had.
    held = src.register_host(pieces)
    grant = src.expose(held.descs(chunk_bytes=CHUNK), pending=True)
    src.landed(grant, [0, 1], sums=[crcs[0], crcs[1] ^ 1])
    meta = json.loads(src.local_meta())
    meta["process"] ^= 1
    peer = dst.load_remote(json.dumps(meta).encode())
    hbm = _device(dst, n)
    into = hbm.descs(chunk_bytes=CHUNK)
    with pytest.raises(xfer.IntegrityError, match="descriptor 1") as e:
        dst.request(xfer.Remote(peer, grant), into, chunk_bytes=CHUNK).post().wait()
    assert (e.value.desc, e.value.expected, e.value.got) == (1, crcs[1] ^ 1, crcs[1])
    # A device checksum as its two lanes.
    src_host = dst.register_host(want.view(np.uint8))
    bad = _summed(into, want)
    bad = xfer.DescList([bad[0].with_sum(device_sum=(1, 2)), bad[1]])
    with pytest.raises(xfer.IntegrityError) as e:
        dst.request(src_host.descs(chunk_bytes=CHUNK), bad, chunk_bytes=CHUNK).post().wait()
    good = _summed(into, want)[0].device_sum
    assert (e.value.desc, e.value.expected, e.value.got) == (0, (1, 2), good)


def test_a_file_and_an_object_move_into_device_memory_through_a_named_ring(tmp_path):
    agent = _agent("a")
    n = 3 * CHUNK // 4
    ring = agent.alloc_pinned(CHUNK, piece_bytes=CHUNK, device=jax.devices()[0])
    for i, name in enumerate(["f.bin", "o.bin"]):
        want = _words(n, 1 + i)
        (tmp_path / name).write_bytes(want.tobytes())
        if name == "f.bin":
            src = agent.register_file(str(tmp_path / name), 4 * n)
        else:
            src = agent.register_object(str(tmp_path / name))
        hbm = _device(agent, n)
        agent.request(src.descs(), hbm.descs(), chunk_bytes=CHUNK, ring=ring).post().wait()
        np.testing.assert_array_equal(np.asarray(hbm.owner.array), want)
        # The ring's one slot carried every chunk, the last one last.
        np.testing.assert_array_equal(xfer.host_array(ring, np.uint32), want[-CHUNK // 4 :])


def test_device_memory_lands_in_a_file_through_a_ring(tmp_path):
    agent = _agent("a")
    n = 5 * CHUNK // 4 + 1024
    want = _words(n, 8)
    (hbm,) = agent.register_device(jax.device_put(want, jax.devices()[0]))
    dst = agent.register_file(str(tmp_path / "f.bin"), 4 * n, write=True)
    report = agent.request(hbm.descs(), dst.descs(), chunk_bytes=CHUNK).post().wait()
    assert [h["backend"] for h in report["hops"]] == ["hbm", "disk"]
    np.testing.assert_array_equal(np.fromfile(tmp_path / "f.bin", np.uint32), want)


class _Paused(xjax.HbmBackend):
    """An `HbmBackend` whose thread waits, once `after` moves have finished, until `go` is set."""

    def __init__(self, after: int):
        self.after, self.finished = after, 0
        self.reached, self.go = threading.Event(), threading.Event()
        super().__init__(import_pinned=_imported)

    def _finish(self, *args) -> None:
        super()._finish(*args)
        self.finished += 1
        if self.finished == self.after:
            self.reached.set()
            self.go.wait()


def test_a_request_cancelled_mid_ring_ends_with_nothing_landing_after():
    agent, hbm = xfer.Agent("a"), _Paused(after=4)
    agent.add_backend(hbm)
    chunks = 32
    n = chunks * CHUNK // 4
    want = _words(n, 3)
    src = agent.register_host(want.view(np.uint8))
    region = _device(agent, n)
    posted = agent.request(src.descs(), region.descs(), chunk_bytes=CHUNK).post()
    assert hbm.reached.wait(60)
    posted.cancel()
    hbm.go.set()
    with pytest.raises(xfer.Cancelled):
        posted.wait(timeout_s=60)
    at_end = np.asarray(region.owner.array).copy()
    time.sleep(0.2)
    np.testing.assert_array_equal(np.asarray(region.owner.array), at_end)
    # Some chunks landed, and not all; the backend holds nothing of the request.
    landed = [np.array_equal(at_end[k * CHUNK // 4 : (k + 1) * CHUNK // 4],
                             want[k * CHUNK // 4 : (k + 1) * CHUNK // 4]) for k in range(chunks)]  # fmt: skip
    assert 4 <= sum(landed) < chunks, sum(landed)
    assert not (hbm._live or hbm._queued or hbm._flight or hbm._ending or hbm._summing)


def test_the_write_program_is_compiled_at_registration_for_pieces_and_ring_chunks(monkeypatch):
    # The moves of a batch are written one program a piece here, not grouped by their sizes.
    monkeypatch.setattr(xjax, "GROUP_BYTES", 0)
    # The size of each compile of the program that writes a move's words into a part of a
    # device region, and the thread it ran on.
    compiles = []
    compile_writer = xjax._compile_writer

    def recorded(region_words, parts, device):
        compiles.append((parts, threading.current_thread().name))
        return compile_writer(region_words, parts, device)

    monkeypatch.setattr(xjax, "_compile_writer", recorded)
    agent, hbm = xfer.Agent("a"), xjax.HbmBackend(import_pinned=_imported)
    agent.add_backend(hbm)
    n = 16 * CHUNK // 4
    region = _device(agent, n)
    pool = agent.alloc_pinned(4 * n, piece_bytes=4 * CHUNK, device=jax.devices()[0])
    # Moves of a whole piece of the pool.
    want = _words(n, 4)
    xfer.host_array(pool, np.uint32)[:] = want
    agent.request(
        pool.descs(chunk_bytes=4 * CHUNK), region.descs(chunk_bytes=4 * CHUNK)
    ).post().wait()
    np.testing.assert_array_equal(np.asarray(region.owner.array), want)
    # Pageable memory through a ring, in chunks of CHUNK cut from runs of half-chunk descriptors.
    want = _words(n, 5)
    src = agent.register_host(want.view(np.uint8))
    agent.request(src.descs(chunk_bytes=CHUNK // 2), region.descs(chunk_bytes=CHUNK // 2),
                  chunk_bytes=CHUNK).post().wait()  # fmt: skip
    np.testing.assert_array_equal(np.asarray(region.owner.array), want)
    # Moves of a size no region registered, joined up to a piece: compiled at their first write.
    want = _words(n, 6)
    xfer.host_array(pool, np.uint32)[:] = want
    agent.request(
        pool.descs(chunk_bytes=CHUNK // 4), region.descs(chunk_bytes=CHUNK // 4)
    ).post().wait()
    np.testing.assert_array_equal(np.asarray(region.owner.array), want)
    threads = {}
    for parts, thread in compiles:
        threads.setdefault(tuple(4 * n for n in parts), []).append(thread)
    compiled = f"{hbm.thread.name}-compile"
    # At registration, once each: for moves of a piece and of a ring chunk.
    for sizes in [(4 * CHUNK,), (CHUNK,)]:
        (thread,) = threads.pop(sizes)
        assert thread.startswith(compiled), (sizes, thread)
    # Moves of the size no region registered, sixteen to a piece of the pool: one compile, on the
    # backend's thread.
    assert threads == {(CHUNK // 4,) * 16: [hbm.thread.name]}, threads


_EXITS = r"""
import atexit, sys


# Registered before tpu_xfer is imported: run after its shutdown.
def last():
    print("TPU_XFER_TEST_HBM_THREAD_ALIVE", hbm.thread.is_alive(), flush=True)
    print("TPU_XFER_TEST_LAST_ATEXIT", flush=True)


atexit.register(last)
import jax
import numpy as np
import tpu_xfer as xfer
from jax.sharding import SingleDeviceSharding
import tpu_xfer_jax as xjax


def imported(slot, device):
    return jax.device_put(np.array(slot), SingleDeviceSharding(device, memory_kind="pinned_host"))


class Hbm(xjax.HbmBackend):
    def alloc_pinned(self, nbytes, node, device):
        address, owner = super().alloc_pinned(nbytes, node, device)
        print("TPU_XFER_TEST_ALLOCATED", address, flush=True)
        return address, owner

    def deregister(self, info):
        super().deregister(info)
        if info["kind"] == "pinned":
            print("TPU_XFER_TEST_DEREGISTERED", info["address"], flush=True)


agent = xfer.Agent("a")
hbm = Hbm(import_pinned=imported)
agent.add_backend(hbm)
n = (64 << 20) // 4
(region,) = agent.register_device(jax.device_put(np.zeros(n, np.uint32), jax.devices()[0]))
src = agent.register_host(np.ones(n, np.uint32).view(np.uint8))
posted = agent.request(src.descs(), region.descs(), chunk_bytes=64 << 10).post()
print("TPU_XFER_TEST_POSTED", flush=True)
"""


def test_a_process_that_exits_with_a_request_in_its_ring_ends_cleanly_its_ring_let_go():
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    got = subprocess.run([sys.executable, "-c", _EXITS], check=False, env=env,
                         capture_output=True, text=True, timeout=300)  # fmt: skip
    assert got.returncode == 0, (got.returncode, got.stderr[-4000:])
    lines = got.stdout.splitlines()
    assert "TPU_XFER_TEST_POSTED" in lines, got.stdout
    made = [x.split()[1] for x in lines if x.startswith("TPU_XFER_TEST_ALLOCATED")]
    gone = [x.split()[1] for x in lines if x.startswith("TPU_XFER_TEST_DEREGISTERED")]
    # The ring, of the backend's memory, let go at exit before the interpreter finalized.
    assert made and sorted(gone) == sorted(made), got.stdout
    last = lines.index("TPU_XFER_TEST_LAST_ATEXIT")
    assert all(i < last for i, x in enumerate(lines) if x.startswith("TPU_XFER_TEST_DEREGISTERED"))
    # The HBM backend's thread ended at the shutdown, not left in jax's calls to finalize.
    assert "TPU_XFER_TEST_HBM_THREAD_ALIVE False" in lines, got.stdout


_DROPPED = r"""
import gc
import sys
import threading
import time
import jax
import numpy as np
import tpu_xfer as xfer
import tpu_xfer_jax as xjax
from jax.sharding import SingleDeviceSharding

ended = threading.Event()


def imported(slot, device):
    return jax.device_put(np.array(slot), SingleDeviceSharding(device, memory_kind="pinned_host"))


def work():
    # A jitted function's first call traces it under jaxlib's frames, and the sleep leaves the
    # GIL there.
    @jax.jit
    def f(x):
        time.sleep(1.0)
        return x + 1

    f(np.zeros(4, np.uint32))
    print("TPU_XFER_TEST_WORK_DONE", flush=True)
    ended.set()


class Finalizing:
    # Garbage in a cycle, which the collector frees only in the interpreter's finalization (it
    # is off), and whose sleep there, with the GIL released, is where a thread that returns from
    # jaxlib's frames wakes: the interpreter ends it there. The sleep ends once the work has.
    def __init__(self):
        self.cycle = self

    def __del__(self, ended=ended, sleep=time.sleep):
        for _ in range(30):
            if ended.is_set():
                break
            sleep(0.1)


kept = []


def load(keep):
    agent = xfer.Agent("a")
    hbm = xjax.HbmBackend(import_pinned=imported)
    agent.add_backend(hbm)
    n = (64 << 10) // 4
    (region,) = agent.register_device(jax.device_put(np.zeros(n, np.uint32), jax.devices()[0]))
    src = agent.register_host(np.ones(n, np.uint32).view(np.uint8))
    agent.request(src.descs(), region.descs()).post().wait()
    hbm.call(work)
    if keep:
        kept.append((agent, hbm, region, src))


gc.disable()
load(sys.argv[1] == "keep")
Finalizing()
"""


@pytest.mark.parametrize("keep", ["keep", "drop"])
def test_a_process_ends_the_thread_of_a_backend_whose_agent_it_dropped_before_the_exit(keep):
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    got = subprocess.run([sys.executable, "-c", _DROPPED, keep], check=False, env=env,
                         capture_output=True, text=True, timeout=300)  # fmt: skip
    # Where the thread is still in jaxlib's frames at the interpreter's finalization, it is ended
    # by an unwind of its stack that jaxlib's unwinder crashes in.
    assert got.returncode == 0, (got.returncode, got.stderr[-4000:])
    assert "TPU_XFER_TEST_WORK_DONE" in got.stdout.splitlines(), got.stdout


_PEER = r"""
import os, sys, time
import numpy as np
import tpu_xfer as xfer

out, device, chunk = sys.argv[1], sys.argv[2] == "device", int(sys.argv[3])
agent = xfer.Agent("peer", listen="127.0.0.1:0")
words = np.random.default_rng(7).integers(0, 2**32, 4 * chunk // 4, dtype=np.uint32)
if device:
    import jax
    import tpu_xfer_jax as xjax
    from jax.sharding import SingleDeviceSharding

    def imported(slot, d):
        return jax.device_put(np.array(slot), SingleDeviceSharding(d, memory_kind="pinned_host"))

    # CPU has no kDLTPUHost import: the ring's slots, which the lent words land in, are imported
    # by a copy.
    agent.add_backend(xjax.HbmBackend(import_pinned=imported))
    (region,) = agent.register_device(jax.device_put(words, jax.devices()[0]))
else:
    region = agent.register_host(words.view(np.uint8))
grant = agent.expose(region.descs(chunk_bytes=chunk), deadline_s=60)


def put(name, b):
    with open(out + name + ".tmp", "wb") as f:
        f.write(b)
    os.rename(out + name + ".tmp", out + name)


put(".meta", agent.local_meta())
put(".grant", grant.to_bytes())
deadline = time.monotonic() + 60
while not os.path.exists(out + ".done") and time.monotonic() < deadline:
    time.sleep(0.05)
"""


@pytest.mark.parametrize("into", ["device", "file"])
@pytest.mark.parametrize("memory", ["host", "device"])
def test_a_peer_process_memory_lands_in_device_memory_or_a_file_through_the_ring(
    tmp_path, memory, into
):
    out = str(tmp_path / "peer")
    peer = subprocess.Popen([sys.executable, "-c", _PEER, out, memory, str(CHUNK)])
    try:
        deadline = time.monotonic() + 120
        while not os.path.exists(out + ".grant"):
            assert time.monotonic() < deadline and peer.poll() is None, peer.poll()
            time.sleep(0.05)
        agent = _agent("me", listen="127.0.0.1:0")
        with open(out + ".meta", "rb") as f:
            remote = agent.load_remote(f.read())
        with open(out + ".grant", "rb") as f:
            grant = xfer.Grant.from_bytes(f.read())
        n = grant.nbytes // 4
        want = np.random.default_rng(7).integers(0, 2**32, n, dtype=np.uint32)
        if into == "device":
            hbm = _device(agent, n)
            dst = _summed(hbm.descs(chunk_bytes=CHUNK), want)
        else:
            dst = agent.register_file(str(tmp_path / "f.bin"), 4 * n, write=True).descs()
        req = agent.request(xfer.Remote(remote, grant), dst, chunk_bytes=CHUNK)
        report = req.post().wait(timeout_s=60)
        if into == "device":
            np.testing.assert_array_equal(np.asarray(hbm.owner.array), want)
        else:
            assert [h["backend"] for h in report["hops"]] == ["tcp", "disk"]
            np.testing.assert_array_equal(np.fromfile(tmp_path / "f.bin", np.uint32), want)
        open(out + ".done", "w").close()
        assert peer.wait(timeout=60) == 0
    finally:
        if peer.poll() is None:
            peer.kill()
            peer.wait()
