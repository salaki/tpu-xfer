"""tpu_xfer's HBM client, the package `tpu_xfer_jax`, its backend (`HbmBackend`) as an agent's
backend, on CPU devices (whose pinned_host memory takes the same puts as a TPU's): pinned pools
into device regions and back, checked by the device checksum taken where the bytes land, a part
of a region written in place, the agent's pools and rings allocated by the backend as pinned_host
arrays of each device's, the pinned memory it did not allocate, or allocated for another device,
moved through the device's own ring;
each device's TPU PCI function and NUMA node, from fake sysfs trees and libtpu logs; the jax,
jaxlib and libtpu versions the package imports with and requires; and the core package, which
imports and requires no jax. CPU has no kDLTPUHost import: a copy into pinned_host memory stands
in for it, which refuses, as libtpu does, a slot of memory not allocated for its device."""

import importlib.metadata
import os
import subprocess
import sys
import threading
import time

import jax
import numpy as np
import pytest
import tpu_xfer as xfer
import tpu_xfer_jax as xjax
from jax.sharding import NamedSharding, SingleDeviceSharding
from jax.sharding import PartitionSpec as P
from packaging.requirements import Requirement

# libtpu's refusal of an import of host memory that no DMA mapping of the device holds whole.
UNMAPPED = (
    "data must be already DMA mapped for the given location and contiguous within a single DMA "
    "mapped buffer"
)


def _imported(slot, device):
    """CPU's stand-in for `xjax.import_pinned`: `slot` copied into `device`'s pinned_host memory.
    As libtpu does on v5p, it refuses a slot that does not lie within one pinned_host array of
    `device`'s: a device's DMA reaches only the pinned memory allocated for it."""
    at, end = slot.ctypes.data, slot.ctypes.data + slot.nbytes
    if not any(x.sharding.memory_kind == "pinned_host" and x.devices() == {device}
               and x.unsafe_buffer_pointer() <= at <= end <= x.unsafe_buffer_pointer() + x.nbytes
               for x in jax.live_arrays() if not x.is_deleted()):  # fmt: skip
        raise RuntimeError(UNMAPPED)
    return jax.device_put(np.array(slot), SingleDeviceSharding(device, memory_kind="pinned_host"))


def _hbm(**kw) -> xjax.HbmBackend:
    """An `HbmBackend` of `kw` that imports slots by CPU's stand-in."""
    return xjax.HbmBackend(import_pinned=_imported, **kw)


def _words(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 2**32, n, dtype=np.uint32)


def _summed(region, words: np.ndarray, parts: int) -> xfer.DescList:
    """`region` in `parts` equal descriptors, each with the device checksum of its `words` at
    their word index in the region."""
    n = len(words) // parts
    return xfer.DescList([
        region.desc(4 * i * n, 4 * n,
                    device_sum=tuple(int(v) for v in xjax.checksum_host(words[i * n : (i + 1) * n], (i * n,))))
        for i in range(parts)
    ])  # fmt: skip


def test_a_pool_moves_into_device_memory_checked_where_it_lands_and_back():
    agent = xfer.Agent("a")
    hbm = _hbm()
    agent.add_backend(hbm)
    n, d = 64 << 10, jax.devices()[0]
    want = _words(n, 0)
    up = agent.alloc_pinned(4 * n, piece_bytes=4 * n, device=d)
    xfer.host_array(up, np.uint32)[:] = want
    x = jax.device_put(np.zeros(n, np.uint32), d)
    (region,) = agent.register_device(x)
    assert (region.kind, region.nbytes) == ("device", 4 * n)
    agent.request(up.descs(chunk_bytes=n), _summed(region, want, 4)).post().wait()
    np.testing.assert_array_equal(np.asarray(region.owner.array), want)
    down = agent.alloc_pinned(4 * n, piece_bytes=4 * n, device=d)
    agent.request(region.descs(chunk_bytes=2 * n), down.descs(chunk_bytes=2 * n)).post().wait()
    np.testing.assert_array_equal(xfer.host_array(down, np.uint32), want)
    assert hbm.thread.name == "tpu-xfer-hbm-puts"
    # A device sum other than that of the words where they landed fails the move.
    summed = _summed(region, want, 4)
    bad = [summed[i] for i in range(4)]
    bad[3] = bad[3].with_sum(device_sum=(1, 2))
    with pytest.raises(xfer.IntegrityError, match="descriptor 3"):
        agent.request(up.descs(chunk_bytes=n), xfer.DescList(bad)).post().wait()


def test_a_backend_imports_each_slot_it_moves_into_a_device_by_the_import_it_is_made_with():
    """The import a backend is made with puts each slot it moves into device memory on its
    device, and the module's `import_pinned` stays the package's own."""
    real = xjax.import_pinned
    seen = []

    def imported(slot, device):
        seen.append((slot.nbytes, device))
        return _imported(slot, device)

    agent = xfer.Agent("a")
    agent.add_backend(xjax.HbmBackend(import_pinned=imported))
    n = 16 << 10
    want = _words(n, 9)
    src = agent.alloc_pinned(4 * n, piece_bytes=4 * n, device=jax.devices()[0])
    xfer.host_array(src, np.uint32)[:] = want
    (region,) = agent.register_device(jax.device_put(np.zeros(n, np.uint32), jax.devices()[0]))
    agent.request(src.descs(chunk_bytes=2 * n), region.descs(chunk_bytes=2 * n)).post().wait()
    np.testing.assert_array_equal(np.asarray(region.owner.array), want)
    assert seen and {d for _, d in seen} == {jax.devices()[0]}, seen
    assert sum(nbytes for nbytes, _ in seen) == 4 * n, seen
    assert xjax.import_pinned is real and real.__module__ == "tpu_xfer_jax"


def test_the_backends_thread_is_pinned_to_the_cpus_of_no_memcpy_worker():
    hbm = _hbm()
    assert hbm.cpus == xfer.worker_free_cpus()
    ran = []
    hbm.call(lambda: ran.append(os.sched_getaffinity(0)))
    hbm.stop()
    # Unpinned where every core has a worker.
    assert ran == [set(hbm.cpus) or os.sched_getaffinity(0)]


# A compiled program's alias of output {} (its one output) to parameter 0, the slot.
SLOT_ALIAS = "input_output_alias={ {}: (0, {}, "


def test_a_move_out_of_a_device_lands_in_its_slot_by_a_program_aliasing_the_donated_import():
    """A move out of a device imports its destination span whole, as a move into one imports its
    source, and copies the region's words into the import by a program whose output aliases the
    donated import, on no thread of the backend's own. CPU's runtime copies a donated import
    rather than aliasing it, so this checks the program and the bytes, not that they land in the
    span itself."""
    imports = []

    def imported(slot, device):
        imports.append((slot.ctypes.data, slot.nbytes, _imported(slot, device)))
        return imports[-1][2]

    agent, hbm = xfer.Agent("a"), xjax.HbmBackend(import_pinned=imported)
    agent.add_backend(hbm)
    n, d = 16 << 10, jax.devices()[0]
    want = _words(n, 10)
    (region,) = agent.register_device(jax.device_put(want, d))
    down = agent.alloc_pinned(12 * n, piece_bytes=4 * n, device=d)
    host = xfer.host_array(down, np.uint32)
    host[:] = 0
    # Across the second and third pieces, a quarter of the region a move, none crossing a piece.
    dst = down.descs(6 * n, 4 * n, chunk_bytes=n)
    agent.request(region.descs(chunk_bytes=n), dst).post().wait()
    np.testing.assert_array_equal(host[6 * n // 4 : 10 * n // 4], want)
    assert not host[: 6 * n // 4].any() and not host[10 * n // 4 :].any()
    spans = [(down.address + 6 * n + k * n, n) for k in range(4)]
    assert sorted((at, nbytes) for at, nbytes, _ in imports) == spans, imports
    assert all(x.is_deleted() for *_, x in imports)
    prefix = f"{hbm.thread.name}-copy"
    assert not [t.name for t in threading.enumerate() if t.name.startswith(prefix)]
    slot = jax.ShapeDtypeStruct((n // 4,), np.uint32, sharding=imports[0][2].sharding)
    words = jax.ShapeDtypeStruct((n // 4,), np.uint32, sharding=SingleDeviceSharding(d))
    lowered = xjax._into_slot(d).lower(slot, words)
    assert "tf.aliasing_output = 0" in lowered.as_text()
    assert SLOT_ALIAS in lowered.compile().as_text()


def test_a_move_out_of_a_device_whose_output_is_not_its_slot_is_copied_into_it_and_counted():
    """Where the copy's output is not the slot, as on CPU, whose import is a copy and whose
    runtime never aliases a donated input, each move's output is copied into its span and counted
    in `slot_copies`, every byte exact and none outside the spans written."""
    agent, hbm = xfer.Agent("a"), _hbm()
    agent.add_backend(hbm)
    n, d = 16 << 10, jax.devices()[0]
    want = _words(n, 11)
    (region,) = agent.register_device(jax.device_put(want, d))
    down = agent.alloc_pinned(12 * n, piece_bytes=4 * n, device=d)
    host = xfer.host_array(down, np.uint32)
    host[:] = 0xA5A5A5A5
    before = hbm.counters["slot_copies"]
    dst = down.descs(6 * n, 4 * n, chunk_bytes=n)
    agent.request(region.descs(chunk_bytes=n), dst).post().wait()
    assert hbm.counters["slot_copies"] - before == 4
    np.testing.assert_array_equal(host[6 * n // 4 : 10 * n // 4], want)
    assert (host[: 6 * n // 4] == 0xA5A5A5A5).all() and (host[10 * n // 4 :] == 0xA5A5A5A5).all()


def test_the_copy_out_of_a_device_aliases_its_slot_with_no_host_memory_of_its_own_on_a_v5p_chip():
    """`_into_slot` compiled ahead of time for a v5p chip, for a 32 MiB slot: its output aliases
    the donated slot, and the program takes no host memory of its own, so that the DMA writes the
    slot itself. Runs where libtpu is installed."""
    pytest.importorskip("libtpu")
    from jax.experimental import topologies

    device = min(topologies.get_topology_desc("v5p:2x2x1", "tpu").devices, key=lambda d: d.id)
    n = 8 << 20
    slot = jax.ShapeDtypeStruct((n,), np.uint32,
                                sharding=SingleDeviceSharding(device, memory_kind="pinned_host"))  # fmt: skip
    words = jax.ShapeDtypeStruct((n,), np.uint32, sharding=SingleDeviceSharding(device))
    compiled = xjax._into_slot(device).lower(slot, words).compile()
    assert SLOT_ALIAS in compiled.as_text(), compiled.as_text()[:2000]
    mem = compiled.memory_analysis()
    assert mem.host_temp_size_in_bytes == 0, mem
    assert mem.host_output_size_in_bytes == mem.host_alias_size_in_bytes == 4 * n, mem


def test_a_part_of_a_device_region_is_written_in_place_and_the_rest_kept():
    agent = xfer.Agent("a")
    agent.add_backend(_hbm())
    n = 4 << 10
    before, part = _words(n, 1), _words(n // 2, 2)
    (region,) = agent.register_device(jax.device_put(before, jax.devices()[0]))
    src = agent.alloc_pinned(2 * n, piece_bytes=2 * n, device=jax.devices()[0])
    xfer.host_array(src, np.uint32)[:] = part
    half = region.desc(2 * n, 2 * n)
    agent.request(src.descs(), xfer.DescList([half])).post().wait()
    np.testing.assert_array_equal(
        np.asarray(region.owner.array), np.concatenate([before[: n // 2], part])
    )


def test_the_programs_of_a_region_past_8_gib_take_its_word_offsets_as_int64():
    """A region of more words than int32 indexes (8 GiB) is written at int64 word offsets, which
    reach its last page; a smaller region's write program keeps int32 offsets. Compiled, not run:
    a CPU test has no 8 GiB to spare (the next test runs the int64 programs)."""
    device = jax.devices()[0]
    for words, want in ((2**31 - 1024, np.int32), (2**31 + 1024, np.int64)):
        writer = xjax._compile_writer(words, (1024, 1024), device)
        at = writer.in_avals[0][2]
        assert at.dtype == want, words
        dtype, _ = xjax._offsets(words)
        assert dtype(words - 1024) == words - 1024


def test_a_region_indexed_by_int64_offsets_moves_both_ways_checked_where_it_lands(monkeypatch):
    """A region past the words int32 offsets index moves by the programs of int64 offsets, here
    past a lower limit than 8 GiB: its parts land in place both ways, those into the device as one
    joined move, each checked by its device sum at its word offset."""
    monkeypatch.setattr(xjax, "_INT32_WORDS", 4 << 10)
    agent, hbm = xfer.Agent("a"), _hbm()
    agent.add_backend(hbm)
    n, d = 64 << 10, jax.devices()[0]
    want = _words(n, 21)
    src = agent.alloc_pinned(4 * n, piece_bytes=4 * n, device=d)
    xfer.host_array(src, np.uint32)[:] = want
    (region,) = agent.register_device(jax.device_put(np.zeros(n, np.uint32), d))
    agent.request(src.descs(chunk_bytes=n), _summed(region, want, 4)).post().wait()
    np.testing.assert_array_equal(np.asarray(region.owner.array), want)
    # The four descriptors, adjacent in one piece, put and written as one move.
    assert (hbm.counters["waves"], hbm.counters["writes"]) == (1, 1)
    down = agent.alloc_pinned(4 * n, piece_bytes=4 * n, device=d)
    agent.request(region.descs(chunk_bytes=n), down.descs(chunk_bytes=n)).post().wait()
    np.testing.assert_array_equal(xfer.host_array(down, np.uint32), want)
    summed = _summed(region, want, 4)
    bad = [summed[i] for i in range(4)]
    bad[2] = bad[2].with_sum(device_sum=(1, 2))
    with pytest.raises(xfer.IntegrityError, match="descriptor 2"):
        agent.request(src.descs(chunk_bytes=n), xfer.DescList(bad)).post().wait()


def test_each_addressable_shard_is_a_region_and_only_whole_pages_of_uint32_are():
    agent = xfer.Agent("a")
    agent.add_backend(_hbm())
    mesh = jax.make_mesh((2,), ("d",), devices=jax.devices()[:2])
    n = 8 << 10
    want = _words(n, 3)
    x = jax.device_put(np.zeros(n, np.uint32), NamedSharding(mesh, P("d")))
    regions = agent.register_device(x)
    assert [r.nbytes for r in regions] == [2 * n, 2 * n]
    src = agent.alloc_pinned(4 * n, piece_bytes=2 * n)
    xfer.host_array(src, np.uint32)[:] = want
    dst = regions[0].descs() + regions[1].descs()
    agent.request(src.descs(chunk_bytes=2 * n), dst).post().wait()
    shards = [r.owner.array for r in regions]
    got = jax.make_array_from_single_device_arrays(x.shape, x.sharding, shards)
    np.testing.assert_array_equal(np.asarray(got), want)
    for bad in (
        np.zeros((2, 1024), np.uint32),
        np.zeros(1024, np.float32),
        np.zeros(100, np.uint32),
    ):
        with pytest.raises(xfer.Invalid, match="1-D uint32"):
            agent.register_device(jax.device_put(bad, jax.devices()[0]))


class _Allocating(xjax.HbmBackend):
    """An `HbmBackend` that imports slots by CPU's stand-in and records the pinned memory it
    allocates and the slots it imports, each as `(address, bytes, device)`."""

    def __init__(self, **kw):
        self.allocated, self.imported = [], []
        super().__init__(import_pinned=self._import, **kw)

    def alloc_pinned(self, nbytes: int, node, device: int):
        address, owner = super().alloc_pinned(nbytes, node, device)
        (on,) = owner.devices()
        assert on.id == device, (on, device)
        self.allocated.append((address, nbytes, on))
        return address, owner

    def _import(self, slot, device):
        self.imported.append((slot.ctypes.data, slot.nbytes, device))
        return _imported(slot, device)

    def owns(self, address: int, nbytes: int, device) -> bool:
        """Whether `nbytes` at `address` lie in memory the backend allocated for `device`."""
        return any(a <= address and address + nbytes <= a + n and d == device
                   for a, n, d in self.allocated)  # fmt: skip


def _hops(report: dict) -> list:
    return [h["backend"] for h in report["hops"]]


def test_the_agents_pools_and_rings_are_pinned_host_arrays_that_the_backend_allocates():
    agent, hbm = xfer.Agent("a"), _Allocating()
    agent.add_backend(hbm)
    n, d = 64 << 10, jax.devices()[0]
    pool = agent.alloc_pinned(4 * n, piece_bytes=2 * n, device=d)
    # A 1-D uint32 pinned_host array of the device's, which the region keeps, the region within
    # it.
    array = pool.owner
    assert isinstance(array, jax.Array) and array.sharding.memory_kind == "pinned_host"
    assert (array.ndim, array.dtype, array.devices()) == (1, np.uint32, {d})
    at = (pool.address - array.unsafe_buffer_pointer()) // 4
    assert pool.address % 4096 == 0 and 0 <= at and at + n <= array.shape[0]
    assert hbm.allocated == [(pool.address, pool.nbytes, d)]
    # The host writes the array's memory through the region.
    want = _words(n, 30)
    xfer.host_array(pool, np.uint32)[:] = want
    np.testing.assert_array_equal(np.asarray(array)[at : at + n], want)
    # The pool moves into its device and back in one hop each.
    (region,) = agent.register_device(jax.device_put(np.zeros(n, np.uint32), d))
    report = agent.request(pool.descs(chunk_bytes=n), _summed(region, want, 4)).post().wait()
    assert _hops(report) == ["hbm"]
    np.testing.assert_array_equal(np.asarray(region.owner.array), want)
    xfer.host_array(pool, np.uint32)[:] = 0
    report = agent.request(region.descs(chunk_bytes=n), pool.descs(chunk_bytes=n)).post().wait()
    assert _hops(report) == ["hbm"]
    np.testing.assert_array_equal(xfer.host_array(pool, np.uint32), want)
    # Pageable memory moves in through a ring that the backend allocated too.
    want = _words(n, 31)
    src = agent.register_host(want.view(np.uint8))
    up = agent.request(src.descs(chunk_bytes=n), region.descs(chunk_bytes=n), chunk_bytes=n)
    assert _hops(up.post().wait()) == ["memcpy", "hbm"]
    np.testing.assert_array_equal(np.asarray(region.owner.array), want)
    assert len(hbm.allocated) == 2
    assert hbm.imported and all(hbm.owns(*s) for s in hbm.imported), hbm.imported


def test_the_backend_allocates_a_devices_pools_and_rings_with_no_host_bytes_copied():
    """A device's pool and its ring are pinned_host arrays that a program of no input makes: jax
    refuses, under the guard, any host bytes put to a device, as `jax.device_put` of a host array
    of the pool's size would put them. They move as any pinned memory the backend allocated."""
    agent, hbm = xfer.Agent("a"), _Allocating()
    agent.add_backend(hbm)
    n, d = 64 << 10, jax.devices()[1]
    (region,) = agent.register_device(jax.device_put(np.zeros(n, np.uint32), d))
    want = _words(n, 33)
    src = agent.register_host(want.view(np.uint8))
    with jax.transfer_guard_host_to_device("disallow_explicit"):
        pool = agent.alloc_pinned(4 * n, piece_bytes=2 * n, device=d)
        up = agent.request(src.descs(chunk_bytes=n), region.descs(chunk_bytes=n), chunk_bytes=n)
    # The pool, then the ring the request through pageable memory takes, both the device's.
    assert len(hbm.allocated) == 2 and hbm.allocated[0] == (pool.address, pool.nbytes, d)
    assert hbm.allocated[1][2] == d, hbm.allocated
    assert _hops(up.post().wait()) == ["memcpy", "hbm"]
    np.testing.assert_array_equal(np.asarray(region.owner.array), want)
    report = agent.request(region.descs(chunk_bytes=n), pool.descs(chunk_bytes=n)).post().wait()
    assert _hops(report) == ["hbm"]
    np.testing.assert_array_equal(xfer.host_array(pool, np.uint32), want)


def test_an_empty_pinned_array_is_a_devices_pinned_host_words_made_with_no_host_bytes_copied():
    d = jax.devices()[2]
    with jax.transfer_guard_host_to_device("disallow_explicit"):
        x = xjax.empty_pinned(3 << 10, d)
    assert (x.shape, x.dtype, x.devices()) == ((3 << 10,), np.uint32, {d})
    assert x.sharding.memory_kind == "pinned_host"


def test_pinned_memory_the_backend_did_not_allocate_moves_to_and_from_devices_through_its_ring():
    """A pool made before the backend was added, a pool made for no device after it, and pinned
    memory registered by its address, are memory the backend did not allocate: their moves to and
    from a device run through a ring of the backend's own memory, which is all that the device's
    moves touch."""
    agent = xfer.Agent("a")
    n = 64 << 10
    early = agent.alloc_pinned(4 * n, piece_bytes=4 * n)
    hbm = _Allocating()
    agent.add_backend(hbm)
    own = agent.alloc_pinned(4 * n, piece_bytes=4 * n)
    buf = np.zeros(n, np.uint32)
    foreign = agent.register_host_ptr(buf.ctypes.data, buf.nbytes, owner=buf, pinned=True)
    assert (early.kind, own.kind, foreign.kind) == ("pinned", "pinned", "pinned")
    (region,) = agent.register_device(jax.device_put(np.zeros(n, np.uint32), jax.devices()[0]))
    for seed, pinned in enumerate((early, own, foreign)):
        want = _words(n, 40 + seed)
        xfer.host_array(pinned, np.uint32)[:] = want
        up = agent.request(pinned.descs(chunk_bytes=n), _summed(region, want, 4), chunk_bytes=n)
        assert _hops(up.post().wait()) == ["memcpy", "hbm"]
        np.testing.assert_array_equal(np.asarray(region.owner.array), want)
        xfer.host_array(pinned, np.uint32)[:] = 0
        down = agent.request(
            region.descs(chunk_bytes=n), pinned.descs(chunk_bytes=n), chunk_bytes=n
        )
        assert _hops(down.post().wait()) == ["hbm", "memcpy"]
        np.testing.assert_array_equal(xfer.host_array(pinned, np.uint32), want)
    assert hbm.imported and all(hbm.owns(*s) for s in hbm.imported), hbm.imported
    # A ring named for a device's moves is memory the backend allocated for the device, too.
    for ring in (early, own, agent.alloc_pinned(n, piece_bytes=n, device=jax.devices()[1])):
        with pytest.raises(xfer.Invalid, match="ring"):
            agent.request(foreign.descs(), region.descs(), chunk_bytes=n, ring=ring)


def test_a_pool_pinned_for_one_device_moves_to_and_from_another_through_that_devices_ring():
    """A device's DMA reaches only the pinned memory allocated for it, as the stand-in import
    enforces: a pool the backend allocated for device 0 moves into device 1 and back through a
    ring of the backend's memory for device 1, and into device 0 in one hop. No slot is imported
    on a device it was not allocated for."""
    agent, hbm = xfer.Agent("a"), _Allocating()
    agent.add_backend(hbm)
    d0, d1 = jax.devices()[:2]
    n = 64 << 10
    pool = agent.alloc_pinned(4 * n, piece_bytes=4 * n, device=d0)
    (own,) = agent.register_device(jax.device_put(np.zeros(n, np.uint32), d0))
    (other,) = agent.register_device(jax.device_put(np.zeros(n, np.uint32), d1))
    for seed, (region, hops) in enumerate(((own, ["hbm"]), (other, ["memcpy", "hbm"]))):
        want = _words(n, 60 + seed)
        xfer.host_array(pool, np.uint32)[:] = want
        up = agent.request(pool.descs(chunk_bytes=n), _summed(region, want, 4), chunk_bytes=n)
        assert _hops(up.post().wait()) == hops, region
        np.testing.assert_array_equal(np.asarray(region.owner.array), want)
        xfer.host_array(pool, np.uint32)[:] = 0
        down = agent.request(region.descs(chunk_bytes=n), pool.descs(chunk_bytes=n), chunk_bytes=n)
        assert _hops(down.post().wait()) == hops[::-1], region
        np.testing.assert_array_equal(xfer.host_array(pool, np.uint32), want)
    assert {d for *_, d in hbm.imported} == {d0, d1}
    assert all(hbm.owns(*s) for s in hbm.imported), (hbm.imported, hbm.allocated)


def test_each_devices_ring_and_pool_is_allocated_for_that_device():
    """Pageable memory moves into four devices through rings, one per device, each allocated for
    its device, which every slot imported on the device lies in; and a pool made for a device is
    a pinned_host array of that device's."""
    agent, hbm = xfer.Agent("a"), _Allocating()
    agent.add_backend(hbm)
    devices = jax.devices()[:4]
    n = 16 << 10
    want = [_words(n, 70 + i) for i in range(len(devices))]
    regions = [r for d in devices
               for r in agent.register_device(jax.device_put(np.zeros(n, np.uint32), d))]  # fmt: skip
    src = agent.register_host(np.concatenate(want).view(np.uint8))
    dst = sum((r.descs(chunk_bytes=n) for r in regions[1:]), regions[0].descs(chunk_bytes=n))
    up = agent.request(src.descs(chunk_bytes=n), dst, chunk_bytes=n)
    assert _hops(up.post().wait()) == ["memcpy", "hbm"]
    for r, w in zip(regions, want, strict=True):
        np.testing.assert_array_equal(np.asarray(r.owner.array), w)
    assert sorted(d.id for *_, d in hbm.allocated) == [d.id for d in devices], hbm.allocated
    assert {d for *_, d in hbm.imported} == set(devices)
    assert all(hbm.owns(*s) for s in hbm.imported), (hbm.imported, hbm.allocated)
    pools = {d: agent.alloc_pinned(n, piece_bytes=n, device=d) for d in devices}
    assert all(p.owner.devices() == {d} for d, p in pools.items()), pools


def test_an_agents_ring_holds_its_ring_slots_per_device_beside_its_lookahead():
    n = 16 << 10
    sizes = {}
    for k in (2, 5):
        agent, hbm = xfer.Agent("a", ring_slots_per_device=k), _Allocating()
        agent.add_backend(hbm)
        (region,) = agent.register_device(jax.device_put(np.zeros(n, np.uint32), jax.devices()[0]))
        src = agent.register_host(_words(n, 50 + k).view(np.uint8))
        agent.request(src.descs(), region.descs(), chunk_bytes=4 * n).post().wait()
        ((_, sizes[k], _),) = hbm.allocated
    # Slots of the chunk's bytes, as many more as the agent takes for the ring's one device.
    assert sizes[5] - sizes[2] == 3 * 4 * n, sizes
    with pytest.raises(xfer.Invalid, match="ring_slots_per_device"):
        xfer.Agent("a", ring_slots_per_device=0)


def test_shards_cut_unlike_the_pools_pieces_move_both_ways_checked_by_their_own_sums():
    # As a TPU host's: shards of 67 descriptors and a short tail each, each in a pool of its
    # device's whose pieces end in a shorter descriptor every 17, the cuts of the two meeting
    # nowhere past the shard's start.
    agent = xfer.Agent("a")
    agent.add_backend(_hbm())
    cut, tail, odd = 3 << 12, 1 << 12, 2 << 12
    shard, piece = 67 * cut + tail, 16 * cut + odd
    devices = jax.devices()[:2]
    want = [_words(shard // 4, 5 + i) for i in range(2)]
    regions = [r for d in devices
               for r in agent.register_device(jax.device_put(np.zeros(shard // 4, np.uint32), d))]  # fmt: skip

    def summed(region, words):
        return xfer.DescList([
            d.with_sum(device_sum=tuple(int(v) for v in xjax.checksum_host(
                words[d.offset // 4 : (d.offset + d.nbytes) // 4], (d.offset // 4,))))
            for d in region.descs(chunk_bytes=cut)
        ])  # fmt: skip

    def pools():
        return [agent.alloc_pinned(-(-shard // piece) * piece, piece_bytes=piece, device=d)
                for d in devices]  # fmt: skip

    dst = summed(regions[0], want[0]) + summed(regions[1], want[1])
    up = pools()
    for pool, w in zip(up, want, strict=True):
        xfer.host_array(pool, np.uint32)[: shard // 4] = w
    src = up[0].descs(0, shard, chunk_bytes=cut) + up[1].descs(0, shard, chunk_bytes=cut)
    assert [src[i].nbytes for i in range(17)] == [cut] * 16 + [odd]
    agent.request(src, dst).post().wait()
    for r, w in zip(regions, want, strict=True):
        np.testing.assert_array_equal(np.asarray(r.owner.array), w)
    down = pools()
    dev = regions[0].descs(chunk_bytes=cut) + regions[1].descs(chunk_bytes=cut)
    host = down[0].descs(0, shard, chunk_bytes=cut) + down[1].descs(0, shard, chunk_bytes=cut)
    agent.request(dev, host).post().wait()
    for pool, w in zip(down, want, strict=True):
        np.testing.assert_array_equal(xfer.host_array(pool, np.uint32)[: shard // 4], w)
    # A device sum is checked over its own descriptor's bytes, which cross a cut of the pool's:
    # the second shard's 17th descriptor, across the end of its pool's first piece.
    bad = [dst[i] for i in range(len(dst))]
    bad[84] = bad[84].with_sum(device_sum=(1, 2))
    with pytest.raises(xfer.IntegrityError, match="descriptor 84 "):
        agent.request(src, xfer.DescList(bad)).post().wait()


def _function(sys_root, pci: str, device: str, driver: str | None, node: int) -> None:
    """A PCI function of Google's vendor id in the sysfs tree at `sys_root`."""
    d = sys_root / "bus/pci/devices" / pci
    d.mkdir(parents=True)
    for name, value in (("vendor", "0x1ae0"), ("device", device), ("numa_node", str(node))):
        (d / name).write_text(value + "\n")
    if driver is not None:
        (sys_root / "bus/pci/drivers" / driver).mkdir(parents=True, exist_ok=True)
        (d / "driver").symlink_to(sys_root / "bus/pci/drivers" / driver)


def _v5p(sys_root, groups: dict) -> None:
    """A v5p host as one host's sysfs showed it: 4 TPU functions, 2 on each node, each in the IOMMU
    group `groups` gives it; the gVNIC and the NVMe disk on node 0."""
    for pci, node in (("0000:00:03.0", 0), ("0000:00:04.0", 0), ("0000:80:00.0", 1),
                      ("0000:80:01.0", 1)):  # fmt: skip
        _function(sys_root, pci, "0x0062", "vfio-pci", node)
        group = sys_root / "kernel/iommu_groups" / str(groups[pci]) / "devices"
        group.mkdir(parents=True)
        (group / pci).symlink_to(sys_root / "bus/pci/devices" / pci)
    _function(sys_root, "0000:00:05.0", "0x0042", "gve", 0)
    _function(sys_root, "0000:00:07.0", "0x001f", "nvme", 0)


class _Device:
    """A device as `device_numa` reads one: its `local_hardware_id` and the core of its chip it is."""

    def __init__(self, local_hardware_id: int, core_on_chip: int = 0):
        self.local_hardware_id = local_hardware_id
        self.core_on_chip = core_on_chip


# libtpu's log lines, in its format, that name the vfio group of each chip it opens.
_LIBTPU_LOG = """\
I0101 00:00:00.000000     443 async_driver.cc:508] [/dev/vfio/1 tpu0:pe0:0] vf_id:0 Driver opened.
I0101 00:00:00.000000     442 async_driver.cc:508] [/dev/vfio/0 tpu0:pe0:1] vf_id:0 Driver opened.
I0101 00:00:00.000000     444 async_driver.cc:508] [/dev/vfio/2 tpu0:pe0:2] vf_id:0 Driver opened.
I0101 00:00:00.000000     445 async_driver.cc:508] [/dev/vfio/3 tpu0:pe0:3] vf_id:0 Driver opened.
"""


def test_each_device_maps_to_its_tpu_function_and_node_through_libtpus_log(tmp_path, monkeypatch):
    sys_root, logs = tmp_path / "sys", tmp_path / "logs"
    groups = {"0000:00:03.0": 0, "0000:00:04.0": 1, "0000:80:00.0": 2, "0000:80:01.0": 3}
    _v5p(sys_root, groups)
    # The TPU functions: Google's, bound to vfio-pci; not the gVNIC or the disk.
    assert xfer.tpu_functions(str(sys_root)) == [
        ("0000:00:03.0", 0), ("0000:00:04.0", 0), ("0000:80:00.0", 1), ("0000:80:01.0", 1)]  # fmt: skip
    devices = [_Device(k) for k in range(4)]
    logs.mkdir()
    # Without libtpu's log of this process, no device's node is known: the TPUs span nodes.
    other = logs / "tpu_driver.host.user.log.INFO.20260101-000000.1"
    other.write_text(_LIBTPU_LOG)
    got = xjax.device_numa(devices, str(sys_root), str(logs))
    assert [(m["node"], m["by"]) for m in got.values()] == [(None, "unknown")] * 4
    (logs / f"tpu_driver.host.user.log.INFO.20260101-000000.{os.getpid()}").write_text(_LIBTPU_LOG)
    # The log is read only from a directory the caller names, whatever the environment says.
    monkeypatch.setenv("TPU_LOG_DIR", str(logs))
    got = xjax.device_numa(devices, str(sys_root))
    assert [(m["node"], m["by"]) for m in got.values()] == [(None, "unknown")] * 4
    got = xjax.device_numa(devices, str(sys_root), str(logs))
    # Chip 0 opened through vfio group 1, the function 00:04.0's, and so on.
    assert [(m["chip"], m["vfio_group"], m["pci"], m["node"], m["by"]) for m in got.values()] == [
        (0, 1, "0000:00:04.0", 0, "libtpu_log"), (1, 0, "0000:00:03.0", 0, "libtpu_log"),
        (2, 2, "0000:80:00.0", 1, "libtpu_log"), (3, 3, "0000:80:01.0", 1, "libtpu_log")]  # fmt: skip
    # Where the TPUs are all on one node, each device is on it, the log aside.
    one = tmp_path / "one"
    for pci in ("0000:80:00.0", "0000:80:01.0"):
        _function(one, pci, "0x0062", "vfio-pci", 1)
    _function(one, "0000:00:05.0", "0x0042", "gve", 0)
    got = xjax.device_numa(devices[:2], str(one), str(tmp_path / "none"))
    assert [(m["pci"], m["node"], m["by"]) for m in got.values()] == [(None, 1, "one_node")] * 2


def _v7x(sys_root) -> None:
    """A v7x host as one host's sysfs showed it: 8 TPU functions, 4 on each node, each in an IOMMU
    group of its own (a pair's two functions in groups of their own); the gVNICs on their nodes."""
    groups = {"0000:00:03.0": 5, "0000:00:03.1": 4, "0000:00:04.0": 6, "0000:00:04.1": 7,
              "0000:c0:00.0": 3, "0000:c0:00.1": 2, "0000:c0:02.0": 1, "0000:c0:02.1": 0}  # fmt: skip
    for pci, group in groups.items():
        _function(sys_root, pci, "0x0076", "vfio-pci", 0 if pci.startswith("0000:00") else 1)
        members = sys_root / "kernel/iommu_groups" / str(group) / "devices"
        members.mkdir(parents=True)
        (members / pci).symlink_to(sys_root / "bus/pci/devices" / pci)
    _function(sys_root, "0000:00:05.0", "0x0042", "gve", 0)
    _function(sys_root, "0000:c0:04.0", "0x0042", "gve", 1)


# libtpu's log of that host: 4 chips opened, through the groups of the first function of each pair.
_V7X_LOG = """I0101 00:00:00.000000    2502 async_driver.cc:508] [/dev/vfio/1 tpu0:pe0:3] vf_id:0 Driver opened.
I0101 00:00:00.000000    2500 async_driver.cc:508] [/dev/vfio/6 tpu0:pe0:1] vf_id:0 Driver opened.
I0101 00:00:00.000000    2501 async_driver.cc:508] [/dev/vfio/3 tpu0:pe0:2] vf_id:0 Driver opened.
I0101 00:00:00.000000    2499 async_driver.cc:508] [/dev/vfio/5 tpu0:pe0:0] vf_id:0 Driver opened.
"""


@pytest.mark.parametrize("cores_first", [True, False])
def test_the_devices_of_one_chip_share_its_function_and_node_on_a_host_of_two_devices_a_chip(
    tmp_path, cores_first
):
    sys_root, logs = tmp_path / "sys", tmp_path / "logs"
    _v7x(sys_root)
    logs.mkdir()
    (logs / f"tpu_driver.host.user.log.INFO.20260101-000000.{os.getpid()}").write_text(_V7X_LOG)
    # 8 devices, `local_hardware_id` 0-7, over 4 chips: the two cores of a chip are either
    # numbered after all the chips' first cores or beside each other.
    devices = [_Device(k, k // 4 if cores_first else k % 2) for k in range(8)]
    got = xjax.device_numa(devices, str(sys_root), str(logs))
    chips = [k % 4 if cores_first else k // 2 for k in range(8)]
    assert [m["chip"] for m in got.values()] == chips
    # Chips 0-3 opened through vfio groups 5, 6, 3 and 1: the functions 00:03.0, 00:04.0, c0:00.0
    # and c0:02.0, the first of each pair, on nodes 0, 0, 1 and 1.
    pcis = ["0000:00:03.0", "0000:00:04.0", "0000:c0:00.0", "0000:c0:02.0"]
    assert [(m["pci"], m["node"], m["by"]) for m in got.values()] == [
        (pcis[c], c // 2, "libtpu_log") for c in chips]  # fmt: skip


def test_a_device_region_is_on_the_node_it_is_registered_on_and_a_pools_node_is_read_back():
    agent = xfer.Agent("a")
    agent.add_backend(_hbm())
    d0, d1 = jax.devices()[:2]
    x = jax.device_put(np.zeros(1024, np.uint32), d0)
    y = jax.device_put(np.zeros(1024, np.uint32), d1)
    (on,) = agent.register_device(x, nodes={d0: 0})
    (unknown,) = agent.register_device(y, nodes={d0: 0})
    assert (on.numa_node(), unknown.numa_node()) == (0, None)
    # The node of the pages of a pool of the backend's memory, read back.
    pool = agent.alloc_pinned(1 << 20, piece_bytes=1 << 20, device=d0)
    assert xfer.node_of(pool.address, pool.nbytes) is not None


class _Recording(xjax.HbmBackend):
    """An `HbmBackend` that records each wave as it is issued: the batch id and device id of each
    of its moves, the batches not ended then, and the waves in flight with it."""

    def __init__(self, **kw):
        self.waves = []
        super().__init__(import_pinned=_imported, **kw)

    def _issue(self) -> bool:
        flying = len(self._flight)
        issued = super()._issue()
        if len(self._flight) > flying:
            items = self._flight[-1][0]
            self.waves.append(([(b.id, d.id) for d, b, _ in items], len(self._live),
                               len(self._flight)))  # fmt: skip
        return issued


def test_batches_posted_at_once_share_waves_across_devices_with_two_puts_each_in_flight(
    monkeypatch,
):
    # Moves of a batch that are not adjacent are not grouped into one put here.
    monkeypatch.setattr(xjax, "GROUP_BYTES", 0)
    agent, hbm = xfer.Agent("a"), _Recording()
    agent.add_backend(hbm)
    devices, n = jax.devices()[:4], 16 << 10
    regions = [agent.register_device(jax.device_put(np.zeros(n, np.uint32), d))[0]
               for d in devices]  # fmt: skip
    want = _words(4 * n, 6)
    # A pool per device, in pieces of a move each: no two of a batch's moves join into one.
    pools = [agent.alloc_pinned(4 * n, piece_bytes=2 * n, device=d) for d in devices]
    for k, pool in enumerate(pools):
        xfer.host_array(pool, np.uint32)[:] = want[k * n : (k + 1) * n]
    # A request per device, of two moves each, posted while the backend's thread is held.
    gate = threading.Event()
    hbm.call(gate.wait)
    ups = [agent.request(pools[k].descs(chunk_bytes=2 * n), regions[k].descs(chunk_bytes=2 * n))
           for k in range(4)]  # fmt: skip
    posted = [r.post() for r in ups]
    deadline = time.monotonic() + 60
    while hbm._jobs.qsize() < 4:
        assert time.monotonic() < deadline, hbm._jobs.qsize()
        time.sleep(0.01)
    gate.set()
    for p in posted:
        p.wait(timeout_s=60)
    for k, r in enumerate(regions):
        np.testing.assert_array_equal(np.asarray(r.owner.array), want[k * n : (k + 1) * n])
    # The first wave moves into all four devices, one batch each, with the four batches live,
    # and the second is issued before the first lands: two puts in flight per device.
    (first, live, flying), (second, _, flying2) = hbm.waves[:2]
    assert sorted(d for _, d in first) == sorted(d.id for d in devices)
    assert len({b for b, _ in first}) == 4 and live == 4 and flying == 1
    assert sorted(d for _, d in second) == sorted(d.id for d in devices) and flying2 == 2
    assert [t["moves"] for t in hbm.timings] == [2] * 4
    # Back out of the devices, the four requests' batches in flight at once again.
    downs = [agent.alloc_pinned(4 * n, piece_bytes=4 * n, device=d) for d in devices]
    hbm.waves.clear()
    gate.clear()
    hbm.call(gate.wait)
    backs = [agent.request(regions[k].descs(chunk_bytes=2 * n), downs[k].descs(chunk_bytes=2 * n))
             for k in range(4)]  # fmt: skip
    posted = [r.post() for r in backs]
    while hbm._jobs.qsize() < 4:
        assert time.monotonic() < deadline, hbm._jobs.qsize()
        time.sleep(0.01)
    gate.set()
    for p in posted:
        p.wait(timeout_s=60)
    got = np.concatenate([xfer.host_array(d, np.uint32) for d in downs])
    np.testing.assert_array_equal(got, want)
    assert len({b for b, _ in hbm.waves[0][0]}) == 4


@pytest.mark.parametrize(("put_descs", "moves"), [(8, 2), (2, 4)])
def test_a_batchs_adjacent_moves_into_a_device_are_put_and_written_as_one(
    monkeypatch, put_descs, moves
):
    # Eight descriptors of n words, the pool's pieces of four each; at most `put_descs` a put.
    n = 16 << 10
    monkeypatch.setattr(xjax, "H2D_PUT_BYTES", put_descs * 4 * n)
    monkeypatch.setattr(xjax, "GROUP_BYTES", 0)
    agent, hbm = xfer.Agent("a"), _hbm()
    agent.add_backend(hbm)
    (region,) = agent.register_device(jax.device_put(np.zeros(8 * n, np.uint32), jax.devices()[0]))
    want = _words(8 * n, 7)
    pool = agent.alloc_pinned(32 * n, piece_bytes=16 * n, device=jax.devices()[0])
    xfer.host_array(pool, np.uint32)[:] = want
    agent.request(pool.descs(chunk_bytes=4 * n), _summed(region, want, 8)).post().wait(timeout_s=60)
    np.testing.assert_array_equal(np.asarray(region.owner.array), want)
    # Joined within a piece and up to the put size: each put written by one program, every
    # descriptor checked by its own sum.
    assert (hbm.counters["waves"], hbm.counters["writes"]) == (moves, moves)
    assert hbm.timings[-1]["moves"] == 8
    assert not (hbm._live or hbm._flight or hbm._summing)


def test_closing_the_hbm_backend_ends_its_thread_or_says_it_is_still_running():
    hbm = _hbm()
    stuck = threading.Event()
    hbm.call(stuck.wait)
    assert hbm.close(timeout_s=0.2) is False and hbm.thread.is_alive()
    stuck.set()
    hbm.thread.join(10)
    assert hbm.close(timeout_s=1) is True and not hbm.thread.is_alive()


def _installed(monkeypatch, versions: dict) -> None:
    """Makes `versions` the installed distributions' versions; a name it lacks is not installed."""

    def version(name):
        if name not in versions:
            raise importlib.metadata.PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr(importlib.metadata, "version", version)


def test_the_hbm_client_refuses_a_jax_jaxlib_or_libtpu_other_than_its_pins(monkeypatch):
    _installed(monkeypatch, {"jax": "0.11.1", "jaxlib": "0.12.1", "libtpu": "0.0.46.1"})
    with pytest.raises(ImportError) as got:
        xjax.check_versions()
    assert str(got.value) == (
        "tpu_xfer_jax needs exact versions: jax 0.11.1 is installed where 0.12.1 is required; "
        "libtpu 0.0.46.1 is installed where 0.0.53.1 is required"
    )
    _installed(monkeypatch, {"libtpu": "0.0.53.1"})
    with pytest.raises(ImportError, match="jax none is installed .* jaxlib none is installed"):
        xjax.check_versions()


def test_the_hbm_client_takes_its_pins_and_a_host_without_libtpu(monkeypatch):
    # This host's own: uv.lock's jax and jaxlib, and no libtpu on the tests' CPU hosts.
    xjax.check_versions()
    _installed(monkeypatch, xjax.PINS)
    xjax.check_versions()
    _installed(monkeypatch, {"jax": "0.12.1", "jaxlib": "0.12.1"})
    xjax.check_versions()


def test_the_hbm_client_requires_its_pins_with_libtpu_under_its_tpu_extra():
    got = {
        (r.name, str(r.specifier), str(r.marker) if r.marker else None)
        for r in map(Requirement, importlib.metadata.requires("tpu-xfer-jax"))
        if r.name in xjax.PINS
    }
    assert got == {
        ("jax", "==" + xjax.PINS["jax"], None),
        ("jaxlib", "==" + xjax.PINS["jaxlib"], None),
        ("libtpu", "==" + xjax.PINS["libtpu"], 'extra == "tpu"'),
    }


def test_a_slot_is_offered_to_jaxs_dlpack_import_as_tpu_pinned_host_memory():
    # jax's `from_dlpack` takes DLPack's kDLTPUHost for TPU memory, so on CPU it looks for a TPU
    # backend; a device type it did not know it would refuse as unsupported, with a TypeError.
    with pytest.raises(RuntimeError, match="tpu"):
        xjax.import_pinned(np.zeros(1024, np.uint32), jax.devices()[0])


def test_the_client_options_add_recycle_to_those_jax_or_the_caller_set():
    recycle = xjax.CLIENT_OPTIONS
    assert xjax.client_create_options(None) == recycle
    jaxs = "ml_framework_name:JAX;ml_framework_version:0.12.1"
    assert xjax.client_create_options(jaxs) == {
        "ml_framework_name": "JAX", "ml_framework_version": "0.12.1", **recycle}  # fmt: skip
    mine = {"max_inflight_computations": 64}
    assert xjax.client_create_options(mine) == mine | recycle and mine == {
        "max_inflight_computations": 64}  # fmt: skip


def test_the_core_package_imports_and_requires_no_jax():
    requires = [Requirement(r).name for r in importlib.metadata.requires("tpu-xfer") or []]
    assert not {"jax", "jaxlib", "libtpu", "tpu-xfer-jax"} & set(requires), requires
    code = ("import sys, tpu_xfer; print(*(m for m in sys.modules"
            " if m.split('.')[0] in ('jax', 'jaxlib', 'tpu_xfer_jax')))")  # fmt: skip
    got = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert got.stdout.strip() == ""


# What `_Lender` backends hold lent, by the backend's address and the lend's uuid.
_LENT: dict = {}


class _Lender:
    """A backend that lends device arrays to peers' backends of its name, held by its address and
    the lend's uuid (`_LENT`), and reads theirs into device regions whose landing allocates their arrays:
    what a device runtime's transfer server between hosts does."""

    name = "fake-dcn"
    pairs = ()
    reads = (("device", "device"),)

    def __init__(self, address: str):
        self.address = address
        self.posts = 0

    def register(self, info: dict) -> None:
        pass

    def deregister(self, info: dict) -> None:
        pass

    def lend(self, uuid: int, span, timeout_s: float) -> None:
        _LENT[(self.address, uuid)] = span.owner.array

    def unlend(self, uuid: int) -> None:
        _LENT.pop((self.address, uuid), None)

    def post(self, batch, completion) -> None:
        self.posts += 1
        for src, dst in batch.moves:
            assert src.kind == "remote" and src.offset == 0, (src.kind, src.offset)
            x = _LENT.pop((src.address, src.uuid))
            dst.owner.array = jax.device_put(x, dst.owner.array.sharding)
            completion.landed(dst.nbytes)
        completion.done()

    def cancel(self, batch_id: int) -> None:
        pass


class _Told(xjax.HbmBackend):
    """An `HbmBackend` that records the regions it is told of."""

    def __init__(self):
        self.told = []
        super().__init__()

    def register(self, info: dict) -> None:
        self.told.append(info["id"])
        super().register(info)


def test_a_peers_arrays_lent_through_its_backend_land_as_arrays_of_any_shape_in_one_batch():
    src, dst = xfer.Agent("src"), xfer.Agent("dst")
    src.add_backend(_Lender("fake-dcn://src"))
    reader = _Lender("fake-dcn://dst")
    dst.add_backend(reader)
    # The HBM backend, whose regions are 1-D uint32 shards, is told of no region bound to another.
    hbm = _Told()
    dst.add_backend(hbm)
    (device,) = jax.local_devices()[:1]
    one = SingleDeviceSharding(device)
    arrays = [jax.device_put(np.arange(6, dtype=np.float32).reshape(2, 3) + k, one) for k in (0, 6)]
    lent = [r for x in arrays for r in src.register_device(x, backend="fake-dcn")]
    spec = jax.ShapeDtypeStruct((2, 3), np.float32, sharding=one)
    landing = [r for _ in arrays for r in dst.register_device(spec, backend="fake-dcn")]
    with pytest.raises(xfer.Invalid, match="1-D uint32"):
        dst.register_device(arrays[0])
    grant = src.expose_pending([(r.nbytes,) for r in lent], via="fake-dcn")
    for i, r in enumerate(lent):
        src.land(grant, i, r.desc(0, r.nbytes))
    peer = dst.load_remote(src.local_meta())
    into = xfer.DescList([r.desc(0, r.nbytes) for r in landing])
    report = dst.request(xfer.Remote(peer, grant), into).post().wait(timeout_s=30)
    assert [h["backend"] for h in report["hops"]] == ["fake-dcn"]
    assert reader.posts == 1
    for r, x in zip(landing, arrays, strict=True):
        np.testing.assert_array_equal(np.asarray(r.owner.array), np.asarray(x))
    assert not hbm.told
