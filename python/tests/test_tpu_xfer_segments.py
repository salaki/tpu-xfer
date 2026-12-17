"""SegmentStore's bindings: each store kind (in memory, the fake, and objects of a local
directory) keeps the store's contract from Python: a create-only put of bytes, of a host region's
bytes in place, of a descriptor's and of a descriptor list's; whole and ranged gets; heads, lists
and deletes by prefix; each refusal as its exception; and its caps."""

import time

import numpy as np
import pytest
import tpu_xfer as xfer


def _key(seq: int = 0, **kw) -> xfer.SegmentKey:
    fields = {"run": "run-1", "weight_version": 7, "kv_spec": "a1b2c3", "engine": "engine-0",
              "host": 0, "stream": "blocks", "seq": seq} | kw  # fmt: skip
    return xfer.SegmentKey(**fields)


@pytest.fixture(params=["local", "fake", "objects"])
def store(request, tmp_path):
    if request.param == "local":
        return xfer.SegmentStore.local()
    if request.param == "fake":
        return xfer.SegmentStore.fake()
    return xfer.SegmentStore.objects(str(tmp_path))


def test_a_put_is_create_only_and_reads_back_whole_and_in_ranges(store):
    data = bytes(range(256)) * 10
    store.put(_key(), data)
    assert store.get(_key()) == data
    assert store.get(_key(), (100, 300)) == data[100:300]
    # The same bytes again succeed; other bytes conflict and leave the segment as it was.
    store.put(_key(), data)
    with pytest.raises(xfer.Conflict):
        store.put(_key(), data[:-1] + b"x")
    assert store.get(_key()) == data
    head = store.head(_key())
    assert head["key"] == _key() and head["nbytes"] == len(data)
    assert head["crc32c"] is None or isinstance(head["crc32c"], int)
    assert store.head(_key(1)) is None
    with pytest.raises(xfer.NotFound):
        store.get(_key(1))
    with pytest.raises(xfer.Invalid):
        store.get(_key(), (2000, 2561))


def test_lists_and_deletes_go_by_prefix(store):
    keys = [_key(0), _key(1), _key(0, stream="state"), _key(0, host=1), _key(0, weight_version=8)]
    for i, k in enumerate(keys):
        store.put(k, b"x" * (i + 1))
    run = xfer.SegmentPrefix("run-1")
    assert [m["key"] for m in store.list(run)] == sorted(
        keys, key=lambda k: (k.weight_version, k.host, k.stream, k.seq)
    )
    v7 = xfer.SegmentPrefix("run-1", weight_version=7)
    assert len(store.list(v7)) == 4
    assert store.delete(xfer.SegmentPrefix.of(keys[1])) == 2
    assert store.delete(v7) == 1 + 3 + 4
    assert [m["key"] for m in store.list(run)] == [keys[4]]
    with pytest.raises(xfer.Invalid):
        xfer.SegmentPrefix("run-1", engine="engine-0")


def test_a_region_a_desc_and_a_desc_list_are_put_in_place(store):
    agent = xfer.Agent("segments")
    pool = agent.alloc_pinned(1 << 20, piece_bytes=1 << 20)
    view = xfer.host_array(pool)
    view[:] = np.arange(1 << 20, dtype=np.uint64).astype(np.uint8)
    want = bytes(view)
    store.put(_key(0), pool)
    store.put(_key(1), pool.desc(4096, 1000))
    store.put(_key(2), pool.descs(0, 3 << 16, chunk_bytes=1 << 16) + pool.descs(1 << 19, 10))
    assert store.get(_key(0)) == want
    assert store.get(_key(1)) == want[4096:5096]
    assert store.get(_key(2)) == want[: 3 << 16] + want[1 << 19 : (1 << 19) + 10]
    # The store holds the bytes as they were put, not the region's memory.
    view[:] = 0
    assert store.get(_key(1)) == want[4096:5096]
    with pytest.raises(TypeError):
        store.put(_key(3), 12)


def test_keys_and_prefixes_refuse_what_a_key_cannot_hold():
    for bad in ({"engine": "a/b"}, {"run": ""}, {"kv_spec": "x" * 129}):
        with pytest.raises(xfer.Invalid):
            _key(**bad)
    with pytest.raises(xfer.Invalid):
        _key(stream="window")
    k = _key(5)
    assert (k.run, k.weight_version, k.kv_spec, k.engine, k.host, k.stream, k.seq) == (
        "run-1", 7, "a1b2c3", "engine-0", 0, "blocks", 5)  # fmt: skip
    assert hash(k) == hash(_key(5)) and k != _key(6)


def test_caps_say_what_each_store_survives_and_its_limits(tmp_path):
    local = xfer.SegmentStore.local().caps()
    assert local["survives"] == "process" and local["write_bytes_per_s"] is None
    objects = xfer.SegmentStore.objects(str(tmp_path)).caps()
    assert objects["survives"] == "region" and objects["max_segment_bytes"] == 256 << 20
    fake = xfer.SegmentStore.fake(survives="slice", write_bytes_per_s=1e9, first_byte_s=0.1,
                                  max_segment_bytes=1 << 30, requests_per_s=1000).caps()  # fmt: skip
    assert fake == {"survives": "slice", "max_segment_bytes": 1 << 30,
                    "write_bytes_per_s": 1e9, "read_bytes_per_s": None, "first_byte_s": 0.1,
                    "requests_per_s": 1000}  # fmt: skip


def test_the_fakes_knobs_cost_time_and_refuse_past_their_limits():
    store = xfer.SegmentStore.fake(write_bytes_per_s=1e6, first_byte_s=0.05, max_segment_bytes=1 << 20,
                                   requests_per_s=3)  # fmt: skip
    t0 = time.perf_counter()
    store.put(_key(), b"x" * 100_000)
    assert time.perf_counter() - t0 >= 0.15
    with pytest.raises(xfer.Invalid):
        store.put(_key(1), b"x" * ((1 << 20) + 1))
    store.head(_key())
    with pytest.raises(xfer.Busy):
        store.head(_key())
