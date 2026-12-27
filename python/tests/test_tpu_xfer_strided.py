"""Strided descriptors from Python: a `Desc` of `count` blocks of `nbytes` at `offset + i * stride`
of one region. Each route (memcpy, tcp, a file, an object, a ring through device memory) moves
the same bytes for a strided entry as for the plain list of its blocks, over seeded random
shapes, and as numpy gathers and scatters them."""

import json

import jax
import numpy as np
import pytest
import tpu_xfer as xfer
import tpu_xfer_jax as xjax
from jax.sharding import SingleDeviceSharding

PAGE = 4096


def _imported(slot, device):
    """CPU's stand-in for `xjax.import_pinned`: `slot` copied into `device`'s pinned_host
    memory."""
    return jax.device_put(np.array(slot), SingleDeviceSharding(device, memory_kind="pinned_host"))


def _pattern(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(1, 256, n, dtype=np.uint8)


def _over_tcp(agent: xfer.Agent, of: xfer.Agent) -> xfer.Peer:
    """`agent`'s peer `of`, as one of another process, which it reads over tcp."""
    meta = json.loads(of.local_meta())
    meta["process"] ^= 1
    return agent.load_remote(json.dumps(meta).encode())


class Shape:
    """`count` blocks of `nbytes` at `offset + i * stride`, and the destination those bytes are
    scattered into: another shape of as many bytes."""

    def __init__(self, offset, nbytes, stride, count):
        self.offset, self.nbytes, self.stride, self.count = offset, nbytes, stride, count

    def blocks(self):
        return [(self.offset + i * self.stride, self.nbytes) for i in range(self.count)]

    @property
    def size(self):
        """The bytes of a region that holds the blocks."""
        return self.offset + (self.count - 1) * self.stride + self.nbytes

    def strided(self, region):
        return region.desc_strided(self.offset, self.nbytes, self.stride, self.count)

    def plain(self, region):
        return xfer.DescList([region.desc(at, n) for at, n in self.blocks()])

    def gather(self, buf):
        return np.concatenate([buf[at : at + n] for at, n in self.blocks()])

    def scatter(self, stream, size):
        """A zeroed buffer of `size` bytes with `stream` laid into the blocks."""
        out = np.zeros(size, np.uint8)
        for at, n in self.blocks():
            out[at : at + n], stream = stream[:n], stream[n:]
        return out


def _shapes(rng, unit=1):
    """A source shape and a destination of as many bytes, of blocks that are multiples of `unit`
    bytes, the stride one of: adjacent blocks (one run), a multiple of the block, or a gap."""
    n = unit * int(rng.integers(1, 60))
    count = int(rng.integers(1, 17))
    pick = rng.integers(0, 3)
    if pick == 0:
        stride = n
    elif pick == 1:
        stride = n * int(rng.integers(1, 5))
    else:
        stride = n + unit * int(rng.integers(1, 40))
    src = Shape(unit * int(rng.integers(0, 8)), n, stride, count)
    k = [k for k in (1, 2, 4) if count % k == 0][-1]
    other = rng.integers(0, 3)
    if other == 0:
        dst = Shape(unit * int(rng.integers(0, 8)), n * count, n * count, 1)
    elif other == 1:
        dst = Shape(unit * int(rng.integers(0, 8)), n, n + unit * int(rng.integers(0, 40)), count)
    else:
        step = n * k + unit * int(rng.integers(0, 40))
        dst = Shape(unit * int(rng.integers(0, 8)), n * k, step, count // k)
    return src, dst


def test_a_strided_descriptor_names_its_blocks_and_a_list_counts_them():
    agent = xfer.Agent("a", threads_per_node=1)
    r = agent.register_host(np.zeros(1 << 20, np.uint8))
    d = r.desc_strided(8, 100, 4096, 200)
    assert (d.offset, d.block_nbytes, d.stride, d.count, d.nbytes) == (8, 100, 4096, 200, 20_000)
    assert "count=200" in repr(d) and "stride=4096" in repr(d)
    # A plain descriptor is one block, and so is a strided one of one.
    plain = r.desc(8, 100)
    assert (plain.block_nbytes, plain.count, plain.nbytes) == (100, 1, 100)
    assert r.desc_strided(8, 100, 4096, 1).count == 1
    lst = xfer.DescList([plain, d]) + xfer.DescList([r.desc_strided(0, 64, 64, 8)])
    assert (len(lst), lst.nblocks, lst.nbytes) == (3, 1 + 200 + 8, 100 + 20_000 + 512)
    assert [lst[i].count for i in range(len(lst))] == [1, 200, 8]
    assert [x.count for x in lst] == [1, 200, 8]
    # A block has no sum of its own: a strided descriptor takes none, a plain one still does.
    with pytest.raises(xfer.Invalid, match="sum"):
        d.with_sum(crc32c=1)
    assert plain.with_sum(crc32c=1).crc32c == 1
    assert r.desc_strided(8, 100, 4096, 1).with_sum(crc32c=1).crc32c == 1


def test_an_entry_that_cannot_name_its_blocks_is_refused_when_the_request_is_planned():
    agent = xfer.Agent("a", threads_per_node=1)
    r = agent.register_host(np.zeros(1 << 20, np.uint8))
    dst = agent.register_host(np.zeros(1 << 20, np.uint8)).descs()

    def refused(d, match):
        with pytest.raises(xfer.Invalid, match=match):
            agent.request(xfer.DescList([d]), dst)

    refused(r.desc_strided(0, 16, 0, 4), "overlap")
    refused(r.desc_strided(0, 16, 15, 4), "overlap")
    refused(r.desc_strided(0, 0, 16, 4), "no bytes")
    refused(r.desc_strided(0, 16, 64, 0), "no blocks")
    refused(r.desc_strided((1 << 20) - 3 * 64 - 15, 16, 64, 4), "outside region")
    refused(r.desc_strided(0, 16, 64, 10**18), "outside region")
    refused(r.desc_strided(0, 16, 2**63, 4), "outside region")
    refused(r.desc_strided(0, 16, 2**64 - 1, 3), "outside region")
    # An entry that ends in its region is fine, and so is one of overlapping blocks as a source
    # of no destination here: the refusal is of the entry, whichever side it is on.
    ok = agent.register_host(np.zeros(64, np.uint8)).descs()
    last = r.desc_strided((1 << 20) - 3 * 64 - 16, 16, 64, 4)
    agent.request(xfer.DescList([last]), ok).post().wait()
    with pytest.raises(xfer.Invalid, match="overlap"):
        agent.request(r.descs(), xfer.DescList([r.desc_strided(0, 16, 8, 4)]))


def test_a_strided_request_moves_what_the_plain_list_of_its_blocks_moves_in_memory():
    agent = xfer.Agent("a", threads_per_node=2)
    rng = np.random.default_rng(1)
    for trial in range(40):
        src, dst = _shapes(rng)
        buf = _pattern(src.size, trial)
        sr = agent.register_host(buf)
        want = dst.scatter(src.gather(buf), dst.size)
        for strided in (True, False):
            out = np.zeros(dst.size, np.uint8)
            dr = agent.register_host(out)
            if strided:
                lists = xfer.DescList([src.strided(sr)]), xfer.DescList([dst.strided(dr)])
            else:
                lists = src.plain(sr), dst.plain(dr)
            report = agent.request(*lists).post().wait()
            assert report["bytes"] == src.count * src.nbytes
            np.testing.assert_array_equal(out, want, err_msg=f"trial {trial} strided={strided}")


def test_a_strided_list_is_read_over_tcp_as_the_blocks_of_a_plain_one_are():
    src_agent = xfer.Agent("src", listen="127.0.0.1:0", threads_per_node=2)
    dst_agent = xfer.Agent("dst", listen="127.0.0.1:0", threads_per_node=2)
    peer = _over_tcp(dst_agent, src_agent)
    rng = np.random.default_rng(2)
    for trial in range(12):
        src, dst = _shapes(rng)
        buf = _pattern(src.size, 100 + trial)
        sr = src_agent.register_host(buf)
        want = dst.scatter(src.gather(buf), dst.size)
        for strided in (True, False):
            lst = xfer.DescList([src.strided(sr)]) if strided else src.plain(sr)
            grant = src_agent.expose(lst, deadline_s=60)
            assert grant.nbytes == src.count * src.nbytes
            out = np.zeros(dst.size, np.uint8)
            dr = dst_agent.register_host(out)
            into = xfer.DescList([dst.strided(dr)]) if strided else dst.plain(dr)
            report = dst_agent.request(xfer.Remote(peer, grant), into).post().wait(timeout_s=60)
            assert report["bytes"] == src.count * src.nbytes
            np.testing.assert_array_equal(out, want, err_msg=f"trial {trial} strided={strided}")


def test_a_pending_grant_of_a_strided_list_is_armed_a_block_at_a_time_and_read_over_tcp():
    src_agent = xfer.Agent("src", listen="127.0.0.1:0", threads_per_node=2)
    dst_agent = xfer.Agent("dst", listen="127.0.0.1:0", threads_per_node=2)
    peer = _over_tcp(dst_agent, src_agent)
    src = Shape(16, 1000, 3000, 10)
    buf = _pattern(src.size, 7)
    sr = src_agent.register_host(buf)
    grant = src_agent.expose(xfer.DescList([src.strided(sr)]), deadline_s=60, pending=True)
    assert grant.nbytes == 10_000
    out = np.zeros(10_000, np.uint8)
    dr = dst_agent.register_host(out)
    posted = dst_agent.request(xfer.Remote(peer, grant), dr.descs()).post()
    # The blocks are the grant's descriptors: 10 of them, armed by their index.
    with pytest.raises(xfer.Invalid, match="of a grant of 10"):
        src_agent.landed(grant, [10])
    for i in (3, 0, 9, 1, 2, 4, 5, 6, 7, 8):
        src_agent.landed(grant, [i])
    assert posted.wait(timeout_s=60)["bytes"] == 10_000
    np.testing.assert_array_equal(out, src.gather(buf))
    # A strided descriptor binds no one descriptor.
    unbound = src_agent.expose_pending([(1000,)], deadline_s=60)
    with pytest.raises(xfer.Invalid, match="strided"):
        src_agent.land(unbound, 0, sr.desc_strided(0, 1000, 2000, 2))


def test_a_strided_list_is_written_into_a_file_and_read_back_from_it(tmp_path):
    agent = xfer.Agent("a", threads_per_node=2)
    rng = np.random.default_rng(3)
    for trial in range(10):
        src, dst = _shapes(rng)
        buf = _pattern(src.size, 200 + trial)
        sr = agent.register_host(buf)
        want = dst.scatter(src.gather(buf), dst.size)
        path = str(tmp_path / f"f{trial}.bin")
        f = agent.register_file(path, dst.size, write=True)
        blocks = xfer.DescList([src.strided(sr)])
        agent.request(blocks, xfer.DescList([dst.strided(f)])).post().wait()
        assert np.fromfile(path, np.uint8).tobytes() == want.tobytes()
        # Read back from the file's strided blocks into plain memory.
        back = np.zeros(src.count * src.nbytes, np.uint8)
        stored = xfer.DescList([dst.strided(agent.register_file(path, dst.size))])
        agent.request(stored, agent.register_host(back).descs()).post().wait()
        np.testing.assert_array_equal(back, src.gather(buf))


def test_a_strided_list_is_read_from_an_object_and_written_to_one_whole_only(tmp_path):
    agent = xfer.Agent("a", threads_per_node=2)
    rng = np.random.default_rng(4)
    for trial in range(6):
        src, dst = _shapes(rng)
        buf = _pattern(src.size, 300 + trial)
        sr = agent.register_host(buf)
        stream = src.gather(buf)
        # Written whole by a strided source, in order.
        path = str(tmp_path / f"o{trial}.bin")
        whole = agent.register_object(path, len(stream)).descs()
        agent.request(xfer.DescList([src.strided(sr)]), whole).post().wait()
        assert (tmp_path / f"o{trial}.bin").read_bytes() == stream.tobytes()
        # Read in ranges, the bytes of its blocks laid into the destination's.
        out = np.zeros(dst.size, np.uint8)
        into = xfer.DescList([dst.strided(agent.register_host(out))])
        agent.request(agent.register_object(path).descs(), into).post().wait()
        np.testing.assert_array_equal(out, dst.scatter(stream, dst.size))
    # A destination object is written whole, not into blocks with gaps.
    sr = agent.register_host(_pattern(4096, 0))
    gapped = agent.register_object(str(tmp_path / "gapped.bin"), 4096 * 3)
    with pytest.raises(xfer.Invalid, match="whole"):
        agent.request(sr.descs(), xfer.DescList([gapped.desc_strided(0, 2048, 4096, 2)]))


def _agent(name: str, **kw) -> xfer.Agent:
    agent = xfer.Agent(name, **kw)
    agent.add_backend(xjax.HbmBackend(import_pinned=_imported))
    return agent


def test_a_strided_list_moves_into_device_memory_and_out_of_it_through_a_ring():
    agent = _agent("a", threads_per_node=2)
    rng = np.random.default_rng(5)
    chunk = 64 << 10
    for trial in range(5):
        src, dst = _shapes(rng, unit=PAGE)
        buf = _pattern(src.size, 400 + trial)
        want = src.gather(buf)
        sr = agent.register_host(buf)
        n = len(want) // 4

        def device(n=n):
            zeros = jax.device_put(np.zeros(n, np.uint32), jax.devices()[0])
            return agent.register_device(zeros)[0]

        # Gathered into device memory from the strided blocks, and from the plain list of them.
        for strided in (True, False):
            hbm = device()
            lst = xfer.DescList([src.strided(sr)]) if strided else src.plain(sr)
            agent.request(lst, hbm.descs(), chunk_bytes=chunk).post().wait()
            np.testing.assert_array_equal(np.asarray(hbm.owner.array).view(np.uint8), want)
        # Scattered out of device memory into strided blocks.
        out = np.zeros(dst.size, np.uint8)
        into = xfer.DescList([dst.strided(agent.register_host(out))])
        report = agent.request(hbm.descs(), into, chunk_bytes=chunk).post().wait()
        assert report["bytes"] == len(want)
        np.testing.assert_array_equal(out, dst.scatter(want, dst.size))
