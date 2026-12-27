"""A read over tcp of many small arms into device memory, and the moves of a pinned pool's small
blocks into it, with the HBM backend on CPU devices: the programs that write the bytes are a
bounded number (one program for a group of arms, not one an arm), the bytes land exactly, the sums
are checked or reported for each descriptor, a corrupt block is named by its descriptor, and a
request that ends early (a deadline, a cancel) leaves the backend holding nothing. CPU has no
kDLTPUHost import: a copy into pinned_host memory stands in for it."""

import json
import time

import google_crc32c
import jax
import numpy as np
import pytest
import tpu_xfer as xfer
import tpu_xfer_jax as xjax
from jax.sharding import SingleDeviceSharding

# Agents, backends and pools, held to the interpreter's exit: the library lets a backend's pools
# go before jax's client does at the exit of a process whose backend has run requests.
_HELD: list = []


def _imported(slot, device):
    """CPU's stand-in for `xjax.import_pinned`: `slot` copied into `device`'s pinned_host
    memory."""
    return jax.device_put(np.array(slot), SingleDeviceSharding(device, memory_kind="pinned_host"))


def _crc(data) -> int:
    return google_crc32c.value(bytes(data))


def _over_tcp(agent: xfer.Agent, of: xfer.Agent) -> xfer.Peer:
    """`agent`'s peer `of`, as one of another process, which it reads over tcp."""
    meta = json.loads(of.local_meta())
    meta["process"] ^= 1
    return agent.load_remote(json.dumps(meta).encode())


def _bound(arms: int) -> int:
    """The most programs a request of `arms` small arms writes with: one a sixteenth of them, and
    a few for the runs a check or a short tail breaks."""
    return arms // 16 + 4


def _idle(hbm: xjax.HbmBackend) -> bool:
    """Whether the backend holds nothing of any batch, once it has stopped with them."""
    for _ in range(600):
        if not (hbm._live or hbm._queued or hbm._flight or hbm._ending or hbm._summing):
            return True
        time.sleep(0.05)
    return False


class World:
    """A source agent holding `arms` blocks of `block` bytes, a reader whose HBM backend writes
    them into a device region over loopback tcp, and the block bytes as words."""

    def __init__(self, arms: int, block: int, gap: int = 0):
        self.arms, self.block, self.gap = arms, block, gap
        self.src = xfer.Agent("src", listen="127.0.0.1:0")
        self.dst = xfer.Agent("dst", listen="127.0.0.1:0")
        self.hbm = xjax.HbmBackend(import_pinned=_imported)
        self.dst.add_backend(self.hbm)
        self.words = np.random.default_rng(arms + block).integers(
            0, 2**32, arms * block // 4, dtype=np.uint32
        )
        self.bytes = self.words.view(np.uint8)
        self.held = self.src.register_host(self.bytes.copy())
        self.peer = _over_tcp(self.dst, self.src)
        stride = block + gap
        (self.region,) = self.dst.register_device(
            jax.device_put(np.zeros(arms * stride // 4, np.uint32), jax.devices()[0])
        )
        _HELD.append((self.src, self.dst, self.hbm, self.region))

    def crcs(self) -> list[int]:
        return [_crc(self.bytes[i * self.block : (i + 1) * self.block]) for i in range(self.arms)]

    def dst_desc(self, i: int, device_sum: bool = False, wrong: bool = False) -> xfer.Desc:
        """Destination block `i`, with the device checksum its bytes land with if asked."""
        at = i * (self.block + self.gap)
        d = self.region.desc(at, self.block)
        if not (device_sum or wrong):
            return d
        w = self.block // 4
        lanes = xjax.checksum_host(self.words[i * w : (i + 1) * w], (at // 4,))
        return d.with_sum(device_sum=(1, 2) if wrong else (int(lanes[0]), int(lanes[1])))

    def dsts(self, **kw) -> xfer.DescList:
        return xfer.DescList([self.dst_desc(i, **kw) for i in range(self.arms)])

    def device_sums(self) -> list[tuple[int, int]]:
        out = []
        for i in range(self.arms):
            w = self.block // 4
            at = i * (self.block + self.gap) // 4
            lanes = xjax.checksum_host(self.words[i * w : (i + 1) * w], (at,))
            out.append((int(lanes[0]), int(lanes[1])))
        return out

    def landed(self) -> np.ndarray:
        """The region's words, and what they should be."""
        return np.asarray(self.region.owner.array)

    def want(self) -> np.ndarray:
        w = self.block // 4
        out = np.zeros(self.arms * (self.block + self.gap) // 4, np.uint32)
        for i in range(self.arms):
            at = i * (self.block + self.gap) // 4
            out[at : at + w] = self.words[i * w : (i + 1) * w]
        return out

    def land(self, grant, order: str, sums: bool, only: int | None = None) -> None:
        """Binds and arms the grant's descriptors in `order`, the first `only` of them if given,
        each with its block's CRC-32C if `sums`."""
        crcs = self.crcs()
        indices = list(range(self.arms))
        for i in indices if order == "forward" else reversed(indices):
            if only is not None and i >= only:
                continue
            sum_ = crcs[i] if sums else None
            self.src.land(grant, i, self.held.desc(i * self.block, self.block), sum=sum_)

    def request(self, grant, dsts, **kw):
        return self.dst.request(xfer.Remote(self.peer, grant), dsts, **kw)


def _hbm_hop(report) -> dict:
    (hop,) = [h for h in report["hops"] if h["backend"] == "hbm"]
    return hop


@pytest.mark.parametrize(("arms", "block"), [(1024, 16 << 10), (4096, 4 << 10)])
@pytest.mark.parametrize("order", ["forward", "reverse"])
@pytest.mark.parametrize("verify", ["sums", "deferred"])
def test_small_pending_arms_are_written_by_a_bounded_number_of_programs(arms, block, order, verify):
    w = World(arms, block)
    grant = w.src.expose_pending([(block,)] * arms)
    # Under `sums` each destination block carries its device checksum, which the request checks as
    # the block lands; under `deferred` the report holds each block's sum.
    dsts = w.dsts(device_sum=verify == "sums")
    posted = w.request(grant, dsts, verify=verify, deadline_s=120).post()
    w.land(grant, order, sums=True)
    report = posted.wait(timeout_s=120)
    np.testing.assert_array_equal(w.landed(), w.want())
    assert w.hbm.counters["writes"] <= _bound(arms), w.hbm.counters
    # Blocks that land one after the other are one write span of a program.
    assert w.hbm.counters["spans"] == w.hbm.counters["writes"], w.hbm.counters
    assert _hbm_hop(report)["batches"] <= _bound(arms), report["hops"]
    if verify == "deferred":
        assert [s["got"] for s in report["sums"]] == w.device_sums()
        assert xfer.mismatches(report) == []
    assert _idle(w.hbm)


def test_blocks_that_land_apart_are_one_program_and_a_span_each():
    arms, block = 1024, 16 << 10
    w = World(arms, block, gap=block)
    grant = w.src.expose_pending([(block,)] * arms)
    posted = w.request(grant, w.dsts(), verify="deferred", deadline_s=120).post()
    w.land(grant, "reverse", sums=False)
    report = posted.wait(timeout_s=120)
    np.testing.assert_array_equal(w.landed(), w.want())
    assert w.hbm.counters["writes"] <= _bound(arms), w.hbm.counters
    assert w.hbm.counters["spans"] == arms, w.hbm.counters
    assert [s["got"] for s in report["sums"]] == w.device_sums()
    assert _idle(w.hbm)


@pytest.mark.parametrize("strided", [True, False])
@pytest.mark.parametrize("verify", ["sums", "deferred"])
def test_a_list_of_ready_blocks_is_read_into_one_descriptor_by_a_bounded_number_of_programs(
    strided, verify
):
    arms, block = 1024, 16 << 10
    w = World(arms, block)
    # The sender's blocks at twice their length apart, as a paged cache's are.
    pool = np.zeros(2 * arms * block, np.uint8)
    pool.reshape(arms, 2 * block)[:, :block] = w.bytes.reshape(arms, block)
    held = w.src.register_host(pool)
    if strided:
        listed = xfer.DescList([held.desc_strided(0, block, 2 * block, arms)])
    else:
        listed = xfer.DescList([held.desc(2 * i * block, block) for i in range(arms)])
    grant = w.src.expose(listed, deadline_s=120)
    whole = w.region.descs(chunk_bytes=arms * block)
    assert len(whole) == 1
    report = w.request(grant, whole, verify=verify, deadline_s=120).post().wait(timeout_s=120)
    np.testing.assert_array_equal(w.landed(), w.words)
    assert w.hbm.counters["writes"] <= _bound(arms), w.hbm.counters
    assert w.hbm.counters["spans"] == w.hbm.counters["writes"], w.hbm.counters
    if verify == "deferred":
        lanes = xjax.checksum_host(w.words, (0,))
        assert [s["got"] for s in report["sums"]] == [(int(lanes[0]), int(lanes[1]))]
    assert _idle(w.hbm)


@pytest.mark.parametrize("armed_by", ["land", "grant"])
def test_a_corrupt_block_in_a_group_is_named_by_its_descriptor(armed_by):
    arms, block, bad = 1024, 16 << 10, 77
    w = World(arms, block)
    crcs = w.crcs()
    sizes = [(block, crcs[i]) if armed_by == "grant" else (block,) for i in range(arms)]
    grant = w.src.expose_pending(sizes)
    # The sender's bytes of block `bad` are not the ones its sum is of.
    xfer.host_array(w.held)[bad * block + 5] ^= 1
    posted = w.request(grant, w.dsts(), verify="sums", deadline_s=120).post()
    w.land(grant, "forward", sums=armed_by == "land")
    with pytest.raises(xfer.IntegrityError, match=f"descriptor {bad}") as e:
        posted.wait(timeout_s=120)
    assert e.value.desc == bad
    assert _idle(w.hbm)


def test_a_device_sum_that_is_not_the_landed_one_is_named_among_many_under_deferred():
    arms, block, bad = 1024, 16 << 10, 500
    w = World(arms, block)
    grant = w.src.expose_pending([(block,)] * arms)
    dsts = xfer.DescList([w.dst_desc(i, wrong=i == bad, device_sum=i != bad) for i in range(arms)])
    posted = w.request(grant, dsts, verify="deferred", deadline_s=120).post()
    w.land(grant, "forward", sums=True)
    report = posted.wait(timeout_s=120)
    np.testing.assert_array_equal(w.landed(), w.want())
    lanes = w.device_sums()
    assert xfer.mismatches(report) == [{"desc": bad, "got": lanes[bad], "expected": (1, 2)}]
    assert w.hbm.counters["writes"] <= _bound(arms), w.hbm.counters
    assert _idle(w.hbm)


def test_a_single_arm_lands_as_one_program_without_waiting_for_others():
    block = 16 << 10
    w = World(1, block, gap=block)
    grant = w.src.expose_pending([(block,)])
    posted = w.request(grant, w.dsts(device_sum=True), deadline_s=120).post()
    time.sleep(0.2)
    assert posted.status()["state"] == "in_progress"
    w.land(grant, "forward", sums=True)
    posted.wait(timeout_s=120)
    np.testing.assert_array_equal(w.landed(), w.want())
    assert (w.hbm.counters["writes"], w.hbm.counters["spans"]) == (1, 1)
    assert _idle(w.hbm)


def test_a_deadline_and_a_cancel_with_arms_never_made_leave_the_backend_holding_nothing():
    arms, block = 256, 16 << 10
    w = World(arms, block)
    # Half the arms are made, in groups some of which are whole and one not: the request ends at
    # its deadline.
    grant = w.src.expose_pending([(block,)] * arms)
    posted = w.request(grant, w.dsts(), deadline_s=3).post()
    w.land(grant, "forward", sums=False, only=arms // 2 + 5)
    with pytest.raises(xfer.DeadlineExceeded):
        posted.wait(timeout_s=60)
    assert _idle(w.hbm)
    # The same, ended by the caller.
    grant = w.src.expose_pending([(block,)] * arms)
    posted = w.request(grant, w.dsts(), deadline_s=120).post()
    w.land(grant, "forward", sums=False, only=arms // 2 + 5)
    posted.cancel()
    with pytest.raises(xfer.Cancelled):
        posted.wait(timeout_s=60)
    assert _idle(w.hbm)
    # A request after them lands.
    grant = w.src.expose_pending([(block,)] * arms)
    posted = w.request(grant, w.dsts(), deadline_s=120).post()
    w.land(grant, "reverse", sums=False)
    posted.wait(timeout_s=120)
    np.testing.assert_array_equal(w.landed(), w.want())
    assert _idle(w.hbm)


@pytest.mark.parametrize("verify", ["sums", "deferred"])
def test_small_blocks_of_a_pinned_pool_that_are_not_adjacent_are_written_by_a_bounded_number(
    verify,
):
    # Memory the backend allocated for the device reaches it with no ring: one batch of moves
    # whose sources are blocks of a pool at twice their length apart.
    arms, block = 256, 16 << 10
    agent, hbm = xfer.Agent("a"), xjax.HbmBackend(import_pinned=_imported)
    agent.add_backend(hbm)
    device = jax.devices()[0]
    words = np.random.default_rng(3).integers(0, 2**32, arms * block // 4, dtype=np.uint32)
    pool = agent.alloc_pinned(2 * arms * block, piece_bytes=2 * arms * block, device=device)
    spread = xfer.host_array(pool, np.uint32).reshape(arms, 2 * block // 4)
    spread[:, : block // 4] = words.reshape(arms, block // 4)
    zeros = jax.device_put(np.zeros(arms * block // 4, np.uint32), device)
    (region,) = agent.register_device(zeros)
    _HELD.append((agent, hbm, pool, region))
    src = xfer.DescList([pool.desc(2 * i * block, block) for i in range(arms)])
    w = block // 4

    def landing(i: int) -> xfer.Desc:
        lanes = xjax.checksum_host(words[i * w : (i + 1) * w], (i * w,))
        return region.desc(i * block, block, device_sum=(int(lanes[0]), int(lanes[1])))

    dst = xfer.DescList([landing(i) for i in range(arms)])
    report = agent.request(src, dst, verify=verify).post().wait(timeout_s=120)
    np.testing.assert_array_equal(np.asarray(region.owner.array), words)
    assert hbm.counters["writes"] <= _bound(arms), hbm.counters
    if verify == "deferred":
        assert xfer.mismatches(report) == []
        assert len(report["sums"]) == arms
    assert _idle(hbm)
