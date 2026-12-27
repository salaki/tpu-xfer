"""Requests with `verify="deferred"` and with a transform, from Python on CPU: a deferred read that
lands unchecked bytes and reports each destination descriptor's landed sum, which `mismatches`
compares with the expected one (a corrupt source is found there, not by a failed request); the
device checksum of a deferred request through a ring taken in one program a chunk, not one a
descriptor, with the HBM backend on CPU devices; and zstd frames decoded into the destination
descriptors of a file's chunks, a corrupt chunk failing with a `TransformError` that names its
descriptor. CPU has no kDLTPUHost import: a copy into pinned_host memory stands in for it."""

import json

import google_crc32c
import jax
import numpy as np
import pytest
import tpu_xfer as xfer
import tpu_xfer_jax as xjax
from jax.sharding import SingleDeviceSharding

PIECE = 4096


def _imported(slot, device):
    """CPU's stand-in for `xjax.import_pinned`: `slot` copied into `device`'s pinned_host
    memory."""
    return jax.device_put(np.array(slot), SingleDeviceSharding(device, memory_kind="pinned_host"))


def _crc(data) -> int:
    return google_crc32c.value(bytes(data))


def _bytes(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8)


def _peer(dst: xfer.Agent, src: xfer.Agent, tcp: bool) -> xfer.Peer:
    """`src` as `dst` reads it: over tcp if `tcp`, else within the process."""
    meta = json.loads(src.local_meta())
    if tcp:
        meta["process"] ^= 1
    return dst.load_remote(json.dumps(meta).encode())


@pytest.mark.parametrize("tcp", [False, True])
def test_a_deferred_read_reports_each_crc_and_a_corrupt_source_is_found_by_mismatches(tcp):
    src, dst = xfer.Agent("src", listen="127.0.0.1:0"), xfer.Agent("dst", listen="127.0.0.1:0")
    n = 4 * PIECE
    want = _bytes(n, 0)
    corrupt = want.copy()
    corrupt[PIECE + 5] ^= 1
    held = src.register_host(corrupt)
    # Each descriptor carries the CRC-32C of the bytes the source should hold.
    sums = xfer.DescList([
        held.desc(i * PIECE, PIECE, crc32c=_crc(want[i * PIECE : (i + 1) * PIECE])) for i in range(4)
    ])  # fmt: skip
    peer = _peer(dst, src, tcp)
    into = dst.register_host(np.zeros(n, np.uint8))
    grant = src.expose(sums)
    report = dst.request(xfer.Remote(peer, grant), into.descs(chunk_bytes=PIECE),
                         verify="deferred").post().wait()  # fmt: skip
    np.testing.assert_array_equal(xfer.host_array(into), corrupt)
    landed = [_crc(corrupt[i * PIECE : (i + 1) * PIECE]) for i in range(4)]
    expected = [_crc(want[i * PIECE : (i + 1) * PIECE]) for i in range(4)]
    assert [(s["desc"], s["got"], s["expected"]) for s in report["sums"]] == [
        (i, landed[i], expected[i]) for i in range(4)
    ]
    assert xfer.mismatches(report) == [{"desc": 1, "got": landed[1], "expected": expected[1]}]
    # The default mode fails the request on the same descriptor.
    grant = src.expose(sums)
    with pytest.raises(xfer.IntegrityError, match="descriptor 1") as e:
        dst.request(xfer.Remote(peer, grant), into.descs(chunk_bytes=PIECE)).post().wait()
    assert (e.value.desc, e.value.expected, e.value.got) == (1, expected[1], landed[1])
    # A request that is not deferred reports no sums.
    grant = src.expose(xfer.DescList([sums[0]]))
    report = (
        dst.request(xfer.Remote(peer, grant), xfer.DescList([into.desc(0, PIECE)])).post().wait()
    )
    assert report["sums"] == [] and xfer.mismatches(report) == []


def test_an_unknown_verify_or_transform_is_refused():
    agent = xfer.Agent("a")
    region = agent.register_host(np.zeros(PIECE, np.uint8))
    with pytest.raises(ValueError, match="deferred"):
        agent.request(region.descs(), region.descs(), verify="later")
    with pytest.raises(ValueError, match="zstd"):
        agent.request(region.descs(), region.descs(), transform="lz4")


def _device(agent, n: int) -> xfer.Region:
    (region,) = agent.register_device(jax.device_put(np.zeros(n, np.uint32), jax.devices()[0]))
    return region


def _device_sums(words: np.ndarray, descs: xfer.DescList) -> list[tuple[int, int]]:
    """The device checksum of each of `descs`' words of `words`, as its two lanes."""
    parts = [(descs[i].offset // 4, descs[i].nbytes // 4) for i in range(len(descs))]
    lanes = [xjax.checksum_host(words[at : at + k], (at,)) for at, k in parts]
    return [(int(x[0]), int(x[1])) for x in lanes]


def test_deferred_device_sums_are_one_program_a_chunk_not_one_a_descriptor():
    hbm = xjax.HbmBackend(import_pinned=_imported)
    agent = xfer.Agent("a")
    agent.add_backend(hbm)
    descs, chunk = 64, 16 * PIECE
    n = descs * PIECE // 4
    want = np.random.default_rng(1).integers(0, 2**32, n, dtype=np.uint32)
    src = agent.register_host(want.view(np.uint8))
    region = _device(agent, n)
    from_descs, into = src.descs(chunk_bytes=PIECE), region.descs(chunk_bytes=PIECE)
    assert len(into) == descs
    report = agent.request(from_descs, into, chunk_bytes=chunk, verify="deferred").post().wait()
    np.testing.assert_array_equal(np.asarray(region.owner.array), want)
    lanes = _device_sums(want, into)
    assert [s["got"] for s in report["sums"]] == lanes
    assert all(s["expected"] is None for s in report["sums"])
    # One program that writes and sums each of the 4 chunks of 16 descriptors.
    assert hbm.counters["writes"] == 4
    # A device sum that is not the one that landed is reported, and the request completes.
    wrong = xfer.DescList([into[i].with_sum(device_sum=(1, 2) if i == 7 else lanes[i])
                           for i in range(descs)])  # fmt: skip
    report = agent.request(from_descs, wrong, chunk_bytes=chunk, verify="deferred").post().wait()
    assert xfer.mismatches(report) == [{"desc": 7, "got": lanes[7], "expected": (1, 2)}]
    # Checked as each descriptor lands, a descriptor with a sum is a move of its own, and the 16 of
    # a chunk share its slot, so that each chunk is one program still, each descriptor checked by
    # its own sum.
    right = xfer.DescList([into[i].with_sum(device_sum=lanes[i]) for i in range(descs)])
    before = hbm.counters["writes"]
    agent.request(from_descs, right, chunk_bytes=chunk).post().wait()
    assert hbm.counters["writes"] - before == 4
    bad = xfer.DescList([into[i].with_sum(device_sum=(1, 2) if i == 21 else lanes[i])
                         for i in range(descs)])  # fmt: skip
    with pytest.raises(xfer.IntegrityError, match="descriptor 21"):
        agent.request(from_descs, bad, chunk_bytes=chunk).post().wait()


def _zstd_frame(data: bytes) -> bytes:
    """A zstd frame holding `data` in one raw block, which any zstd decoder reads: the magic, a
    single-segment frame header with a 4-byte content size, and the block."""
    assert len(data) < 1 << 16
    header = bytes([0b10100000]) + len(data).to_bytes(4, "little")
    block = ((len(data) << 3) | 1).to_bytes(3, "little")  # the last block, of the raw type
    return b"\x28\xb5\x2f\xfd" + header + block + data


def test_zstd_frames_decode_into_the_destination_descriptors_and_a_corrupt_one_is_named(tmp_path):
    agent = xfer.Agent("a")
    chunk, count = 16 << 10, 5
    want = _bytes(count * chunk, 2)
    frames = [_zstd_frame(want[i * chunk : (i + 1) * chunk].tobytes()) for i in range(count)]
    blob = b"".join(frames)
    path = tmp_path / "chunks.zst"
    path.write_bytes(blob)
    f = agent.register_file(str(path), len(blob))
    at = np.cumsum([0] + [len(x) for x in frames])
    src = xfer.DescList([f.desc(int(at[i]), len(frames[i]), crc32c=_crc(frames[i]))
                         for i in range(count)])  # fmt: skip
    pool = agent.alloc_pinned(count * chunk, piece_bytes=count * chunk)
    report = agent.request(src, pool.descs(chunk_bytes=chunk), transform="zstd").post().wait()
    np.testing.assert_array_equal(xfer.host_array(pool), want)
    assert (report["bytes"], report["source_bytes"]) == (count * chunk, len(blob))
    assert [h["backend"] for h in report["hops"]] == ["disk", "transform"]
    # A chunk that is not a frame, with no sum to give it away: the transform fails, naming it.
    ruined = bytearray(blob)
    ruined[int(at[3]) : int(at[4])] = b"\xaa" * len(frames[3])
    path.write_bytes(ruined)
    f = agent.register_file(str(path), len(blob))
    bare = xfer.DescList([f.desc(int(at[i]), len(frames[i])) for i in range(count)])
    with pytest.raises(xfer.TransformError, match="descriptor 3") as e:
        agent.request(bare, pool.descs(chunk_bytes=chunk), transform="zstd").post().wait()
    assert e.value.desc == 3
    # A chunk whose bytes are not the ones its CRC-32C is of is refused before the transform.
    summed = xfer.DescList([f.desc(int(at[i]), len(frames[i]), crc32c=_crc(frames[i]))
                            for i in range(count)])  # fmt: skip
    with pytest.raises(xfer.IntegrityError, match="descriptor 3"):
        agent.request(summed, pool.descs(chunk_bytes=chunk), transform="zstd").post().wait()
