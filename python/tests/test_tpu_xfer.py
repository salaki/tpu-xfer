"""tpu_xfer from Python: an agent's regions (pageable buffers, pinned pools, files, objects of a
local directory), descriptor lists, requests within the process and from a peer process over
tcp, grants, notifications, errors, a backend written in Python, which the agent tells of
each region and hands batches to on its own thread, and a device region's array read while
another thread replaces it."""

import json
import os
import subprocess
import sys
import threading
import time

import google_crc32c
import numpy as np
import pytest
import tpu_xfer as xfer


def _pattern(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8)


def _crcs(data: np.ndarray, chunk: int) -> list[int]:
    return [
        google_crc32c.value(data[at : at + chunk].tobytes()) for at in range(0, len(data), chunk)
    ]


def _summed(descs: xfer.DescList, data: np.ndarray, chunk: int) -> xfer.DescList:
    return xfer.DescList(
        [d.with_sum(crc32c=c) for d, c in zip(descs_of(descs), _crcs(data, chunk), strict=True)]
    )


def descs_of(descs: xfer.DescList) -> list:
    return [descs[i] for i in range(len(descs))]


def test_host_memory_moves_into_a_pinned_pool_and_back_checked_by_its_crcs():
    agent = xfer.Agent("a", threads_per_node=2)
    n, chunk = (6 << 20) + 4096, 1 << 20
    want = _pattern(n, 0)
    src = agent.register_host(want.copy())
    pool = agent.alloc_pinned(8 << 20, piece_bytes=2 << 20)
    assert (pool.kind, pool.nbytes) == ("pinned", 8 << 20)
    # No descriptor of a pool crosses one of its pieces.
    into = pool.descs(0, n, chunk_bytes=3 << 19)
    assert all(d.offset // (2 << 20) == (d.offset + d.nbytes - 1) // (2 << 20)
               for d in descs_of(into))  # fmt: skip
    cut = pool.descs(0, n, chunk_bytes=chunk)
    report = agent.request(_summed(src.descs(chunk_bytes=chunk), want, chunk), cut).post().wait()
    assert report["bytes"] == n and report["seconds"] >= 0
    assert np.array_equal(xfer.host_array(pool)[:n], want)
    # Copied by the 2 workers of the source's node, a part each, each part's copy timed.
    parts = agent.stats()["memcpy_parts"]
    assert sum(p["parts"] for p in parts) == 2 and sum(p["bytes"] for p in parts) == n, parts
    assert all(p["seconds"] > 0 for p in parts), parts
    back = np.zeros(n, np.uint8)
    out = agent.register_host(back)
    posted = agent.request(cut, out.descs(chunk_bytes=chunk)).post()
    posted.wait(timeout_s=30)
    assert posted.status()["state"] == "done" and np.array_equal(back, want)
    # A sum other than the bytes' fails the request by the descriptor it names.
    bad = descs_of(_summed(src.descs(chunk_bytes=chunk), want, chunk))
    bad[2] = bad[2].with_sum(crc32c=bad[2].crc32c ^ 1)
    with pytest.raises(xfer.IntegrityError, match="descriptor 2"):
        agent.request(xfer.DescList(bad), cut).post().wait()


def test_a_default_agent_copies_a_batch_in_a_part_for_each_of_its_24_workers_of_a_node():
    agent = xfer.Agent("a")
    n = 24 * (4 << 20)
    want = _pattern(n, 1)
    src = agent.register_host(want.copy())
    pool = agent.alloc_pinned(n, piece_bytes=n)
    agent.request(src.descs(), pool.descs()).post().wait()
    assert np.array_equal(xfer.host_array(pool), want)
    # The source's bytes over its node's workers: 24 parts of the 4 MiB floor.
    parts = agent.stats()["memcpy_parts"]
    assert [(p["parts"], p["bytes"]) for p in parts] == [(24, n)], parts
    assert all(len(w) == 24 for w in xfer.worker_cpus().values())


def test_a_list_of_many_regions_descriptors_keeps_their_order_and_each_region_registered():
    agent = xfer.Agent("a", threads_per_node=1)
    page = 4096
    bufs = [_pattern(3 * page, k) for k in range(3)]
    regions = [agent.register_host(b.copy()) for b in bufs]
    ids = [r.id for r in regions]
    # Interleaved, page j of region k at place 3 j + k, and joined to a list of one of them.
    src = xfer.DescList([regions[k].desc(j * page, page) for j in range(3) for k in range(3)])
    src = src + xfer.DescList([regions[1].desc(0, page)])
    assert [d.region for d in descs_of(src)] == ids * 3 + [ids[1]]
    del regions
    back = np.zeros(10 * page, np.uint8)
    agent.request(src, agent.register_host(back).descs(chunk_bytes=page)).post().wait()
    pages = [bufs[k][j * page : (j + 1) * page] for j in range(3) for k in range(3)]
    assert np.array_equal(back, np.concatenate([*pages, bufs[1][:page]]))


def test_requests_the_agent_cannot_serve_are_refused_by_kind():
    agent = xfer.Agent("a", max_posted=1, threads_per_node=1)
    r = agent.register_host(np.zeros(4096, np.uint8))
    with pytest.raises(xfer.Invalid, match="outside region"):
        agent.request(r.descs(), xfer.DescList([r.desc(1, 4096)]))
    # Read-only memory is a source and never a destination.
    ro = agent.register_host(bytes(4096))
    agent.request(ro.descs(), r.descs()).post().wait()
    with pytest.raises(xfer.Invalid, match="read-only"):
        agent.request(r.descs(), ro.descs())
    with pytest.raises(xfer.Invalid):
        r.descs(4000, 200)
    assert issubclass(xfer.DeadlineExceeded, xfer.Error)


def test_a_file_and_an_object_are_written_then_read_back(tmp_path):
    agent = xfer.Agent("a", threads_per_node=2)
    n = (5 << 20) + 17
    want = _pattern(n, 1)
    src = agent.register_host(want.copy())
    f = agent.register_file(str(tmp_path / "f.bin"), n, write=True)
    agent.request(src.descs(chunk_bytes=1 << 20), f.descs(chunk_bytes=1 << 20)).post().wait()
    assert (tmp_path / "f.bin").read_bytes() == want.tobytes()
    o = agent.register_object(str(tmp_path / "o.bin"), n)
    agent.request(src.descs(), o.descs()).post().wait()
    # An object looked up as it is, read back whole: checked against the CRC its store reports
    # where it reports one.
    o = agent.register_object(str(tmp_path / "o.bin"))
    assert (o.kind, o.nbytes) == ("object", n)
    got = np.zeros(n, np.uint8)
    agent.request(o.descs(), agent.register_host(got).descs()).post().wait()
    assert np.array_equal(got, want)
    with pytest.raises(xfer.NotFound, match="no such object"):
        agent.register_object(str(tmp_path / "missing"))
    assert issubclass(xfer.NotFound, xfer.IoError)


_PEER = r"""
import os, sys, time
import numpy as np
import tpu_xfer as xfer

out = sys.argv[1]
agent = xfer.Agent("peer", listen="127.0.0.1:0")
data = np.random.default_rng(7).integers(0, 256, 3 << 20, dtype=np.uint8)
region = agent.register_host(data)
grant = agent.expose(region.descs(chunk_bytes=1 << 20), deadline_s=60)


def put(name, b):
    with open(out + name + ".tmp", "wb") as f:
        f.write(b)
    os.rename(out + name + ".tmp", out + name)


put(".meta", agent.local_meta())
put(".grant", grant.to_bytes())
got = agent.notifications().recv(timeout_s=60)
put(".told", got[0].encode() + b" " + got[1])
# Serves until the reader is done with it.
deadline = time.monotonic() + 60
while not os.path.exists(out + ".done") and time.monotonic() < deadline:
    time.sleep(0.05)
"""


def test_a_read_of_a_peer_process_grant_lands_over_tcp_and_tells_the_peer(tmp_path):
    out = str(tmp_path / "peer")
    peer = subprocess.Popen([sys.executable, "-c", _PEER, out], env=os.environ.copy())
    try:
        deadline = time.monotonic() + 60
        while not os.path.exists(out + ".grant"):
            assert time.monotonic() < deadline and peer.poll() is None, peer.poll()
            time.sleep(0.05)
        agent = xfer.Agent("me", listen="127.0.0.1:0", tcp_window_bytes=1 << 20)
        with open(out + ".meta", "rb") as f:
            remote = agent.load_remote(f.read())
        with open(out + ".grant", "rb") as f:
            grant = xfer.Grant.from_bytes(f.read())
        assert remote.name == "peer" and grant.nbytes == 3 << 20
        agent.connect(remote)
        # Warm-up carries bytes over each stream, and they are in no count of the stats below.
        warmed = agent.warm_up(remote, bytes_per_stream=1 << 20, seconds=0.0)
        assert warmed["streams"] == xfer.network()["tcp_streams"]
        assert warmed["bytes"] == warmed["streams"] * (1 << 20)
        got = np.zeros(3 << 20, np.uint8)
        into = agent.register_host(got).descs(chunk_bytes=1 << 20)
        req = agent.request(xfer.Remote(remote, grant), into, notify=b"landed")
        report = req.post().wait(timeout_s=60)
        want = np.random.default_rng(7).integers(0, 256, 3 << 20, dtype=np.uint8)
        assert np.array_equal(got, want)
        # Loopback is no data NIC: its bytes are by its address, after the data NICs'.
        nics = xfer.network()["nics"]
        loopback = {"nic": "127.0.0.1", "bytes": 3 << 20}
        assert [{k: n[k] for k in ("nic", "bytes")} for n in report["nics"]] == [
            *({"nic": name, "bytes": 0} for name in nics),
            loopback,
        ]
        stats = agent.stats()
        assert stats["nics"][-1]["nic"] == "127.0.0.1"
        assert (stats["nics"][-1]["received"], stats["nics"][-1]["sent"]) == (3 << 20, 0)
        assert stats["tcp_streams"] == xfer.network()["tcp_streams"]
        # The grant allowed one read.
        with pytest.raises(xfer.Revoked):
            req.post().wait(timeout_s=30)
        while not os.path.exists(out + ".told"):
            assert time.monotonic() < deadline and peer.poll() is None, peer.poll()
            time.sleep(0.05)
        with open(out + ".told", "rb") as f:
            assert f.read() == b"me landed"
        open(out + ".done", "w").close()
        assert peer.wait(timeout=60) == 0
    finally:
        if peer.poll() is None:
            peer.kill()
            peer.wait()


def test_a_notification_of_a_write_lists_the_descriptors_checked_against_the_grants_sums():
    writer = xfer.Agent("writer", threads_per_node=2)
    node = xfer.Agent("node", listen="127.0.0.1:0", threads_per_node=2)
    chunk, n = 1 << 16, 4 << 16
    want = _pattern(n, 5)
    dest = np.zeros(n, np.uint8)
    descs = descs_of(node.register_host(dest).descs(chunk_bytes=chunk))
    # Only the odd chunks of the grant have a sum.
    summed = [
        d.with_sum(crc32c=c) if i % 2 else d
        for i, (d, c) in enumerate(zip(descs, _crcs(want, chunk), strict=True))
    ]
    grant = node.expose(xfer.DescList(summed), deadline_s=60, write=True)
    src = writer.register_host(want.copy()).descs(chunk_bytes=chunk)
    to = xfer.Remote(writer.load_remote(node.local_meta()), grant)
    writer.request(src, to, notify=b"w").post().wait(timeout_s=60)
    assert node.notifications().recv(timeout_s=30) == ("writer", b"w", [1, 3])
    assert node.notifications().try_recv() is None
    assert np.array_equal(dest, want)


def test_metadata_and_a_grant_of_another_wire_version_or_none_are_refused_naming_both():
    a = xfer.Agent("a", listen="127.0.0.1:0")
    b = xfer.Agent("b", listen="127.0.0.1:0")
    grant = a.expose(a.register_host(np.zeros(4096, np.uint8)).descs(), deadline_s=60)
    meta, body = json.loads(a.local_meta()), json.loads(grant.to_bytes())
    ours = meta["wire"]
    assert body["wire"] == ours
    for theirs in (ours + 1, None):
        for fields in (meta, body):
            if theirs is None:
                del fields["wire"]
            else:
                fields["wire"] = theirs
        refusal = f"^wire version mismatch with a: ours {ours}, theirs {theirs or 0}$"
        with pytest.raises(xfer.WireMismatch, match=refusal):
            b.load_remote(json.dumps(meta).encode())
        with pytest.raises(xfer.WireMismatch, match=refusal):
            xfer.Grant.from_bytes(json.dumps(body).encode())


def test_an_agent_refuses_a_tcp_window_below_one_kib():
    with pytest.raises(xfer.Invalid, match="tcp_window_bytes"):
        xfer.Agent("a", tcp_window_bytes=1023)
    xfer.Agent("a", tcp_window_bytes=1024)


def test_the_network_lists_every_interface_and_the_data_nics_among_them():
    net = xfer.network()
    lo = [i for i in net["interfaces"] if i["kind"] == "loopback"]
    assert lo and "127.0.0.1" in lo[0]["addrs"], net
    names = [i["name"] for i in net["interfaces"]]
    assert set(net["nics"]) <= set(names) and lo[0]["name"] not in net["nics"], net
    # A host with no TPU function takes 2 to 4 streams a peer, one with one takes 32 to 128.
    assert 2 <= net["tcp_streams"] <= 128
    assert xfer.Agent("a", tcp_streams=4).stats()["tcp_streams"] == 4


def test_an_agent_pulls_from_4_peers_at_once_or_from_enough_to_carry_32_streams():
    a = xfer.Agent("a", tcp_streams=4)
    assert a.stats()["tcp_sources"] == 8
    assert xfer.Agent("b", tcp_streams=128).stats()["tcp_sources"] == 4
    # A count forced for a measurement, and the derived one again.
    a._force_tcp_sources(2)
    assert a.stats()["tcp_sources"] == 2
    a._force_tcp_sources(None)
    assert a.stats()["tcp_sources"] == 8
    with pytest.raises(ValueError, match="one peer"):
        a._force_tcp_sources(0)


def test_workers_take_a_core_each_and_the_free_cpus_are_the_allowed_ones_of_no_worker():
    mine = sorted(os.sched_getaffinity(0))
    try:
        # Allowed every other CPU: the workers and the free CPUs keep to those.
        for allowed in (mine, mine[::2]):
            os.sched_setaffinity(0, allowed)
            workers = xfer.worker_cpus(threads_per_node=2)
            free = xfer.worker_free_cpus(threads_per_node=2)
            pinned = {c for node in workers.values() for w in node for c in w}
            assert pinned | set(free) == set(allowed) and not pinned & set(free), (workers, free)
            for node in workers.values():
                # A core each, or all the node's CPUs each where it has fewer cores than workers.
                a, b = (set(w) for w in node)
                assert a == b or not a & b, node
            by_node = [c for n in workers for c in xfer.worker_free_cpus(n, threads_per_node=2)]
            assert sorted(by_node) == free
    finally:
        os.sched_setaffinity(0, mine)


def test_grants_of_this_process_are_read_once_and_revoked():
    a, b = xfer.Agent("a"), xfer.Agent("b")
    want = _pattern(8192, 2)
    # A grant lives no longer than its region.
    src = a.register_host(want.copy())
    grant = a.expose(src.descs(), uses=1)
    peer = b.load_remote(a.local_meta())
    got = np.zeros(8192, np.uint8)
    req = b.request(xfer.Remote(peer, grant), b.register_host(got).descs())
    req.post().wait()
    assert np.array_equal(got, want)
    with pytest.raises(xfer.Revoked):
        req.post().wait()
    other = a.expose(src.descs())
    assert a.revoke(other) and not a.revoke(other)
    gone = a.expose(a.register_host(want.copy()).descs())
    with pytest.raises(xfer.Revoked):
        b.request(xfer.Remote(peer, gone), b.register_host(got).descs()).post().wait()


_STUCK = r"""
import numpy as np
import tpu_xfer as xfer


# A backend whose close() leaves a thread of its running.
class Stuck:

    name = "stuck"
    pairs = (("host", "host"),)

    def register(self, info):
        pass

    def deregister(self, info):
        print("TPU_XFER_TEST_DEREGISTERED", info["id"], flush=True)

    def post(self, batch, completion):
        for src, dst in batch.moves:
            xfer.host_array(dst)[:] = xfer.host_array(src)
            completion.landed(dst.nbytes)
        completion.done()

    def close(self):
        print("TPU_XFER_TEST_CLOSED", flush=True)
        return False


agent = xfer.Agent("a")
agent.add_backend(Stuck())
src = agent.register_host(np.ones(4096, np.uint8))
got = np.zeros(4096, np.uint8)
dst = agent.register_host(got)
agent.request(src.descs(), dst.descs(), verify="none").post().wait()
assert got.all()
"""


def test_a_backend_whose_close_leaves_a_thread_running_keeps_its_regions_registered_at_exit():
    got = subprocess.run([sys.executable, "-c", _STUCK], check=False, capture_output=True,
                         text=True, timeout=120, env=os.environ.copy())  # fmt: skip
    assert got.returncode == 0, (got.returncode, got.stderr[-4000:])
    lines = got.stdout.splitlines()
    assert "TPU_XFER_TEST_CLOSED" in lines, got.stdout
    # Told of none of its regions, all held to the exit, as gone: its thread may still touch
    # their memory.
    assert not any(x.startswith("TPU_XFER_TEST_DEREGISTERED") for x in lines), got.stdout
    assert "close() left threads running at exit" in got.stderr, got.stderr


_WORKERS = """
import os

os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])
import tpu_xfer
from tpu_xfer import _native

tpu_xfer.Agent("a")
print(_native._runtime_workers(), tpu_xfer.network()["runtime_workers"])
"""


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 8, reason="needs 8 CPUs to pin to")
def test_the_modules_runtime_starts_with_the_workers_its_hosts_cpus_allow():
    # On 8 CPUs, all of them: fewer than the 16 a host keeps at least.
    got = subprocess.run([sys.executable, "-c", _WORKERS], check=False, capture_output=True,
                         text=True, timeout=120, env=os.environ.copy())  # fmt: skip
    assert got.returncode == 0, (got.returncode, got.stderr[-4000:])
    assert got.stdout.split() == ["8", "8"], got.stdout


_GIVEN_WORKERS = """
import tpu_xfer
from tpu_xfer import _native

tpu_xfer.Agent("a", runtime_workers=5)
tpu_xfer.Agent("b")
tpu_xfer.Agent("c", runtime_workers=5)
print(_native._runtime_workers())
try:
    tpu_xfer.Agent("d", runtime_workers=6)
except tpu_xfer.Invalid as e:
    print(e)
"""


def test_an_agents_runtime_workers_start_the_runtime_with_them_and_other_counts_are_refused():
    got = subprocess.run([sys.executable, "-c", _GIVEN_WORKERS], check=False,
                         capture_output=True, text=True, timeout=120, env=os.environ.copy())  # fmt: skip
    assert got.returncode == 0, (got.returncode, got.stderr[-4000:])
    assert got.stdout.splitlines() == [
        "5",
        "runtime_workers=6: the process's runtime has started with 5 workers",
    ], got.stdout
    with pytest.raises(xfer.Invalid, match="a runtime of 0 workers"):
        xfer.Agent("a", runtime_workers=0)


class _Copier:
    """A backend of host memory written in Python: copies each move with numpy, sums each as it
    goes, and records what it is told and on which thread, or holds a batch until it is
    cancelled."""

    name = "py-copier"
    pairs = (("host", "host"),)

    def __init__(self):
        self.told, self.threads, self.cancelled = [], set(), []
        self.hold = self.fail = False
        self._held = {}

    def register(self, info):
        self.told.append(("register", info["id"], info["kind"]))

    def deregister(self, info):
        self.told.append(("deregister", info["id"], info["kind"]))

    def post(self, batch, completion):
        self.threads.add(threading.current_thread().name)
        if self.fail:
            raise RuntimeError("planted post failure")
        if self.hold:
            self._held[batch.id] = completion
            return
        for i, (src, dst) in enumerate(batch.moves):
            xfer.host_array(dst)[:] = xfer.host_array(src)
            completion.summed(i, google_crc32c.value(xfer.host_array(dst).tobytes()))
            completion.landed(dst.nbytes)
        completion.done()

    def cancel(self, batch_id):
        self.cancelled.append(batch_id)
        self._held.pop(batch_id).done(cancelled=True)


def test_a_backend_written_in_python_moves_its_pairs_on_its_own_thread():
    agent = xfer.Agent("a")
    before = agent.register_host(np.zeros(16, np.uint8))
    copier = _Copier()
    agent.add_backend(copier)
    want = _pattern(1 << 20, 3)
    src = agent.register_host(want.copy())
    got = np.zeros(1 << 20, np.uint8)
    dst = agent.register_host(got)
    descs = _summed(src.descs(chunk_bytes=1 << 18), want, 1 << 18)
    req = agent.request(descs, dst.descs(chunk_bytes=1 << 18))
    req.post().wait()
    assert np.array_equal(got, want)
    assert copier.threads == {"tpu-xfer-py-copier"}
    # A post that raises fails its request; a batch held past its deadline is cancelled.
    copier.fail = True
    with pytest.raises(xfer.BackendError, match="planted post failure"):
        req.post().wait()
    copier.fail, copier.hold = False, True
    late = agent.request(src.descs(), dst.descs(), deadline_s=0.2)
    with pytest.raises(xfer.DeadlineExceeded):
        late.post().wait()
    assert len(copier.cancelled) == 1
    # It was told of every host region, the one made before it too, and again of each once its
    # memory went.
    ids = [before.id, src.id, dst.id]
    assert copier.told[:3] == [("register", i, "host") for i in ids]
    del before, src, dst, req, late, descs
    deadline = time.monotonic() + 30
    while len(copier.told) < 6:
        assert time.monotonic() < deadline, copier.told
        time.sleep(0.01)
    assert sorted(copier.told[3:]) == [("deregister", i, "host") for i in ids]


def _over_tcp(agent: xfer.Agent, of: xfer.Agent) -> xfer.Peer:
    """`agent`'s peer `of`, as one of another process, which it reads over tcp."""
    meta = json.loads(of.local_meta())
    meta["process"] ^= 1
    return agent.load_remote(json.dumps(meta).encode())


def _landing(posted: xfer.Posted, n: int):
    """Returns once `posted` has landed `n` descriptors, or has ended."""
    deadline = time.monotonic() + 30
    while (st := posted.status())["state"] == "in_progress" and st["descs_done"] < n:
        assert time.monotonic() < deadline, st
        time.sleep(0.005)


def test_a_grant_bound_as_each_descriptor_lands_is_read_over_tcp_through_one_reused_slot():
    src, dst = xfer.Agent("src", listen="127.0.0.1:0"), xfer.Agent("dst", listen="127.0.0.1:0")
    k = 1 << 16
    want = _pattern(3 * k, 4)
    grant = src.expose_pending([(k, c) for c in _crcs(want, k)])
    assert grant.nbytes == 3 * k
    held = np.zeros(k, np.uint8)
    slot = src.register_host(held)
    got = np.zeros(3 * k, np.uint8)
    into = dst.register_host(got).descs()
    posted = dst.request(xfer.Remote(_over_tcp(dst, src), grant), into).post()
    for i in range(3):
        held[:] = want[i * k : (i + 1) * k]
        src.land(grant, i, slot.desc(0, k))
        _landing(posted, i + 1)
        # Read and taken back, the slot is the source's again.
        src.withdraw(grant, [i])
    assert posted.wait(timeout_s=30)["bytes"] == 3 * k
    assert np.array_equal(got, want)


def test_a_withdrawn_descriptor_is_read_from_where_it_is_armed_next():
    src, dst = xfer.Agent("src", listen="127.0.0.1:0"), xfer.Agent("dst", listen="127.0.0.1:0")
    k = 1 << 16
    want = _pattern(k, 5)
    peer = _over_tcp(dst, src)
    got = np.zeros(k, np.uint8)
    into = dst.register_host(got).descs()
    # Landed at memory of other bytes and taken back before any read, then landed elsewhere.
    grant = src.expose_pending([(k,)], deadline_s=30, uses=1)
    stale, fresh = src.register_host(_pattern(k, 6)), src.register_host(want.copy())
    src.land(grant, 0, stale.desc(0, k))
    src.withdraw(grant, [0])
    src.land(grant, 0, fresh.desc(0, k))
    with pytest.raises(xfer.Invalid, match="is armed"):
        src.land(grant, 0, fresh.desc(0, k))
    with pytest.raises(xfer.Invalid, match="none to mark landed"):
        src.landed(grant, [0])
    dst.request(xfer.Remote(peer, grant), into).post().wait(timeout_s=30)
    assert np.array_equal(got, want)
    # A descriptor of a pending grant withdrawn is waited for until marked landed again.
    got[:] = 0
    data = np.zeros(k, np.uint8)
    region = src.register_host(data)
    marked = src.expose(region.descs(), pending=True)
    src.landed(marked, [0])
    src.withdraw(marked, [0])
    posted = dst.request(xfer.Remote(peer, marked), into).post()
    time.sleep(0.05)
    assert posted.status()["state"] == "in_progress"
    data[:] = want
    src.landed(marked, [0])
    posted.wait(timeout_s=30)
    assert np.array_equal(got, want)
    with pytest.raises(xfer.Invalid, match="not a grant whose memory each land binds"):
        src.land(marked, 0, fresh.desc(0, k))


def test_an_agent_without_chunk_crc_takes_no_crc_of_a_tcp_read_and_checks_none():
    k = 1 << 20
    want = _pattern(k, 7)
    src = xfer.Agent("src", listen="127.0.0.1:0")
    region = src.register_host(want.copy())
    # The grant's CRC-32C is not its bytes'.
    (desc,) = descs_of(region.descs())
    wrong = xfer.DescList([desc.with_sum(crc32c=_crcs(want, k)[0] ^ 1)])
    for chunk_crc in (True, False):
        dst = xfer.Agent("dst", listen="127.0.0.1:0", chunk_crc=chunk_crc)
        got = np.zeros(k, np.uint8)
        read = xfer.Remote(_over_tcp(dst, src), src.expose(wrong))
        posted = dst.request(read, dst.register_host(got).descs()).post()
        if chunk_crc:
            with pytest.raises(xfer.IntegrityError, match="descriptor 0"):
                posted.wait(timeout_s=30)
            assert dst.stats()["crc_s"] > 0
        else:
            posted.wait(timeout_s=30)
            assert dst.stats()["crc_s"] == 0
        assert np.array_equal(got, want)


def test_a_read_of_copies_reads_each_descriptor_from_a_source_and_reports_each_source():
    a, b = xfer.Agent("a", listen="127.0.0.1:0"), xfer.Agent("b", listen="127.0.0.1:0")
    dst = xfer.Agent("dst", listen="127.0.0.1:0")
    n, k = 8, 1 << 16
    want = _pattern(n * k, 7)
    crcs = _crcs(want, k)
    ga, gb = a.expose_pending([(k, c) for c in crcs]), b.expose_pending([(k, c) for c in crcs])
    bad = want.copy()
    bad[0] ^= 1
    ra, rb = a.register_host(want.copy()), b.register_host(bad)
    # Descriptor 0 is armed at `b` alone, corrupt there; the others at `a`, but for the last,
    # which the destination has.
    for i in range(1, n - 1):
        a.land(ga, i, ra.desc(i * k, k))
    b.land(gb, 0, rb.desc(0, k))
    got = np.zeros(n * k, np.uint8)
    into = dst.register_host(got).descs(chunk_bytes=k)
    copies = xfer.Copies([(_over_tcp(dst, a), ga), (_over_tcp(dst, b), gb)])
    posted = dst.request(copies, into, have=[n - 1], source_stall_s=30).post()
    deadline = time.monotonic() + 30
    while not posted.copies()["corrupt"]:
        assert time.monotonic() < deadline, posted.copies()
        time.sleep(0.005)
    a.land(ga, 0, ra.desc(0, k))
    report = posted.wait(timeout_s=30)
    assert np.array_equal(got[: (n - 1) * k], want[: (n - 1) * k])
    assert not got[(n - 1) * k :].any()
    corrupt = {"source": "b", "desc": 0, "expected": crcs[0], "got": _crcs(bad, k)[0]}
    assert report["corrupt"] == [corrupt]
    assert report["sources"] == [
        {"peer": "a", "descs": n - 1, "bytes": (n - 1) * k, "failed": None},
        {"peer": "b", "descs": 0, "bytes": 0, "failed": "corrupt descriptor 0"},
    ]
    assert posted.copies() == {
        "landed": [True] * n,
        "from": [0] * (n - 1) + [None],
        "armed_sums": [crcs[i] for i in range(n - 1)] + [None],
        "landed_crcs": [crcs[i] for i in range(n - 1)] + [None],
        "sources": report["sources"],
        "corrupt": report["corrupt"],
    }
    for i in range(n - 1):
        a.withdraw(ga, [i])
    # A request of no copies has no such state.
    plain = dst.request(dst.register_host(want.copy()).descs(), into).post()
    plain.wait(timeout_s=30)
    assert plain.copies() is None


def test_a_read_of_copies_takes_copies_striped_across_peers_beside_copies_of_one_part():
    a1, a2, b = (xfer.Agent(name, listen="127.0.0.1:0") for name in ("a1", "a2", "b"))
    dst = xfer.Agent("dst", listen="127.0.0.1:0")
    n, k = 8, 1 << 16
    want = _pattern(n * k, 8)
    # The first copy is striped: `a1` holds descriptors 0..3 and `a2` the rest; `b` holds all.
    regions = [
        (agent, agent.register_host(want[at * k : to * k].copy()), at, to)
        for agent, at, to in ((a1, 0, 3), (a2, 3, n), (b, 0, n))
    ]
    grants = [
        agent.expose(_summed(r.descs(chunk_bytes=k), want[at * k : to * k], k))
        for agent, r, at, to in regions
    ]
    got = np.zeros(n * k, np.uint8)
    into = dst.register_host(got).descs(chunk_bytes=k)
    striped = [(_over_tcp(dst, a1), grants[0]), (_over_tcp(dst, a2), grants[1])]
    copies = xfer.Copies([striped, (_over_tcp(dst, b), grants[2])])
    report = dst.request(copies, into).post().wait(timeout_s=30)
    assert np.array_equal(got, want)
    assert [s["peer"] for s in report["sources"]] == ["a1", "b"]
    assert sum(s["descs"] for s in report["sources"]) == n
    assert all(s["failed"] is None for s in report["sources"])
    assert report["corrupt"] == []


def test_a_pending_grant_armed_with_sums_is_read_checked_against_them():
    src, dst = xfer.Agent("src", listen="127.0.0.1:0"), xfer.Agent("dst", listen="127.0.0.1:0")
    k = 1 << 16
    want = _pattern(2 * k, 9)
    crcs = _crcs(want, k)
    region = src.register_host(want.copy())
    got = np.zeros(2 * k, np.uint8)
    into = dst.register_host(got).descs(chunk_bytes=k)
    peer = _over_tcp(dst, src)
    # Exposed without sums, each descriptor armed with its own.
    grant = src.expose_pending([(k,), (k,)])
    src.land(grant, 0, region.desc(0, k), sum=crcs[0])
    src.land(grant, 1, region.desc(k, k), sum=crcs[1])
    dst.request(xfer.Remote(peer, grant), into).post().wait(timeout_s=30)
    assert np.array_equal(got, want)
    marked = src.expose(region.descs(chunk_bytes=k), pending=True)
    src.landed(marked, [0, 1], sums=[crcs[0], crcs[1] ^ 1])
    with pytest.raises(xfer.IntegrityError, match="descriptor 1"):
        dst.request(xfer.Remote(peer, marked), into).post().wait(timeout_s=30)
    with pytest.raises(xfer.Invalid, match="is armed with"):
        src.landed(marked, [0], sums=[(1, 2)])


def test_a_report_gives_each_backend_its_batches_bytes_and_seconds():
    agent = xfer.Agent("a", threads_per_node=2)
    n = 4 << 20
    src = agent.register_host(_pattern(n, 3))
    dst = agent.register_host(np.zeros(n, np.uint8))
    report = agent.request(src.descs(chunk_bytes=1 << 20), dst.descs()).post().wait()
    assert [(h["backend"], h["batches"], h["bytes"]) for h in report["hops"]] == [("memcpy", 1, n)]
    assert report["hops"][0]["seconds"] > 0 and report["ring_wait_s"] == 0


def test_the_raw_chunk_transport_lends_a_buffer_to_its_pulls_alone():
    server = xfer._native._ChunkServer("127.0.0.1:0")
    client = xfer._native._ChunkClient(4)
    client.connect(server.address)
    want = _pattern((3 << 20) + 5, 4)
    token = os.urandom(16)
    server.arm(7, token, want, 30.0, uses=2)
    for _ in range(2):
        got = np.zeros(want.size, np.uint8)
        client.pull_into(server.address, 7, token, got, 30.0)
        assert np.array_equal(got, want)
    # Its uses are spent, and a pull of another token is refused.
    with pytest.raises(xfer.Revoked):
        client.pull_into(server.address, 7, token, np.zeros(want.size, np.uint8), 5.0)
    server.arm(8, token, want, 30.0)
    with pytest.raises(xfer.Revoked):
        client.pull_into(server.address, 8, os.urandom(16), np.zeros(want.size, np.uint8), 5.0)


def test_ranged_gets_read_an_object_into_a_buffer_without_an_agent(tmp_path):
    want = _pattern((5 << 20) + 3, 5)
    (tmp_path / "o.bin").write_bytes(want.tobytes())
    got = np.zeros(want.size, np.uint8)
    seconds = xfer._native._get_ranges(str(tmp_path / "o.bin"), got, 1 << 20, 3)
    assert seconds > 0 and np.array_equal(got, want)
    # Through a store made for the call alone, the same bytes.
    again = np.zeros(want.size, np.uint8)
    xfer._native._get_ranges(str(tmp_path / "o.bin"), again, 1 << 20, 3, fresh=True)
    assert np.array_equal(again, want)
    # The first bytes alone, as many as the buffer holds.
    head = np.zeros(4096, np.uint8)
    xfer._native._get_ranges(str(tmp_path / "o.bin"), head, 1000, 2)
    assert np.array_equal(head, want[:4096])
    with pytest.raises(xfer.IoError):
        xfer._native._get_ranges(str(tmp_path / "missing"), head, 1000, 2)


def test_an_object_is_written_from_a_buffer_without_an_agent(tmp_path):
    # More than a part of a multipart upload.
    want = _pattern((65 << 20) + 3, 6)
    seconds = xfer._native._put_object(str(tmp_path / "o.bin"), want)
    assert seconds > 0 and np.array_equal(np.fromfile(tmp_path / "o.bin", np.uint8), want)
    with pytest.raises(xfer.Invalid, match="names no object"):
        xfer._native._put_object("gs://bucket", want)


def _watched_read(n: int, k: int, seed: int, have=None):
    """A read of copies from one pending source over tcp, none of its descriptors marked landed,
    with its watch: `(src, grant, posted, watch, want, got, kept)`, `kept` what the read needs
    kept alive. The destination holds descriptors `have` from the start."""
    src, dst = xfer.Agent("src", listen="127.0.0.1:0"), xfer.Agent("dst", listen="127.0.0.1:0")
    want = _pattern(n * k, seed)
    region = src.register_host(want.copy())
    grant = src.expose(_summed(region.descs(chunk_bytes=k), want, k), pending=True)
    got = np.zeros(n * k, np.uint8)
    for i in have or []:
        got[i * k : (i + 1) * k] = want[i * k : (i + 1) * k]
    into = dst.register_host(got).descs(chunk_bytes=k)
    copies = xfer.Copies([(_over_tcp(dst, src), grant)])
    posted = dst.request(copies, into, have=have).post()
    watch = posted.copies_watch()
    return src, grant, posted, watch, want, got, (region, dst)


def test_a_copies_watchs_changes_give_each_landed_descriptor_once_with_its_source_sum_and_crc():
    """`CopiesWatch.changes()` gives each descriptor landed since its last call once, in
    descriptor order, with the source it landed from, the sum that source armed it with and its
    CRC-32C as landed, each as the full state gives them; the first call gives those held from the
    start too. Its sources are the state's, and the watch's next `changed` waits for a change
    after it, as after `state`."""
    n, k, have = 6, 1 << 16, [1]
    src, grant, posted, watch, want, got, _keep = _watched_read(n, k, 12, have)
    first = watch.changes()
    assert [e[0] for e in first["landed"]] == have, first
    assert first["corrupt"] == [], first
    reported = list(first["landed"])
    for batch in ([0, 3], [2], [4, 5]):
        src.landed(grant, batch)
        while not set(batch) <= {e[0] for e in reported}:
            assert watch.changed(timeout_s=30) is True
            new = watch.changes()["landed"]
            assert [e[0] for e in new] == sorted(e[0] for e in new), new
            reported += new
    posted.wait(timeout_s=30)
    assert np.array_equal(got, want)
    assert sorted(e[0] for e in reported) == list(range(n)), reported
    st = watch.state()
    for i, frm, armed, crc in reported:
        assert (frm, armed, crc) == (st["from"][i], st["armed_sums"][i], st["landed_crcs"][i]), i
    assert watch.changes() == {"landed": [], "sources": st["sources"], "corrupt": []}
    while (changed := watch.changed(timeout_s=30)) is True:
        watch.changes()
    assert changed is False


def test_a_copies_watch_wakes_within_a_few_ms_of_each_descriptor_landing():
    n, k = 8, 1 << 16
    src, grant, posted, watch, want, got, _keep = _watched_read(n, k, 10)
    waits = []
    for i in range(n):
        watch.state()
        t0 = time.perf_counter()
        src.landed(grant, [i])
        while not watch.state()["landed"][i]:
            assert watch.changed(timeout_s=30) is True
        waits.append(time.perf_counter() - t0)
    posted.wait(timeout_s=30)
    assert np.array_equal(got, want)
    print("landed() to changed(), ms:", [round(w * 1e3, 2) for w in waits])
    assert sorted(waits)[n // 2] < 0.020, waits


def test_a_copies_watch_times_out_with_none_and_ends_with_false():
    n, k = 2, 1 << 16
    src, grant, posted, watch, want, got, _keep = _watched_read(n, k, 11)
    watch.state()
    t0 = time.monotonic()
    assert watch.changed(timeout_s=0.05) is None
    assert time.monotonic() - t0 >= 0.05
    src.landed(grant, list(range(n)))
    posted.wait(timeout_s=30)
    while (changed := watch.changed(timeout_s=30)) is True:
        pass
    assert changed is False
    assert watch.state()["landed"] == [True] * n
    assert np.array_equal(got, want)
    # A request of no copies has no watch.
    into = src.register_host(np.zeros(n * k, np.uint8))
    plain = src.request(src.register_host(want.copy()).descs(), into.descs()).post()
    assert plain.copies_watch() is None
    plain.wait(timeout_s=30)


def test_a_read_of_copies_fails_a_source_its_caller_fails_and_reads_the_rest_from_the_others():
    """A source the caller fails (`Posted.fail_source`), here one that has armed nothing, is
    failed at once with the caller's reason, and the read lands every descriptor from the other;
    a source the read does not have, or a request of no copies, is refused."""
    a, b = xfer.Agent("a", listen="127.0.0.1:0"), xfer.Agent("b", listen="127.0.0.1:0")
    dst = xfer.Agent("dst", listen="127.0.0.1:0")
    n, k = 4, 1 << 16
    want = _pattern(n * k, 12)
    crcs = _crcs(want, k)
    ga, gb = a.expose_pending([(k, c) for c in crcs]), b.expose_pending([(k, c) for c in crcs])
    rb = b.register_host(want.copy())
    got = np.zeros(n * k, np.uint8)
    into = dst.register_host(got).descs(chunk_bytes=k)
    copies = xfer.Copies([(_over_tcp(dst, a), ga), (_over_tcp(dst, b), gb)])
    posted = dst.request(copies, into, source_stall_s=30).post()
    with pytest.raises(xfer.Invalid, match="source 2 of a read of 2 copies"):
        posted.fail_source(2, "no such source")
    posted.fail_source(0, "its process died")
    deadline = time.monotonic() + 30
    while posted.copies()["sources"][0]["failed"] is None:
        assert time.monotonic() < deadline, posted.copies()
        time.sleep(0.005)
    for i in range(n):
        b.land(gb, i, rb.desc(i * k, k))
    report = posted.wait(timeout_s=30)
    assert np.array_equal(got, want)
    assert report["sources"] == [
        {"peer": "a", "descs": 0, "bytes": 0, "failed": "its process died"},
        {"peer": "b", "descs": n, "bytes": n * k, "failed": None},
    ]
    plain = dst.request(dst.register_host(want.copy()).descs(), into).post()
    plain.wait(timeout_s=30)
    with pytest.raises(xfer.Invalid, match="a source is failed in a read of copies"):
        plain.fail_source(0, "not a read of copies")


def test_a_device_buffers_array_is_read_while_its_replacement_lets_the_replaced_one_go():
    """One thread reads a DeviceBuffer's array while another replaces it and the release of the
    object it replaces runs Python code, which lets the GIL go: the read gets the new array."""
    releasing, read = threading.Event(), []

    class Replaced:
        def __del__(self):
            releasing.set()
            time.sleep(0.5)

    buf = xfer.DeviceBuffer(Replaced())

    def reader():
        releasing.wait(10)
        read.append(buf.array)

    t = threading.Thread(target=reader)
    t.start()
    buf.array = "new"
    t.join(10)
    assert read == ["new"]
