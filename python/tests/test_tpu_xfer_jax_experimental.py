"""The experimental `jax_transfer` backend (`tpu_xfer_jax.experimental.JaxTransferBackend`) between
two processes on CPU devices: a source process's device regions, lent through its backend, read
into this process's device regions in one batch, whole arrays of any shape and parts of a region
of words, each checked against the source's checksum and the descriptors' own device sums; a
lend whose bits land with another checksum failing the read with an IntegrityError; an arm past
its deadline swept, and a pull whose arm never comes failing at its deadline, its connection
poisoned and no other batch's; a cancel; a withdrawn descriptor not lent again while its arm
lasts; reads in flight at once into parts of one region while the arrays it lets go free the GIL;
the jax and jaxlib versions the module imports with; and the backend loaded only where a caller
imports and adds it."""

import importlib.metadata
import json
import os
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tpu_xfer as xfer
import tpu_xfer_jax as xjax
from jax.sharding import SingleDeviceSharding
from tpu_xfer_jax import experimental

HERE = Path(__file__).resolve().parent
# Small server settings, so that its host memory (2 x copies x bytes) stays small, and a lend of
# words is pulled in several transfers.
SERVER = {"transports": 2, "parallel_copies": 4, "transfer_bytes": 256 << 10}
# The arrays lent whole, and the region of words lent in parts: (shape, dtype) each.
ARRAYS = [((64, 48), "float32"), ((32, 256), "bfloat16")]
WORDS = 1 << 20
PARTS = 4

# The source process: an agent with the backend, which lends what the test asks for over stdin, a
# JSON op a line, and answers on stdout.
_SOURCE = r"""
import json, sys
import jax
import tpu_xfer as xfer
from tpu_xfer_jax import experimental

sys.path.insert(0, HERE)
import test_tpu_xfer_jax_experimental as t

agent = xfer.Agent("jax-transfer-src")
backend = experimental.JaxTransferBackend(jax.devices()[0].client, "127.0.0.1", **t.SERVER)
agent.add_backend(backend)
right = experimental.checksum
lent = {}
print(json.dumps({"meta": agent.local_meta().hex(), "address": backend.address}), flush=True)
for line in sys.stdin:
    m = json.loads(line)
    if m["op"] == "lend":
        arrays = [jax.device_put(x, jax.devices()[0]) for x in t.host_arrays(m["specs"], m["seed"])]
        regions = [r for x in arrays for r in agent.register_device(x, backend=backend.name)]
        descs = [d for r in regions for d in r.descs(chunk_bytes=r.nbytes // m["parts"])]
        grant = agent.expose_pending([(d.nbytes,) for d in descs], deadline_s=m["deadline_s"],
                                     via=backend.name)
        lent[m["id"]] = (grant, descs, regions)
        reply = {"grant": grant.to_bytes().hex()}
    if m["op"] in ("lend", "land"):
        grant, descs, _ = lent[m["id"]]
        for i in m["land"]:
            # A lend's checksum is taken as it is armed, here and now.
            experimental.checksum = t.wrong if i in m.get("bad", ()) else right
            agent.land(grant, i, descs[i])
        experimental.checksum = right
        reply = reply if m["op"] == "lend" else {"landed": m["land"]}
    if m["op"] == "armed":
        reply = {"armed": backend.armed(), "sweeps": backend.sweeps}
    print(json.dumps(reply), flush=True)
"""


def host_arrays(specs: list, seed: int) -> list[np.ndarray]:
    """An array of each `(shape, dtype)` of `specs`, of `seed`'s bits."""
    rng = np.random.default_rng(seed)
    out = []
    for shape, dtype in specs:
        if dtype == "uint32":
            out.append(rng.integers(0, 2**32, shape, dtype=np.uint32))
        else:
            out.append(rng.standard_normal(shape).astype(jnp.dtype(dtype)))
    return out


def wrong(x, starts=None):
    """A checksum other than `x`'s."""
    return xjax.checksum(x, starts) ^ np.uint32(1)


def _lanes(x: np.ndarray, starts=None) -> tuple:
    return tuple(int(v) for v in xjax.checksum_host(x, starts))


@pytest.fixture(scope="module")
def source():
    """The source process, its agent's metadata and its backend's address, and its ops."""
    code = f"HERE = {str(HERE)!r}\n" + _SOURCE
    env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
    env |= {"JAX_PLATFORMS": "cpu"}
    proc = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True, env=env)  # fmt: skip
    hello = json.loads(proc.stdout.readline())

    def call(**m) -> dict:
        proc.stdin.write(json.dumps(m) + "\n")
        proc.stdin.flush()
        return json.loads(proc.stdout.readline())

    yield hello, call
    proc.stdin.close()
    proc.wait(60)


@pytest.fixture(scope="module")
def reader(source):
    """This process's agent with the backend, and the source's agent as its peer."""
    agent = xfer.Agent("jax-transfer-dst")
    backend = experimental.JaxTransferBackend(jax.devices()[0].client, "127.0.0.1", **SERVER)
    agent.add_backend(backend)
    return agent, backend, agent.load_remote(bytes.fromhex(source[0]["meta"]))


def _lend(call, name: str, specs: list, seed: int, parts: int = 1, land=None,
          deadline_s: float = 600.0, bad=()) -> xfer.Grant:  # fmt: skip
    """A grant of the source's arrays of `specs` and `seed`, each in `parts` descriptors, the
    descriptors of `land` (all by default) landed, those of `bad` with a checksum not theirs. Its
    arms outlast the module's tests unless `deadline_s` says otherwise."""
    n = len(specs) * parts
    got = call(op="lend", id=name, specs=specs, seed=seed, parts=parts, deadline_s=deadline_s,
               land=list(range(n)) if land is None else land, bad=list(bad))  # fmt: skip
    return xfer.Grant.from_bytes(bytes.fromhex(got["grant"]))


def _structs(agent, specs: list, device) -> list:
    """A region bound to the backend of a struct of each of `specs` on `device`."""
    on = SingleDeviceSharding(device)
    return [r for shape, dtype in specs
            for r in agent.register_device(jax.ShapeDtypeStruct(shape, jnp.dtype(dtype), sharding=on),
                                           backend="jax_transfer")]  # fmt: skip


def _read(agent, peer, grant, into, deadline_s: float = 60.0) -> dict:
    return agent.request(xfer.Remote(peer, grant), into, deadline_s=deadline_s).post().wait(90)


def test_a_peers_arrays_land_whole_through_the_backend_in_one_batch_checked_by_their_sums(
    source, reader
):
    agent, _, peer = reader
    _, call = source
    want = host_arrays(ARRAYS, 1)
    device = jax.devices()[1]
    landing = _structs(agent, ARRAYS, device)
    # Each destination with the device checksum of the array it lands, which the agent checks
    # against the backend's of the landed array.
    into = xfer.DescList([r.desc(0, r.nbytes, device_sum=_lanes(w))
                          for r, w in zip(landing, want, strict=True)])  # fmt: skip
    report = _read(agent, peer, _lend(call, "whole", ARRAYS, 1), into)
    assert [h["backend"] for h in report["hops"]] == ["jax_transfer"]
    assert report["bytes"] == sum(w.nbytes for w in want)
    for r, w in zip(landing, want, strict=True):
        x = r.owner.array
        assert x.devices() == {device} and (x.shape, x.dtype) == (w.shape, w.dtype)
        assert np.asarray(x).tobytes() == w.tobytes()
    # A destination's device sum other than the landed bytes' fails the read.
    landing = _structs(agent, ARRAYS, device)
    into = xfer.DescList([landing[0].desc(0, landing[0].nbytes),
                          landing[1].desc(0, landing[1].nbytes, device_sum=(1, 2))])  # fmt: skip
    with pytest.raises(xfer.IntegrityError, match="descriptor 1"):
        _read(agent, peer, _lend(call, "whole-bad-sum", ARRAYS, 1), into)


def test_parts_of_a_peers_words_land_in_part_of_a_region_written_in_place(source, reader):
    agent, _, peer = reader
    _, call = source
    (want,) = host_arrays([((WORDS,), "uint32")], 2)
    device = jax.devices()[2]
    (region,) = agent.register_device(jax.device_put(np.zeros(2 * WORDS, np.uint32), device),
                                      backend="jax_transfer")  # fmt: skip
    # The source's four parts land in the region's second half, two in each destination
    # descriptor, whose device sum is of its words at their word index in the region.
    half = WORDS // 2
    into = xfer.DescList([
        region.desc(4 * (WORDS + k * half), 4 * half,
                    device_sum=_lanes(want[k * half : (k + 1) * half], (WORDS + k * half,)))
        for k in range(2)
    ])  # fmt: skip
    grant = _lend(call, "words", [((WORDS,), "uint32")], 2, parts=PARTS)
    report = _read(agent, peer, grant, into)
    assert [h["backend"] for h in report["hops"]] == ["jax_transfer"]
    got = np.asarray(region.owner.array)
    assert region.owner.array.devices() == {device}
    np.testing.assert_array_equal(got[:WORDS], 0)
    np.testing.assert_array_equal(got[WORDS:], want)


def test_a_lend_whose_bits_land_with_another_checksum_fails_the_read_as_an_integrity_error(
    source, reader
):
    agent, _, peer = reader
    _, call = source
    want = host_arrays(ARRAYS, 3)
    landing = _structs(agent, ARRAYS, jax.devices()[3])
    into = xfer.DescList([r.desc(0, r.nbytes) for r in landing])
    # The source's second descriptor is armed with a checksum its bits do not have.
    grant = _lend(call, "corrupt", ARRAYS, 3, bad=[1])
    with pytest.raises(xfer.IntegrityError, match="descriptor 1") as e:
        _read(agent, peer, grant, into)
    assert e.value.desc == 1
    assert e.value.got == _lanes(want[1]) and e.value.expected != e.value.got
    # The corrupt bits are not put in their region, which still holds its struct.
    assert isinstance(landing[1].owner.array, jax.ShapeDtypeStruct)


def test_an_arm_past_its_deadline_is_swept_and_a_read_of_it_fails(source, reader):
    agent, _, peer = reader
    _, call = source
    swept = call(op="armed")["sweeps"]
    grant = _lend(call, "expiring", [((1024,), "uint32")], 4, deadline_s=1.0)
    # Every other arm outlasts the module's tests: the one arm dropped is this one.
    armed = call(op="armed")["armed"]
    deadline = time.monotonic() + 60
    while (got := call(op="armed"))["sweeps"] == swept or got["armed"] == armed:
        assert time.monotonic() < deadline, got
        time.sleep(0.2)
    assert got["armed"] == armed - 1, got
    (into,) = _structs(agent, [((1024,), "uint32")], jax.devices()[0])
    with pytest.raises((xfer.DeadlineExceeded, xfer.BackendError)):
        _read(agent, peer, grant, xfer.DescList([into.desc(0, into.nbytes)]), deadline_s=2.0)
    assert isinstance(into.owner.array, jax.ShapeDtypeStruct)


def test_a_pull_whose_arm_never_comes_fails_at_its_deadline_and_poisons_its_connection(
    source, reader, capfd
):
    agent, backend, peer = reader
    hello, call = source
    (into,) = _structs(agent, [((1024,), "uint32")], jax.devices()[0])
    grant = _lend(call, "never", [((1024,), "uint32")], 5, land=[])
    poisoned, t0 = backend.poisoned, time.monotonic()
    capfd.readouterr()
    with pytest.raises((xfer.DeadlineExceeded, xfer.BackendError)):
        _read(agent, peer, grant, xfer.DescList([into.desc(0, into.nbytes)]), deadline_s=1.5)
    assert time.monotonic() - t0 < 30
    assert backend.poisoned > poisoned
    logged = [json.loads(line.removeprefix("tpu_xfer_jax: a pull failed: "))
              for line in capfd.readouterr().err.splitlines()
              if line.startswith("tpu_xfer_jax: a pull failed: ")]  # fmt: skip
    assert [m["address"] for m in logged] == [hello["address"]], logged
    # A later read from the source lands.
    (want,) = host_arrays([((1024,), "uint32")], 6)
    _read(agent, peer, _lend(call, "after", [((1024,), "uint32")], 6),
          xfer.DescList([into.desc(0, into.nbytes)]))  # fmt: skip
    np.testing.assert_array_equal(np.asarray(into.owner.array), want)


def test_a_failed_pull_poisons_only_its_own_batchs_connections(source, reader):
    """Two batches pulling from one source at once: one's pull that fails poisons its own
    connection, and the other's, waiting on the same source for an arm that comes once the first
    has failed, lands."""
    agent, _, peer = reader
    _, call = source
    spec = [((4096,), "uint32")]
    (want,) = host_arrays(spec, 7)
    later = _lend(call, "later", spec, 7, land=[])
    (into,) = _structs(agent, spec, jax.devices()[1])
    waiting = agent.request(xfer.Remote(peer, later), xfer.DescList([into.desc(0, into.nbytes)]),
                            deadline_s=60).post()  # fmt: skip
    time.sleep(0.5)
    (other,) = _structs(agent, spec, jax.devices()[1])
    with pytest.raises((xfer.DeadlineExceeded, xfer.BackendError)):
        _read(agent, peer, _lend(call, "never-2", spec, 8, land=[]),
              xfer.DescList([other.desc(0, other.nbytes)]), deadline_s=1.0)  # fmt: skip
    call(op="land", id="later", land=[0])
    waiting.wait(90)
    np.testing.assert_array_equal(np.asarray(into.owner.array), want)


def test_a_cancelled_read_waiting_for_its_arm_ends_at_once(source, reader):
    agent, backend, peer = reader
    _, call = source
    spec = [((1024,), "uint32")]
    (into,) = _structs(agent, spec, jax.devices()[0])
    poisoned = backend.poisoned
    posted = agent.request(xfer.Remote(peer, _lend(call, "cancelled", spec, 9, land=[])),
                           xfer.DescList([into.desc(0, into.nbytes)]), deadline_s=120).post()  # fmt: skip
    time.sleep(0.5)
    t0 = time.monotonic()
    posted.cancel()
    with pytest.raises(xfer.Cancelled):
        posted.wait(60)
    assert time.monotonic() - t0 < 30
    assert backend.poisoned > poisoned


def test_a_withdrawn_descriptor_is_not_lent_again_while_its_arm_lasts(reader):
    agent, backend, _ = reader
    x = jax.device_put(np.arange(1024, dtype=np.uint32), jax.devices()[0])
    (region,) = agent.register_device(x, backend=backend.name)
    grant = agent.expose_pending([(region.nbytes,)], deadline_s=30, via=backend.name)
    agent.land(grant, 0, region.desc(0, region.nbytes))
    armed = backend.armed()
    agent.withdraw(grant, [0])
    # jax's transfer server takes no arm back: the arm lasts until its deadline.
    assert backend.armed() == armed
    with pytest.raises(xfer.BackendError, match="takes no arm back"):
        agent.land(grant, 0, region.desc(0, region.nbytes))


def test_the_module_refuses_a_jax_or_jaxlib_other_than_its_pins(monkeypatch):
    real = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version",
                        lambda name: "0.12.0" if name == "jaxlib" else real(name))  # fmt: skip
    with pytest.raises(ImportError, match=r"jax\.experimental\.transfer") as e:
        experimental.check_versions()
    assert f"jaxlib 0.12.0 is installed where {xjax.PINS['jaxlib']} is required" in str(e.value)
    assert "jax 0" not in str(e.value)


def test_the_backend_is_loaded_only_where_a_caller_imports_and_adds_it(source):
    code = ("import sys, tpu_xfer_jax; print(sorted(m for m in sys.modules"
            " if m in ('tpu_xfer_jax.experimental', 'jax.experimental.transfer')))")  # fmt: skip
    got = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert got.stdout.strip() == "[]"
    # An agent without the backend names no address of it and reads no lend through it.
    plain = xfer.Agent("jax-transfer-plain")
    assert "backends" not in json.loads(plain.local_meta())
    hello, call = source
    (into,) = _structs(plain, [((1024,), "uint32")], jax.devices()[0])
    grant = _lend(call, "plain", [((1024,), "uint32")], 10)
    with pytest.raises(xfer.Invalid, match="no backend jax_transfer reads a lend"):
        plain.request(xfer.Remote(plain.load_remote(bytes.fromhex(hello["meta"])), grant),
                      xfer.DescList([into.desc(0, into.nbytes)]))  # fmt: skip


def test_concurrent_reads_through_one_backend_land_each_its_own_arrays(source, reader):
    agent, _, peer = reader
    _, call = source
    spec = [((256, 64), "float32")]
    # The source answers one op at a time: the grants are made first, then read at once.
    grants = [_lend(call, f"concurrent-{k}", spec, 20 + k) for k in range(4)]
    landing = [_structs(agent, spec, jax.devices()[k])[0] for k in range(4)]
    failed = []

    def read(k):
        try:
            _read(agent, peer, grants[k], xfer.DescList([landing[k].desc(0, landing[k].nbytes)]))
        except xfer.Error as e:
            failed.append((k, e))

    threads = [threading.Thread(target=read, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert failed == []
    for k in range(4):
        np.testing.assert_array_equal(
            np.asarray(landing[k].owner.array), host_arrays(spec, 20 + k)[0]
        )


def test_reads_in_flight_at_once_into_parts_of_one_region_land_as_its_arrays_are_let_go(
    source, reader
):
    """Two reads in flight at once, each of a peer's words in parts, into halves of one region,
    each part's write replacing the region's array. The release of the region's first array, as
    the first read's first part is written, lands the second read's parts at the source and then
    lets the GIL go, as an array's release may: the second read's pulls end meanwhile and read the
    region's array."""
    agent, _, peer = reader
    _, call = source
    spec = [((WORDS,), "uint32")]
    first = _lend(call, "one-region-0", spec, 30, parts=PARTS)
    second = _lend(call, "one-region-1", spec, 31, parts=PARTS, land=[])
    zeros = jax.device_put(np.zeros(2 * WORDS, np.uint32), jax.devices()[3])
    (region,) = agent.register_device(zeros, backend="jax_transfer")
    del zeros

    def let_go() -> None:
        call(op="land", id="one-region-1", land=list(range(PARTS)))
        time.sleep(1.0)

    weakref.finalize(region.owner.array, let_go).atexit = False
    halves = [xfer.DescList([region.desc(4 * k * WORDS, 4 * WORDS)]) for k in range(2)]
    posted = [agent.request(xfer.Remote(peer, g), into, deadline_s=60).post()
              for g, into in zip((first, second), halves, strict=True)]  # fmt: skip
    for p in posted:
        p.wait(90)
    got = np.asarray(region.owner.array)
    for k in range(2):
        np.testing.assert_array_equal(
            got[k * WORDS : (k + 1) * WORDS], host_arrays(spec, 30 + k)[0]
        )


def test_a_deferred_read_lands_a_lend_whose_checksum_is_not_its_bits_and_reports_both(
    source, reader
):
    agent, _, peer = reader
    _, call = source
    want = host_arrays(ARRAYS, 3)
    landing = _structs(agent, ARRAYS, jax.devices()[3])
    into = xfer.DescList([r.desc(0, r.nbytes) for r in landing])
    # The source's second descriptor is armed with a checksum its bits do not have.
    grant = _lend(call, "deferred-corrupt", ARRAYS, 3, bad=[1])
    request = agent.request(xfer.Remote(peer, grant), into, deadline_s=60.0, verify="deferred")
    report = request.post().wait(90)
    # Every descriptor landed, the corrupt lend's too, and the report holds the checksum of each
    # as it landed beside the one it was lent with.
    for r, w in zip(landing, want, strict=True):
        assert np.asarray(r.owner.array).tobytes() == w.tobytes()
    assert [s["got"] for s in report["sums"]] == [_lanes(w) for w in want]
    assert report["armed_sums"][0] == _lanes(want[0])
    assert report["armed_sums"][1] not in (None, _lanes(want[1]))
    differs = xfer.mismatches(report)
    assert [(m["desc"], m["got"]) for m in differs] == [(1, _lanes(want[1]))]
    assert differs[0]["expected"] == report["armed_sums"][1]


def test_parts_of_a_peers_words_land_deferred_each_destination_descriptors_checksum_reported(
    source, reader
):
    agent, _, peer = reader
    _, call = source
    (want,) = host_arrays([((WORDS,), "uint32")], 5)
    (region,) = agent.register_device(jax.device_put(np.zeros(WORDS, np.uint32), jax.devices()[2]),
                                      backend="jax_transfer")  # fmt: skip
    half = WORDS // 2
    into = xfer.DescList([region.desc(4 * k * half, 4 * half) for k in range(2)])
    grant = _lend(call, "deferred-words", [((WORDS,), "uint32")], 5, parts=PARTS)
    request = agent.request(xfer.Remote(peer, grant), into, deadline_s=60.0, verify="deferred")
    report = request.post().wait(90)
    np.testing.assert_array_equal(np.asarray(region.owner.array), want)
    lanes = [_lanes(want[k * half : (k + 1) * half], (k * half,)) for k in range(2)]
    assert [s["got"] for s in report["sums"]] == lanes
    # Each destination descriptor is two of the source's four, so no lend's sum is its expected.
    assert len(report["armed_sums"]) == PARTS and None not in report["armed_sums"]
    assert [s["expected"] for s in report["sums"]] == [None, None]


def _deferred_into_region(agent, peer, call, name: str, base: int, bad=()):
    """A deferred read of a peer's `PARTS` parts of words, each landed in a destination
    descriptor of its own that starts at word `base` of a region of `2 * WORDS` words, then the
    words after it. The words, the region, its descriptors and the report."""
    (want,) = host_arrays([((WORDS,), "uint32")], 6)
    (region,) = agent.register_device(jax.device_put(np.zeros(2 * WORDS, np.uint32), jax.devices()[4]),
                                      backend="jax_transfer")  # fmt: skip
    part = WORDS // PARTS
    into = xfer.DescList([region.desc(4 * (base + k * part), 4 * part) for k in range(PARTS)])
    grant = _lend(call, name, [((WORDS,), "uint32")], 6, parts=PARTS, bad=bad)
    request = agent.request(xfer.Remote(peer, grant), into, deadline_s=60.0, verify="deferred")
    return want, region, request.post().wait(90)


@pytest.mark.parametrize("base", [0, WORDS // 2, WORDS])
def test_a_deferred_read_into_part_of_a_region_expects_the_sum_of_the_words_where_they_land(
    source, reader, base
):
    agent, _, peer = reader
    _, call = source
    want, region, report = _deferred_into_region(agent, peer, call, f"deferred-at-{base}", base)
    part = WORDS // PARTS
    np.testing.assert_array_equal(np.asarray(region.owner.array)[base : base + WORDS], want)
    # Each destination descriptor's landed sum is of its words at their index in the region, and
    # the sum its lend was armed with, which is of them at index 0 of the lend, is expected to
    # be that.
    lanes = [_lanes(want[k * part : (k + 1) * part], (base + k * part,)) for k in range(PARTS)]
    assert [s["got"] for s in report["sums"]] == lanes
    assert [s["expected"] for s in report["sums"]] == lanes
    assert xfer.mismatches(report) == []


@pytest.mark.parametrize("base", [0, WORDS])
def test_a_deferred_read_into_part_of_a_region_reports_each_lend_whose_bits_have_another_sum(
    source, reader, base
):
    agent, _, peer = reader
    _, call = source
    # The first and third lends are armed with a checksum their bits do not have: the first
    # lands at word `base` of the region and the third elsewhere.
    want, region, report = _deferred_into_region(agent, peer, call, f"deferred-bad-at-{base}",
                                                 base, bad=[0, 2])  # fmt: skip
    part = WORDS // PARTS
    np.testing.assert_array_equal(np.asarray(region.owner.array)[base : base + WORDS], want)
    differs = xfer.mismatches(report)
    assert [m["desc"] for m in differs] == [0, 2]
    for m in differs:
        assert m["got"] == _lanes(want[m["desc"] * part : (m["desc"] + 1) * part],
                                  (base + m["desc"] * part,))  # fmt: skip
        assert m["expected"] != m["got"]
