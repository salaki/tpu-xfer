"""The HBM side of tpu_xfer, a package of its own so that tpu_xfer imports no jax: copies
between a device's HBM and pinned host memory, issued as memory-kind puts (`jax.device_put` of one
device's array between its `device` and `pinned_host` memories, which PJRT runs as a direct copy
of the device's bytes) or, into a caller's pinned memory, as a program whose output aliases it,
and the device checksum `tpu_xfer.checksum.v1`.

- `HbmBackend`, the `hbm` backend: a thread that issues puts in order. A caller in the process
  hands it copies (`to_host`, at most `puts_in_flight` in flight) and calls (`call`); an agent,
  the moves of its requests between pinned host memory and device memory (`Agent.add_backend`),
  each device's moves `h2d_in_flight` puts in flight across the batches posted. It allocates
  the agent's pools and rings for each device as `pinned_host` arrays of that device's
  (`HbmBackend.alloc_pinned`).
- `import_pinned`: a slot of host memory the devices' DMA reaches as a pinned_host array, without
  a copy.
- `empty_pinned`: an uninitialized pinned_host array of a device's, with no host bytes copied.
- `put_waves`: puts issued in waves of one per device, a few waves in flight.
- `device_numa`: each device's TPU PCI function and NUMA node, as far as the host tells them.
- `checksum` and its kin: the device checksum of an array's bits, and its numpy twin.

The package imports only with the jax, jaxlib and libtpu of `PINS` installed (`check_versions`).

A pool's slot is imported as a 1-D uint32 array: jaxlib's default 1-D layout, `T(1024)` for
uint32, is row-major over whole 4 KiB pages, where an N-D `pinned_host` array is tiled. A device
region (`Agent.register_device`) is therefore a 1-D uint32 shard of whole pages, and a caller
bitcasts or reshapes on the device.
"""

import collections
import concurrent.futures
import contextlib
import ctypes
import functools
import importlib.metadata
import itertools
import math
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import tpu_xfer
from jax import pallas as pl
from jax.extend.core import Primitive
from jax.interpreters import mlir
from jax.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, NamedSharding, PartitionSpec, SingleDeviceSharding

# The one jax, jaxlib and libtpu the package runs with. It imports slots of the pinned_host
# arrays jax allocates as kDLTPUHost (described in jax's changelog, not its API docs) and names
# libtpu's undocumented pinned_host allocation mode (`CLIENT_OPTIONS`): neither is an API a
# release promises to keep.
PINS = {"jax": "0.12.1", "jaxlib": "0.12.1", "libtpu": "0.0.53.1"}
# DLPack's device type of TPU pinned host memory, `kDLTPUHost` in DLPack's own `dlpack.h`.
KDL_TPU_HOST = 20
# The bytes of a page: the alignment of the pinned memory the backend allocates.
_PAGE_BYTES = 4096


def check_versions() -> None:
    """Raises ImportError, naming each package's installed and required version, unless the
    installed jax, jaxlib and libtpu are exactly `PINS`'s. A host with no libtpu (a CPU host)
    passes."""
    wrong = []
    for name, pin in PINS.items():
        try:
            got = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            if name == "libtpu":
                continue
            got = "none"
        if got != pin:
            wrong.append(f"{name} {got} is installed where {pin} is required")
    if wrong:
        raise ImportError("tpu_xfer_jax needs exact versions: " + "; ".join(wrong))


check_versions()

# Batches whose puts are in flight per device at once (on v5p, 2 reach the DMA engines' rate,
# 104-115 GB/s a host at 32 MB a put; 1 gets about 80%).
PUTS_IN_FLIGHT = 2
# Puts to the device in flight per device, each waiting for the one that many before it to land:
# all at once, puts slow a serving step beside them by about 6 ms a GB a host on v5p; 2 at a time,
# not at all.
H2D_PUTS_IN_FLIGHT = 2
# The most bytes of a put to the device. A batch's adjacent moves into a device, contiguous in one
# pinned piece and into one device region, are put and written as one move up to this size, so that
# the backend thread's work a move (an import, a put, a write program, the sums' reads) is paid
# once for them: on v5p, 32 MiB moves took the thread about as long as their DMA (1.25 ms a wave
# of 4 devices against 1.15), which bound the rate. 64 MiB is a ring's chunk, the size a ring's
# moves into devices already are.
H2D_PUT_BYTES = tpu_xfer.CHUNK_BYTES
# The most bytes of a batch's moves into one device region that one wave puts and writes together
# though they are not adjacent in their source: the blocks of a paged cache are a put and a program
# for each such group, not for each block. A group is a program of as many parts as it has moves,
# which compiles for longer the more it has, and it is one of the puts a device keeps in flight.
GROUP_BYTES = 1 << 20
# The TPU client option a put to pinned_host needs to reach its rate: a freed pinned_host buffer
# is reused for the next of its size (on v5p, 1.7-2.7x the D2H rate of fresh memory). libtpu
# documents no client option, so this one is a tuning hint for `PINS`' libtpu alone, which
# nothing here sets: a caller adds it with `client_create_options`.
CLIENT_OPTIONS = {"pinned_host_allocation_mode": "recycle"}


def client_create_options(current) -> dict:
    """`current`, a value of jax's `jax_pjrt_client_create_options` (None, a dict, or its
    documented "k1:v1;k2:v2" string), as a dict with `CLIENT_OPTIONS` added, so that the options
    jax or the caller set are kept. For `jax.config.update` before the first device is used."""
    if isinstance(current, str):
        current = dict(kv.split(":", 1) for kv in current.split(";") if kv)
    return dict(current or {}) | CLIENT_OPTIONS


class _TpuHost:
    """A host array presented to dlpack as TPU pinned host memory (kDLTPUHost) of `device`."""

    def __init__(self, arr: np.ndarray, device):
        self.arr, self.device_id = arr, device.local_hardware_id or 0

    def __dlpack_device__(self):
        return KDL_TPU_HOST, self.device_id

    def __dlpack__(self, stream=None):
        return self.arr.__dlpack__(stream=stream)


def import_pinned(slot: np.ndarray, device) -> jax.Array:
    """`slot` (1-D uint32, within one buffer of host memory that `device`'s DMA reaches, such as
    a pinned_host array of `device`'s: on v5p, libtpu refuses a slot of another device's) as a
    pinned_host array of `device`, without a copy: it keeps `slot` alive until it is deleted.
    jaxlib imports in the default 1-D layout, `T(1024)` for uint32, which is row-major for whole
    4 KiB pages."""
    return jax.dlpack.from_dlpack(_TpuHost(slot, device), device=device, copy=False)


@functools.cache
def _empty(device):
    """The program that makes an uninitialized 1-D uint32 pinned_host array of `device`'s, of as
    many words as its static argument, from no input."""
    pinned = SingleDeviceSharding(device, memory_kind="pinned_host")
    return jax.jit(lambda words: jax.lax.empty((words,), jnp.uint32), static_argnums=0,
                   out_shardings=pinned)  # fmt: skip


def empty_pinned(words: int, device) -> jax.Array:
    """An uninitialized 1-D uint32 pinned_host array of `words` words of `device`'s, made by a
    program of no input, so that no host bytes are copied into it, as `jax.device_put` of a host
    array copies every byte. Its bytes are whatever its memory held: on a TPU, jax lowers
    `jax.lax.empty` to XLA's `AllocateBuffer`; on CPU, to zeros."""
    return _empty(device)(words)


def to_device(pinned: jax.Array, device) -> jax.Array:
    """`pinned`, a pinned_host array, put to `device`'s HBM."""
    return jax.device_put(pinned, SingleDeviceSharding(device, memory_kind="device"))


def _waves(devices: list) -> list:
    """The indices of `devices`, one per item, in waves of one item per device in turn."""
    by_device = collections.defaultdict(list)
    for i, d in enumerate(devices):
        by_device[d].append(i)
    deep = max((len(ix) for ix in by_device.values()), default=0)
    return [[ix[j] for ix in by_device.values() if j < len(ix)] for j in range(deep)]


def put_waves(puts: list, in_flight: int) -> list:
    """The arrays of `puts`, `(array, sharding)` pairs each of one device, in their order, put in
    waves of one put per device, wave j issued once wave j - `in_flight` has landed."""
    got, waves = [None] * len(puts), []
    for j, wave in enumerate(_waves([next(iter(s.device_set)) for _, s in puts])):
        if j >= in_flight:
            jax.block_until_ready(waves[j - in_flight])
        waves.append(jax.device_put([puts[i][0] for i in wave], [puts[i][1] for i in wave]))
        for i, x in zip(wave, waves[-1], strict=True):
            got[i] = x
    return got


# libtpu's log line of each chip it opens: the vfio group it opens the chip through, and the chip's
# index on its host, e.g. "[/dev/vfio/1 tpu0:pe0:0] vf_id:0 Driver opened.".
_CHIP_OPENED = re.compile(r"\[/dev/vfio/(\d+) [^\]\s]*:pe\d+:(\d+)\][^\n]*Driver opened")


def _libtpu_chips(log_dir: Path) -> dict[int, int]:
    """Per chip index, the vfio group libtpu opened the chip through, as libtpu's INFO log of this
    process says; {} without one."""
    chips = {}
    for f in sorted(log_dir.glob(f"*INFO*.{os.getpid()}")):
        try:
            text = f.read_text(errors="replace")
        except OSError:
            continue
        chips |= {int(k): int(g) for g, k in _CHIP_OPENED.findall(text)}
    return chips


def _chip_indices(devices: list) -> dict:
    """Each device's chip index on its host: its rank, in `local_hardware_id` order, among the
    devices of its `core_on_chip` (0 for a device that has none). A chip with one device is
    numbered by its `local_hardware_id`; the devices of a chip of several cores are numbered alike
    whether jax orders them chips first or cores first, and so share a chip. `devices` are all of
    the host's local devices: a rank counts only those given."""
    seen = collections.Counter()
    chips = {}
    for d in sorted(devices, key=lambda d: d.local_hardware_id):
        core = getattr(d, "core_on_chip", 0)
        chips[d] = seen[core]
        seen[core] += 1
    return chips


def device_numa(devices: list, sys_root: str = "/sys", log_dir: str | None = None,
                wait_s: float = 0.0) -> dict:  # fmt: skip
    """Each of `devices`' TPU PCI function and NUMA node, by device: a dict of its chip index
    (`chip`, the rank of its `local_hardware_id` among its `core_on_chip`'s: the devices of one
    chip, on a host that has several cores a chip, share a function and a node), the vfio group
    libtpu opened the chip through (`vfio_group`), the function in that group (`pci`), its
    `node`, and what told the node (`by`). `devices` are all of the host's local devices.

    jax names no device's PCI function, and sysfs gives only each TPU function's node and IOMMU
    group. So where the TPU functions span nodes, the map is a best-effort heuristic, read only
    from a log directory the caller names (`log_dir`): libtpu's INFO log of this process there,
    a format libtpu does not document, names the vfio group it opened each chip index through,
    and sysfs the function in each IOMMU group. That the chips are numbered in the order of the
    devices' `local_hardware_id` is unverified: on a v5p-8 chip 0 is the one whose x+ and y+
    links come up, as device 0's coords (0,0,0) say, and libtpu's logical device ids are 0-3.
    libtpu's chip index does not follow the vfio groups' order: chip 0's group was 2, 2 and 1 on
    three v5p hosts. A caller that knows its devices' nodes passes them to
    `Agent.register_device` instead. The node is `by`:
    - "libtpu_log": the node of the device's function;
    - "one_node": the node of every TPU function, where they are all on one, the log aside;
    - "unknown": None, where neither tells it.
    The log is buffered: where the TPU functions span nodes and the log is there, this waits until
    it names every device's chip, for at most `wait_s` seconds."""
    funcs = dict(tpu_xfer.tpu_functions(sys_root))
    chip_of = _chip_indices(devices)
    nodes = set(funcs.values())
    one = next(iter(nodes)) if len(nodes) == 1 else None
    log = Path(log_dir) if log_dir is not None else None
    deadline = time.monotonic() + wait_s
    chips = _libtpu_chips(log) if funcs and log is not None else {}
    logged = log is not None and any(log.glob(f"*INFO*.{os.getpid()}"))
    while (len(nodes) > 1 and logged and time.monotonic() < deadline
           and any(chip_of[d] not in chips for d in devices)):  # fmt: skip
        time.sleep(1.0)
        chips = _libtpu_chips(log)
    out = {}
    for d in devices:
        chip = chip_of[d]
        group = chips.get(chip)
        members = Path(sys_root, "kernel/iommu_groups", str(group), "devices")
        pcis = [p.name for p in members.glob("*") if p.name in funcs] if group is not None else []
        pci = pcis[0] if len(pcis) == 1 else None
        node, by = (funcs[pci], "libtpu_log") if pci is not None else (one, "one_node")
        out[d] = {"chip": chip, "vfio_group": group, "pci": pci, "node": node,
                  "by": by if node is not None else "unknown"}  # fmt: skip
    return out


# The most words of a region its programs index by int32 word offsets: 8 GiB. A larger region's
# programs take int64 offsets, which jax has only with x64 enabled, so they are compiled and
# called under `jax.enable_x64`; a smaller region's programs keep int32 offsets.
_INT32_WORDS = np.iinfo(np.int32).max


def _offsets(region_words: int) -> tuple:
    """The dtype of the word offsets of the programs that index a region of `region_words`
    words, and the context they are compiled and called in."""
    if region_words <= _INT32_WORDS:
        return np.int32, contextlib.nullcontext()
    return np.int64, jax.enable_x64(True)


@functools.partial(jax.jit, donate_argnums=0, static_argnums=3)
def _write_words(into: jax.Array, words: tuple, at: jax.Array, layout: tuple) -> tuple:
    """`words`, arrays one after another, written into `into`, and the checksum where each part
    landed, in one program. `layout` is a tuple of write spans, each the tuple of the word counts
    of the parts it holds: a span is written by one `dynamic_update_slice`, at the word `at[s]` of
    its place `s`, and its parts' checksums are taken at their word indices."""
    flat = words[0] if len(words) == 1 else jnp.concatenate(words)
    sums, k = [], 0
    for s, parts in enumerate(layout):
        start = k
        for n in parts:
            sums.append(checksum(flat[k : k + n], (at[s] + (k - start),)))
            k += n
        into = jax.lax.dynamic_update_slice(into, flat[start:k], (at[s],))
    return into, tuple(sums)


def _compile_group(region_words: int, units: tuple, layout: tuple, device):
    """`_write_words` compiled for arrays of `units` words each, with the write spans `layout`,
    into a region of `region_words` words on `device`."""
    on = SingleDeviceSharding(device)
    region = jax.ShapeDtypeStruct((region_words,), jnp.uint32, sharding=on)
    words = tuple(jax.ShapeDtypeStruct((n,), jnp.uint32, sharding=on) for n in units)
    dtype, x64 = _offsets(region_words)
    at = jax.ShapeDtypeStruct((len(layout),), dtype)
    with x64:
        return _write_words.lower(region, words, at, layout).compile()


def _compile_writer(region_words: int, parts: tuple, device):
    """`_write_words` compiled for words of `parts` words each, one write span, into a region of
    `region_words` words on `device`."""
    return _compile_group(region_words, (sum(parts),), (parts,), device)


@functools.partial(jax.jit, static_argnums=2)
def _read_words(array: jax.Array, at: jax.Array, n: int) -> jax.Array:
    return jax.lax.dynamic_slice(array, (at,), (n,))


@functools.cache
def _into_slot(device):
    """The program that copies `words`, an array in `device`'s HBM, into `slot`, a pinned_host
    array of its shape and dtype (a slot imported by `import_pinned`), donated: where the runtime
    aliases them, its output is `slot`, so that on a TPU the copy's DMA writes the slot's memory
    itself and the program holds no host memory of its own (on v5p 115 GB/s a host, against 106
    for puts into memory the client allocates). Donation only allows the alias, so a caller
    checks the output's address. The output is deleted before the slot is written again.
    The copy fills the whole slot: jax refuses a `dynamic_update_slice` of a device array into a
    host one."""
    on = SingleDeviceSharding(device)
    pinned = SingleDeviceSharding(device, memory_kind="pinned_host")
    # `slot` is kept, unused, for the output to alias.
    return jax.jit(lambda slot, words: words, donate_argnums=0, keep_unused=True,
                   in_shardings=(pinned, on), out_shardings=pinned)  # fmt: skip


# A span joining the spans of adjacent moves: the attributes of a `tpu_xfer` span the backend
# reads (`address` of a pinned one, `owner` of a device one).
_Joined = collections.namedtuple("_Joined", "kind region offset nbytes address owner")


class _Batch:
    """An agent's batch on the backend's thread, from its post until it ends: its moves not yet
    finished (`left`), the device sums of those written (device arrays until read to the host),
    and the batch's error, if a move failed, or whether it was cancelled."""

    def __init__(self, batch, completion, posted: float):
        self.id, self.moves, self.completion = batch.id, batch.moves, completion
        self.posted = posted
        self.left, self.sums = len(self.moves), [None] * len(self.moves)
        self.error, self.cancelled, self.started = None, False, None
        self.nodes, self.landed_nodes = collections.Counter(), collections.Counter()

    def stopped(self) -> bool:
        return self.cancelled or self.error is not None

    def fail(self, e: Exception) -> None:
        if self.error is None:
            self.error = f"{type(e).__name__}: {e}"

    def ready(self) -> bool:
        """Whether its sums are computed. A sum is a device array until it is read to the host."""
        return all(not isinstance(s, jax.Array) or s.is_ready() for s in self.sums)


class HbmBackend:
    """The `hbm` backend: copies between HBM and pinned host memory, issued in order on a thread
    of its own (`thread_name`).

    A caller in the process hands the thread copies to the host (`to_host`), each an object whose
    `puts()` lists its `(array, sharding)` puts, all issued in one `jax.device_put`, whose
    `issued(arrays)` takes the arrays the puts give and whose `land()` waits for them: at most
    `puts_in_flight` copies have puts in flight, a copy landing before the one that many after it
    is issued, and `done()`, if given, is called once a batch's last copy has landed. `call(fn)`
    runs `fn` on the thread in order with the copies.

    As an agent's backend, it moves pinned host memory into device memory and back: the moves of
    every batch posted are queued per device in order, and each device has `h2d_in_flight` puts
    in flight, whichever batches they are of. A batch's adjacent moves into a device, contiguous
    in one piece of a pinned region and into one device region, wherever they land there, are
    issued as one move of at most `H2D_PUT_BYTES`: one import, one put and one program that writes
    them and takes each one's checksum. The moves of a batch into one device region that are not
    adjacent in their source follow such a move in the same wave, up to `GROUP_BYTES` together,
    and are written by the same program, a group: a batch of many small moves is a put and a
    program for each group, not for each move. Each pass issues one move, with its group, for each
    device with room (a wave): the puts of its moves into devices in one `jax.device_put`, its
    moves out of devices a program call each, all made as the wave is issued. Once the oldest wave
    lands, the waves the devices then have room for are issued, and the oldest wave's moves are
    finished while those are in flight. A batch ends once its last move is finished and its sums
    are computed: each sum is started to the host as it is taken and read once it is computed, as
    later waves are finished, and the sums not yet read are read for every batch that ends at once
    in one call.
    - pinned to device: the span is imported by the backend's `import_pinned` (the module's,
      unless another is given: CPU has no kDLTPUHost import, and its tests give a copy) and put
      to the device of the destination region's `DeviceBuffer`, whose array the landed words
      replace (a part of the region is written into it, the old array donated); the device
      checksum of each move's words is taken where they landed, in the program that writes them,
      for the agent to check;
    - device to pinned: the destination span is imported as the other way's source is, and the
      region's words (a part of it read out by a program of its own) are copied into it by a
      program whose output aliases the donated import (`_into_slot`): on a TPU the DMA writes the
      span itself. Where the runtime gives the output a buffer of its own instead, as CPU's always
      does, the output is copied into the span and counted (`counters["slot_copies"]`). A move's
      span is imported whole, so no move writes part of a slot.
    A batch cancelled issues no more of its moves, and ends as cancelled once those in flight
    have landed; a batch whose move fails, likewise, as failed.
    `timings` holds the last batches' timings, and `counters` the thread's own (`_end`). The
    backend allocates the agent's pools and rings for each device (`alloc_pinned`), and moves the
    pinned memory it allocated for a device to and from that device alone, as a TPU imports a
    slot only on the device its memory was allocated for: the agent moves other pinned memory,
    and memory allocated for another device, through a ring the backend allocated for the
    device. The program that writes a move's words into a part of a device
    region is compiled as the region and pinned regions register, on threads of its own: for moves
    of each pinned region's piece and of a ring's chunk (`tpu_xfer.CHUNK_BYTES`) into each device
    region; a move of other sizes, or of moves joined, compiles it on the backend's thread, as a
    move out of a device compiles its programs there for each size and device.

    The thread is pinned to `cpus`, the CPUs of every node on physical cores that an agent's
    memcpy workers are not pinned to (`tpu_xfer.worker_free_cpus()`): on a hyperthread beside a
    worker, the thread's work a move takes about 1.7x as long. With no such CPUs, `cpus` is empty
    and the thread is unpinned."""

    name = "hbm"
    pairs = (("pinned", "device"), ("device", "pinned"))

    def __init__(
        self,
        thread_name: str = "tpu-xfer-hbm-puts",
        puts_in_flight: int = PUTS_IN_FLIGHT,
        h2d_in_flight: int = H2D_PUTS_IN_FLIGHT,
        import_pinned=import_pinned,
    ):
        self.puts_in_flight = puts_in_flight
        self.h2d_in_flight = h2d_in_flight
        self._import_pinned = import_pinned
        self.cpus = tpu_xfer.worker_free_cpus()
        self._jobs: queue.Queue = queue.Queue(maxsize=64)
        # Guards `counters`, and the regions and programs below.
        self._lock = threading.Lock()
        self.timings: collections.deque = collections.deque(maxlen=1024)
        self.counters = dict.fromkeys(("waves", "make_s", "issue_s", "land_s", "finish_s",
                                       "writes", "spans", "sums_s", "slot_copies"), 0)  # fmt: skip
        # The thread's agent batches: not ended, by id; per device in turn, the moves not issued;
        # the waves in flight, oldest first, and the puts of each device among them; the batches
        # whose moves have all finished; and the moves written whose sums are not yet read, in
        # order.
        self._live: dict[int, _Batch] = {}
        self._queued: dict = {}
        self._flight: collections.deque = collections.deque()
        self._busy: collections.Counter = collections.Counter()
        self._ending: list[_Batch] = []
        self._summing: collections.deque = collections.deque()
        # The write program per (region words, the words of each part of a move, device),
        # compiled or compiling; the move words it is compiled for at registration; each device
        # region's words and device, and each pinned region's piece bytes and the id of the device
        # it was allocated for (None: memory the backend did not allocate), by region id. Guarded
        # by `_lock`.
        self._writers: dict[tuple, concurrent.futures.Future] = {}
        self._move_words = {tpu_xfer.CHUNK_BYTES // 4}
        self._device_regions: dict[int, tuple] = {}
        self._pieces: dict[int, int] = {}
        self._pinned_devices: dict[int, int | None] = {}
        self._compiles = concurrent.futures.ThreadPoolExecutor(
            thread_name_prefix=f"{thread_name}-compile"
        )
        self.thread = threading.Thread(target=self._run, daemon=True, name=thread_name)
        self.thread.start()

    def to_host(self, copies: list, done=None) -> None:
        """Queues `copies` for the thread; `done()` is called on it once the last has landed."""
        self._jobs.put(("copies", (copies, done)))

    def call(self, fn) -> None:
        """Queues `fn()` for the thread, after what is queued before it."""
        self._jobs.put(("call", fn))

    def stop(self) -> None:
        """Ends the thread, once what was queued before has run, every copy landed and every
        batch ended, and waits for it."""
        self._jobs.put(("stop", None))
        self.thread.join()
        self._compiles.shutdown()

    def close(self, timeout_s: float = 30.0) -> bool:
        """`stop`, waiting at most `timeout_s` for the thread; whether it ended. The agent's
        backend protocol (`tpu_xfer.Agent.add_backend`) calls it at the interpreter's exit,
        once the backend's batches have ended, so that no thread of the backend's is in jax's
        calls when the interpreter finalizes, and leaves the backend's regions registered if it
        did not end."""
        self._jobs.put(("stop", None))
        self.thread.join(timeout_s)
        if self.thread.is_alive():
            print(f"tpu_xfer: {self.thread.name} had not ended {timeout_s} s into the exit",
                  file=sys.stderr, flush=True)  # fmt: skip
            return False
        self._compiles.shutdown()
        return True

    def _pin(self) -> None:
        if self.cpus:
            os.sched_setaffinity(0, self.cpus)

    def _run(self):
        self._pin()
        # Copies whose puts are in flight, in order, each with its batch's `done` if it is the
        # batch's last.
        flight = collections.deque()
        while True:
            try:
                kind, job = self._jobs.get(block=not (flight or self._moving()))
            except queue.Empty:
                if flight:
                    self._land_first(flight)
                else:
                    self._advance()
                continue
            if kind == "stop":
                while flight:
                    self._land_first(flight)
                while self._moving():
                    self._advance()
                return
            if kind == "call":
                job()
                # What the call holds is its caller's alone once it has run: not kept while the
                # thread waits for the next job.
                job = None
                continue
            if kind == "batch":
                # Issued once no job is queued: the batches posted at once share their waves.
                self._add(*job)
                continue
            if kind == "cancel":
                b = self._live.get(job)
                if b is not None:
                    b.cancelled = True
                continue
            copies, done = job
            for i, c in enumerate(copies):
                if len(flight) == self.puts_in_flight:
                    self._land_first(flight)
                puts = c.puts()
                c.issued(jax.device_put([x for x, _ in puts], [s for _, s in puts]))
                flight.append((c, done if i == len(copies) - 1 else None))

    @staticmethod
    def _land_first(flight) -> None:
        c, done = flight.popleft()
        c.land()
        if done is not None:
            done()

    # The agent's backend protocol (`tpu_xfer.Agent.add_backend`).

    def alloc_pinned(self, nbytes: int, node: int | None, device: int) -> tuple:
        """`nbytes` of pinned host memory that the DMA of the local device of id `device` reaches,
        for the agent's pools and rings: the address of the first whole page of a 1-D uint32
        `pinned_host` array of that device's (`empty_pinned`, which copies no host bytes), one
        page longer, and the array, which keeps the memory at that address until it is deleted.
        Its bytes are unspecified. On a TPU, only that device imports a slot of the array. The
        array is ready before this returns, so that no write of the program that made it follows
        the caller's. Its pages are wherever jax's allocator faults them in (on v5p, on either
        node whatever the node of the calling thread), so the agent places them on `node` itself."""
        (on,) = [d for d in jax.local_devices() if d.id == device]
        words = (nbytes + _PAGE_BYTES) // 4
        array = empty_pinned(words, on).block_until_ready()
        base = array.unsafe_buffer_pointer()
        return -(-base // _PAGE_BYTES) * _PAGE_BYTES, array

    def register(self, info: dict) -> None:
        """Notes a device or pinned region that the agent registered."""
        if info["kind"] == "device":
            array = info["owner"].array
            (device,) = array.devices()
            with self._lock:
                self._device_regions[info["id"]] = (array.shape[0], device)
                self._prepare([(array.shape[0], device)], self._move_words)
        if info["kind"] == "pinned":
            with self._lock:
                self._pieces[info["id"]] = info["piece"]
                self._pinned_devices[info["id"]] = info["device"]
                self._move_words.add(info["piece"] // 4)
                self._prepare(self._device_regions.values(), [info["piece"] // 4])

    def deregister(self, info: dict) -> None:
        """Forgets a device or pinned region that the agent let go."""
        if info["kind"] == "device":
            with self._lock:
                del self._device_regions[info["id"]]
        if info["kind"] == "pinned":
            with self._lock:
                del self._pieces[info["id"]]
                del self._pinned_devices[info["id"]]

    def post(self, batch, completion) -> None:
        """Queues a batch of moves on the backend's thread."""
        self._jobs.put(("batch", (batch, completion, time.perf_counter())))

    def cancel(self, batch_id: int) -> None:
        """Queues the cancel of a batch on the backend's thread, after the batch's post."""
        # After the batch's post, which the agent's calls reach the backend in order with.
        self._jobs.put(("cancel", batch_id))

    @staticmethod
    def _device(src, dst):
        """The device a move moves into or out of."""
        (d,) = (dst if dst.kind == "device" else src).owner.array.devices()
        return d

    def _moving(self) -> bool:
        return bool(self._queued or self._flight or self._ending)

    def _add(self, batch, completion, posted: float) -> None:
        """Queues `batch`'s moves, each behind those queued before for its device. `posted` is
        the `time.perf_counter()` of its post."""
        b = _Batch(batch, completion, posted)
        self._live[b.id] = b
        if not b.moves:
            self._ending.append(b)
        for i, (src, dst) in enumerate(b.moves):
            self._queued.setdefault(self._device(src, dst), collections.deque()).append((b, i))

    def _settle(self, b: _Batch, n: int = 1) -> None:
        """Counts `n` of `b`'s moves finished, or dropped."""
        b.left -= n
        if b.left == 0:
            self._ending.append(b)

    def _joins(self, b: _Batch, ix: list, b2: _Batch, i: int, limit: int) -> bool:
        """Whether `b2`'s move `i` joins `b`'s moves `ix` (adjacent in their source, into a device)
        into one move: the batch's next move, into the same device region wherever, from the same
        piece of the same pinned region right after them, the joined move at most `limit` bytes."""
        if b2 is not b or i != ix[-1] + 1:
            return False
        (src0, dst0), (src1, _), (src, dst) = b.moves[ix[0]], b.moves[ix[-1]], b.moves[i]
        if dst.kind != "device" or dst0.kind != "device":
            return False
        with self._lock:
            piece = self._pieces.get(src.region)
        end = src.offset + src.nbytes
        return (piece is not None and src.region == src0.region and dst.region == dst0.region
                and src.offset == src1.offset + src1.nbytes
                and src0.offset // piece == (end - 1) // piece
                and end - src0.offset <= limit)  # fmt: skip

    def _take(self, q: collections.deque) -> tuple:
        """Takes the next move queued, `b`'s, with the moves after it that join it (`_joins`): a
        unit, a put of one array and its write. Moves into a device are followed by more units of
        the batch, into the same region, up to `GROUP_BYTES` together (`H2D_PUT_BYTES`, if less):
        a group, written by one program. `b` and the units, the tuples of their moves' indices."""
        b, i = q.popleft()
        ix = [i]
        while q and self._joins(b, ix, *q[0], H2D_PUT_BYTES):
            ix.append(q.popleft()[1])
        units = [tuple(ix)]
        dst0 = b.moves[i][1]
        room = min(GROUP_BYTES, H2D_PUT_BYTES)
        while dst0.kind == "device" and q and q[0][0] is b:
            used = sum(b.moves[k][1].nbytes for u in units for k in u)
            next_ = b.moves[q[0][1]][1]
            if next_.kind != "device" or next_.region != dst0.region:
                break
            if used + next_.nbytes > room:
                break
            ix = [q.popleft()[1]]
            while q and self._joins(b, ix, *q[0], room - used):
                ix.append(q.popleft()[1])
            units.append(tuple(ix))
        return b, units

    @staticmethod
    def _spans(b: _Batch, ix: tuple) -> tuple:
        """The source and destination spans of `b`'s moves `ix`: the one move's, or of moves
        adjacent in their source (`_joins`), a source span joining theirs and a destination one
        with the first's region (`_Joined`)."""
        if len(ix) == 1:
            return b.moves[ix[0]]
        (src, dst), (last, _) = b.moves[ix[0]], b.moves[ix[-1]]
        nbytes = last.offset + last.nbytes - src.offset
        return (_Joined(src.kind, src.region, src.offset, nbytes, src.address, None),
                _Joined(dst.kind, dst.region, dst.offset, nbytes, None, dst.owner))  # fmt: skip

    def _issue(self) -> bool:
        """Issues the next queued move of each device with fewer than `h2d_in_flight` puts in
        flight, with the moves that go with it (`_take`), in one wave, dropping the moves of
        batches that stopped; whether it issued any."""
        wave = []
        for d, q in list(self._queued.items()):
            while q and q[0][0].stopped():
                self._settle(q.popleft()[0])
            if q and self._busy[d] < self.h2d_in_flight:
                wave.append((d, *self._take(q)))
            if not q:
                del self._queued[d]
        if not wave:
            return False
        c = time.perf_counter()
        items, made = [], []
        for d, b, units in wave:
            b.started = b.started or c
            try:
                arrays = [self._make(*self._spans(b, ix)) for ix in units]
            except Exception as e:  # noqa: BLE001 - the batch's failure, routed to it
                b.fail(e)
                self._settle(b, sum(map(len, units)))
                continue
            made.extend(arrays)
            items.append((d, b, units))
        self.counters["make_s"] += time.perf_counter() - c
        if not items:
            return True
        c = time.perf_counter()
        try:
            landed = self._start(items, made)
        except Exception as e:  # noqa: BLE001 - the batches' failure, routed to them
            for _, b, units in items:
                b.fail(e)
                self._settle(b, sum(map(len, units)))
            return True
        self.counters["issue_s"] += time.perf_counter() - c
        self.counters["waves"] += 1
        self._busy.update(d for d, _, _ in items)
        self._flight.append((items, [x for x, _ in made], landed))
        return True

    def _finish_first(self) -> None:
        """Waits for the oldest wave to land; issues the waves the devices then have room for, so
        that each device keeps its puts in flight while the landed moves are finished; finishes
        each of the oldest wave's moves: writes and sums the words landed in a device, or lets go
        of the views of the slots those out of a device landed in; and reads the sums computed
        since the last call (`_read_sums`)."""
        items, made, landed = self._flight.popleft()
        self._busy.subtract(d for d, _, _ in items)
        c = time.perf_counter()
        try:
            jax.block_until_ready(landed)
            failed = None
        except Exception as e:  # noqa: BLE001 - the batches' failure, routed to them
            failed = e
        self.counters["land_s"] += time.perf_counter() - c
        while self._issue():
            pass
        c = time.perf_counter()
        at = 0
        for d, b, units in items:
            xs, ys = made[at : at + len(units)], landed[at : at + len(units)]
            at += len(units)
            if failed is not None:
                b.fail(failed)
            elif b.stopped():
                for x in xs if b.moves[units[0][0]][1].kind == "device" else ():
                    x.delete()
                for y in ys:
                    y.delete()
            else:
                try:
                    self._finish(b, units, d, xs, ys)
                except Exception as e:  # noqa: BLE001 - the batch's failure, routed to it
                    b.fail(e)
            self._settle(b, sum(map(len, units)))
        self._read_sums()
        self.counters["finish_s"] += time.perf_counter() - c

    def _finish(self, b: _Batch, units: list, d, made: list, landed: list) -> None:
        """Finishes `b`'s `units` (tuples of its moves' indices), of device `d`, landed in the
        arrays `landed` from `made`, one for each unit."""
        if b.moves[units[0][0]][1].kind == "device":
            for ix, x in zip(units, made, strict=True):
                src, _ = self._spans(b, ix)
                b.nodes[f"{d.id}/{tpu_xfer.node_of(src.address, src.nbytes)}"] += len(ix)
                x.delete()
            sums = self._landed_on_device(b, units, landed)
            for i, s in zip((i for ix in units for i in ix), sums, strict=True):
                b.sums[i] = s
                s.copy_to_host_async()
                self._summing.append((b, i))
        else:
            ((ix,), (y,)) = (units, landed)
            _, dst = self._spans(b, ix)
            at = y.unsafe_buffer_pointer()
            if at != dst.address:
                # XLA aliases a donated input to an output only where it can, and CPU's runtime
                # never does (CPU has no kDLTPUHost import, so the import is a copy). Where the
                # output is a buffer of its own, it is copied into the span, with the GIL
                # released (ctypes calls run without it).
                ctypes.memmove(dst.address, at, dst.nbytes)
                self.counters["slot_copies"] += 1
            y.delete()
            b.landed_nodes[f"{d.id}/{tpu_xfer.node_of(dst.address, dst.nbytes)}"] += 1

    def _read_sums(self) -> None:
        """Reads the sums of the moves written to the host, in the order they were written, up to
        the first not yet computed."""
        while self._summing:
            b, i = self._summing[0]
            s = b.sums[i]
            if isinstance(s, jax.Array):
                if not s.is_ready():
                    return
                try:
                    b.sums[i] = np.asarray(s)
                except Exception as e:  # noqa: BLE001 - the batch's failure, routed to it
                    b.fail(e)
            self._summing.popleft()

    def _advance(self) -> None:
        """One step of the agent's batches: issues a wave if a device has room; else ends the
        batches ready to end; else finishes the oldest wave once it lands; else ends every batch
        whose moves have all finished, waiting for its sums."""
        if not (self._issue() or self._end_ready(wait=False)):
            if self._flight:
                self._finish_first()
            else:
                self._end_ready(wait=True)

    def _end_ready(self, wait: bool) -> bool:
        """Ends the batches whose moves have all finished and whose sums are computed, or with
        `wait`, every batch whose moves have all finished, once they are: their sums not yet read
        read to the host in one call. Whether it ended any."""
        ready = [b for b in self._ending if wait or b.ready()]
        if not ready:
            return False
        self._ending = [b for b in self._ending if not (wait or b in ready)]
        c = time.perf_counter()
        left = [[i for i, s in enumerate(b.sums) if isinstance(s, jax.Array)] for b in ready]
        sums = [[b.sums[i] for i in ix] for b, ix in zip(ready, left, strict=True)]
        try:
            lanes = jax.device_get(sums)
        except Exception:  # noqa: BLE001 - read again batch by batch, to route each failure
            lanes = []
            for b, of in zip(ready, sums, strict=True):
                try:
                    lanes.append(jax.device_get(of))
                except Exception as e:  # noqa: BLE001 - the batch's failure, routed to it
                    b.fail(e)
                    lanes.append([None] * len(of))
        for b, ix, got in zip(ready, left, lanes, strict=True):
            for i, s in zip(ix, got, strict=True):
                b.sums[i] = s
        self.counters["sums_s"] += time.perf_counter() - c
        # Lets go of the ending batches' moves among those whose sums `_read_sums` reads next.
        self._read_sums()
        for b in ready:
            self._end(b)
        return True

    def _end(self, b: _Batch) -> None:
        """Ends `b`, its moves finished, its sums read: as failed if a move failed, as
        cancelled if it was cancelled, else done with its moves' sums and bytes. Appends its
        timings to `timings`: its moves, bytes, the bytes of its smallest and largest move and how
        many sizes there are, the moves in flight per device, the seconds from its post until its
        first move was issued (`queued_s`), from then until it ended (`wall_s`), the
        `time.perf_counter()` of both (`started`, `ended`), and the NUMA nodes of the host memory
        of its moves, per device id and node (`nodes`, keyed "<device id>/<node>": of a move into
        a device, its source's; `landed_nodes`: of a move out of one, its destination's).
        `counters` sums the thread's waves and seconds over every batch: making the moves' arrays
        (`make_s`: imports, and reads of a region's words), issuing them (`issue_s`: the puts, and
        the copies' calls), waiting for them to land (`land_s`), finishing the landed ones
        (`finish_s`: writing and summing, letting go of the slots' views, and reading the sums
        computed), and reading the rest of the sums back as batches end (`sums_s`); the programs
        that wrote moves' words into parts of device regions (`writes`, moves joined
        or grouped into one counted once) and the write spans of them (`spans`: moves that land
        one after another in one move are one span); and the moves out of a device whose output was not their slot, and so
        were copied into it (`slot_copies`)."""
        del self._live[b.id]
        ended = time.perf_counter()
        sizes = [dst.nbytes for _, dst in b.moves]
        started = b.started or ended
        self.timings.append({
            "moves": len(b.moves), "bytes": sum(sizes), "move_bytes_min": min(sizes, default=0),
            "move_bytes_max": max(sizes, default=0), "move_sizes": len(set(sizes)),
            "in_flight": self.h2d_in_flight, "queued_s": started - b.posted,
            "wall_s": ended - started, "started": started, "ended": ended,
            "nodes": dict(b.nodes), "landed_nodes": dict(b.landed_nodes),
        })  # fmt: skip
        if b.error is not None:
            b.completion.done(error=b.error)
            return
        if b.cancelled:
            b.completion.done(cancelled=True)
            return
        for i, got in enumerate(b.sums):
            if got is not None:
                b.completion.device_summed(i, (int(got[0]), int(got[1])))
        for _, dst in b.moves:
            b.completion.landed(dst.nbytes)
        b.completion.done()

    def _make(self, src, dst) -> tuple:
        """A move's arrays: into a device, its slot imported and the sharding it is put to, the
        destination region's device; out of one, its region's words and its slot imported, which
        `_into_slot` copies the words into."""
        if dst.kind == "device":
            (device,) = dst.owner.array.devices()
            pinned = self._import_slot(src, device)
            return pinned, SingleDeviceSharding(device, memory_kind="device")
        array = src.owner.array
        (device,) = array.devices()
        at, n = src.offset // 4, src.nbytes // 4
        if (at, n) == (0, array.shape[0]):
            words = array
        else:
            dtype, x64 = _offsets(array.shape[0])
            with x64:
                words = _read_words(array, dtype(at), n)
        return words, self._import_slot(dst, device)

    def _import_slot(self, span, device) -> jax.Array:
        """`span`, of a pinned region, imported on `device` by the backend's `import_pinned`. On a
        TPU a device imports only the pinned memory allocated for it, which the agent moves
        to and from no other device: a slot of other memory is a broken invariant."""
        with self._lock:
            allocated_for = self._pinned_devices[span.region]
        assert allocated_for == device.id, (span.region, allocated_for, device)
        return self._import_pinned(tpu_xfer.host_array(span, np.uint32), device)

    @staticmethod
    def _start(items: list, made: list) -> list:
        """Starts the units of `items` from the arrays `_make` made for each: those into devices
        in one put, each out of a device by a call of `_into_slot`. The arrays they land in, in
        order."""
        units = [(d, b, ix) for d, b, ixs in items for ix in ixs]
        up = [k for k, (_, b, ix) in enumerate(units) if b.moves[ix[0]][1].kind == "device"]
        landed = {}
        if up:
            puts = jax.device_put([made[k][0] for k in up], [made[k][1] for k in up])
            landed = dict(zip(up, puts, strict=True))
        return [landed[k] if k in landed else _into_slot(d)(made[k][1], made[k][0])
                for k, (d, _, _) in enumerate(units)]  # fmt: skip

    def _prepare(self, regions, move_words) -> None:
        """Starts compiling the write program for moves of each of `move_words` words into each
        of `regions`, `(words, device)`, short of the whole region. Called with `_lock` held."""
        for words, device in regions:
            for n in move_words:
                key = (words, (n,), device)
                if n < words and key not in self._writers:
                    self._writers[key] = self._compiles.submit(_compile_writer, *key)

    def _writer(self, into: jax.Array, units: tuple, layout: tuple):
        """The write program for arrays of `units` words each, written as the write spans
        `layout` into `into`: compiled at registration, else now."""
        (device,) = into.devices()
        if len(units) == 1 and len(layout) == 1:
            key, compile_ = (into.shape[0], layout[0], device), _compile_writer
        else:
            key, compile_ = (into.shape[0], units, layout, device), _compile_group
        with self._lock:
            compiled = self._writers.get(key)
        if compiled is None:
            compiled = concurrent.futures.Future()
            compiled.set_result(compile_(*key))
            with self._lock:
                self._writers[key] = compiled
        return compiled.result()

    def _landed_on_device(self, b: _Batch, units: list, words: list) -> list:
        """Puts `words`, arrays landed in a device, one for each of `b`'s `units`, in the device
        region of the first move's destination, each move's words at its destination: the units'
        moves that land one after another are one write span. The checksum on the device of each
        move's words, in order."""
        layout, ats = [], []
        for ix in units:
            dsts = [b.moves[i][1] for i in ix]
            sizes = tuple(dst.nbytes // 4 for dst in dsts)
            if all(a.offset + a.nbytes == c.offset for a, c in itertools.pairwise(dsts)):
                layout.append(sizes)
                ats.append(dsts[0].offset // 4)
            else:
                layout.extend((n,) for n in sizes)
                ats.extend(dst.offset // 4 for dst in dsts)
        return self._written(b.moves[units[0][0]][1].owner, words, tuple(layout), ats)

    def _written(self, buf, words: list, layout: tuple, ats: list) -> list:
        """Writes `words` into the region of `buf`, the array of a device region: in place of the
        region's array where they are all of it in one part, else by one program (counted in
        `counters["writes"]`, its write spans in `counters["spans"]`). The checksum on the device
        of each part of `layout`, in order."""
        region = buf.array.shape[0]
        if len(words) == 1 and layout == ((region,),) and ats == [0]:
            buf.array = words[0]
            return [checksum(words[0], (0,))]
        write = self._writer(buf.array, tuple(w.shape[0] for w in words), layout)
        dtype, x64 = _offsets(region)
        with x64:
            buf.array, sums = write(buf.array, tuple(words), np.array(ats, dtype))
        self.counters["writes"] += 1
        self.counters["spans"] += len(layout)
        return list(sums)


# The device checksum, `tpu_xfer.checksum.v1`, of an array's logical content, the same for every
# sharding and tiling.
#
# Each element's bits, widened to uint32, are mixed with a hash of the element's logical position
# and summed modulo 2**32 into two independent lanes. Integer addition modulo 2**32 is exact,
# commutative and associative, so the sum is the same however the array is sharded, laid out or
# reduced: a shard's partial sum plus the others' equals the whole array's. The position term
# makes the sum sensitive to moved, swapped or duplicated elements, not only to changed ones.
#
# The bits summed are the element's bits as they lie in memory, every NaN payload and denormal
# among them: no op of the checksum's programs reads an element as a float, but on a TPU for
# float16 arrays and narrow float scalars. A v5p's XLA kernels convert each float narrower than 32
# bits they read to f32 and back, a bitcast to unsigned integers among them, which flushes
# bfloat16 denormals and quiets its NaNs, so on a TPU such floats are read by a Pallas kernel
# (`_bit_sums`) through a view of each block as unsigned integers. Mosaic takes no float16
# operand on a v5p and no scalar, so those are read by XLA there (`_sums`).
#
# The checksum is not cryptographic. It is meant to catch logic errors in a transfer (buffers
# paired out of order, staging reused while in flight, a partial landing, a stale version), each
# of which changes many elements; two 32-bit lanes leave a 2**-64-order chance that such a change
# goes unnoticed. `tpu_xfer`'s Rust twin takes the same sum of bytes as they are written.

# The finalizer constants of MurmurHash3's fmix32.
_M1 = np.uint32(0x85EBCA6B)
_M2 = np.uint32(0xC2B2AE35)
# Odd per-axis multipliers for the position term (the low bits of pi's fractional part).
_AXIS = (0x243F6A89, 0x85A308D3, 0x13198A2F, 0x03707345, 0xA4093823, 0x299F31D1, 0x082EFA99)
_SEED1 = np.uint32(0x9E3779B9)


def _fmix32(h):
    h = h ^ (h >> 16)
    h = h * _M1
    h = h ^ (h >> 13)
    h = h * _M2
    return h ^ (h >> 16)


def _words(x: jax.Array) -> jax.Array:
    """`x`'s element bits widened to uint32, one word per element."""
    bits = jnp.dtype(x.dtype).itemsize * 8
    if bits == 32:
        return jax.lax.bitcast_convert_type(x, jnp.uint32)
    if bits in (8, 16):
        unsigned = jnp.uint8 if bits == 8 else jnp.uint16
        return jax.lax.bitcast_convert_type(x, unsigned).astype(jnp.uint32)
    raise ValueError(f"no checksum for {x.dtype}")


def _position(shape, starts=None) -> jax.Array:
    """A uint32 hash of each element's logical index, of `shape`, the indices offset by `starts`."""
    assert len(shape) <= len(_AXIS), shape
    p = jnp.zeros(shape, jnp.uint32)
    for axis, mult in enumerate(_AXIS[: len(shape)]):
        idx = jax.lax.broadcasted_iota(jnp.uint32, shape, axis) + 1
        if starts is not None:
            idx = idx + jnp.asarray(starts[axis]).astype(jnp.uint32)
        p = p + idx * np.uint32(mult)
    return _fmix32(p)


def _mixed(w, p) -> tuple:
    """Each element's terms of the two lanes, of bits `w` (uint32) at mixed positions `p`."""
    return _fmix32(w ^ p), _fmix32((w * _SEED1) ^ (p >> 16 | p << 16))


def _lanes(w, p, valid=None) -> jax.Array:
    """The two lanes summed over elements of bits `w` (uint32) at mixed positions `p`, those where
    `valid` holds (all if None)."""
    lane0, lane1 = _mixed(w, p)
    if valid is not None:
        lane0, lane1 = jnp.where(valid, lane0, 0), jnp.where(valid, lane1, 0)
    return jnp.stack([jnp.sum(lane0, dtype=jnp.uint32), jnp.sum(lane1, dtype=jnp.uint32)])


class _Checksum:
    """A device checksum's program, `jax.jit` of `_sums`, or for an array sharded over several
    devices a program per shard (`_sharded_sums`): on a TPU, the sum of a narrow float array is a
    Pallas kernel, which jax does not partition. `lower` lowers the program that a call on the
    same array (or a `jax.ShapeDtypeStruct` of its shape, dtype and sharding) runs, so that a call
    runs the executable that the lowering compiled. The program is given the array's layout
    (`_order`), where its call or `lower` is given an array or a `jax.ShapeDtypeStruct` that has
    one."""

    def __init__(self, canonical: bool, doc: str):
        self.canonical, self.__doc__ = canonical, doc
        self.jit = jax.jit(functools.partial(_sums, canonical=canonical), static_argnames="order")

    def __call__(self, x: jax.Array, starts=None) -> jax.Array:
        program, args, kwargs = self._program(x, starts)
        return program(*args, **kwargs)

    def lower(self, x, starts=None):
        """Lowers the program that a call on `x` runs."""
        program, args, kwargs = self._program(x, starts)
        return program.lower(*args, **kwargs)

    def _program(self, x, starts) -> tuple:
        """The jitted program that sums `x` at `starts`, and its positional and keyword
        arguments."""
        sharding = None if isinstance(x, jax.core.Tracer) else getattr(x, "sharding", None)
        if (_narrow_float(x.dtype) and isinstance(sharding, NamedSharding)
                and len(sharding.device_set) > 1):  # fmt: skip
            program = _sharded_sums(sharding, x.ndim, self.canonical, _order(x))
            return program, (x, _starts(x.ndim, starts)), {}
        return self.jit, (x, starts), {"order": _order(x)}


def _order(x) -> tuple | None:
    """The order of the axes of `x`'s layout, major to minor, where `x` (an array or a
    `jax.ShapeDtypeStruct`) is of a narrow float dtype, has a layout and it is not row-major;
    else None. A TPU's default layout of a small array or of one whose minor axis is not of whole
    lanes is often not row-major."""
    layout = None
    if _narrow_float(x.dtype) and not isinstance(x, jax.core.Tracer):
        layout = getattr(getattr(x, "format", None), "layout", None)
    order = getattr(layout, "major_to_minor", None)
    return None if order is None or tuple(order) == tuple(range(x.ndim)) else tuple(order)


# Per float dtype, the exponent and mantissa masks, the sign bit and the quiet NaN of its bits: a
# TPU's programs that compute with the dtype flush its denormals to signed zero and make every
# NaN the quiet NaN, whatever its sign and payload; transfers keep every bit.
_CANONICAL = {
    jnp.dtype(jnp.bfloat16): (0x7F80, 0x007F, 0x8000, 0x7FC0),
    jnp.dtype(jnp.float32): (0x7F800000, 0x007FFFFF, 0x80000000, 0x7FC00000),
}


def _canonical(w, dtype) -> jax.Array:
    """Bits `w` (uint32) of elements of `dtype` with each denormal made signed zero and each NaN
    the quiet NaN, for the float dtypes of `_CANONICAL`; the integer ops that do it keep every
    other bit."""
    masks = _CANONICAL.get(jnp.dtype(dtype))
    if masks is None:
        return w
    exp, man, sign, nan = (np.uint32(m) for m in masks)
    e, m = w & exp, w & man
    w = jnp.where((e == 0) & (m != 0), w & sign, w)
    return jnp.where((e == exp) & (m != 0), nan, w)


def _sums(x: jax.Array, starts=None, canonical: bool = False, order=None) -> jax.Array:
    """`checksum` of `x`, or with `canonical`, `canonical_checksum`, for use inside a traced
    program. `order` is the order of the axes of `x`'s layout, major to minor (`_order`), None
    for row-major: on a TPU, an array whose layout is not as `order` says is copied into that
    layout first, by a copy that canonicalizes a narrow float's bits."""
    # A scalar is read by XLA: no kernel takes a rank 0 operand, and its reshape is a scalar op.
    if not _narrow_float(x.dtype) or x.ndim == 0:
        return _xla_sums(x, starts, canonical)
    if x.size == 0:
        return jnp.zeros(2, jnp.uint32)
    return _local_sums(x, _starts(x.ndim, starts), canonical, order)


def _starts(ndim: int, starts) -> jax.Array:
    """`starts` (an index per axis, or None for zeros) as uint32[ndim]."""
    return jnp.asarray([0] * ndim if starts is None else starts).astype(jnp.uint32)


def _narrow_float(dtype) -> bool:
    """Whether `dtype` is a float narrower than 32 bits that `_bit_sums` reads on a TPU. A v5p's
    XLA kernels convert every such float to f32 and back wherever they read one. Mosaic takes no
    float16 operand on a v5p, so a float16 array keeps XLA's reading (`_xla_sums`), whose bits
    are those the conversion leaves."""
    dtype = jnp.dtype(dtype)
    return jnp.issubdtype(dtype, jnp.floating) and dtype.itemsize < 4 and dtype != jnp.float16


def _xla_sums(x: jax.Array, starts, canonical: bool) -> jax.Array:
    """`_sums` in XLA's ops: exact on a CPU for every dtype, and on a TPU for the integers, the
    32-bit dtypes and none of the narrower floats."""
    w = _words(x)
    return _lanes(_canonical(w, x.dtype) if canonical else w, _position(x.shape, starts))


def _local_sums(x: jax.Array, starts: jax.Array, canonical: bool, order=None) -> jax.Array:
    """`_sums` of `x`, a narrow float array of one device (or a shard, in `shard_map`), at
    `starts` (uint32, one an axis), laid out as `order` says: on a TPU by `_bit_sums`, elsewhere
    by XLA."""
    return jax.lax.platform_dependent(
        x, starts,
        tpu=functools.partial(_bit_sums, canonical=canonical, order=order),
        default=functools.partial(_xla_sums, canonical=canonical),
    )  # fmt: skip


@functools.cache
def _sharded_sums(sharding: NamedSharding, ndim: int, canonical: bool, order=None):
    """The program that sums an array of rank `ndim` and `sharding` as `_sums` does, called as
    `(x, starts)` (uint32, one an axis): each device sums its shard at the shard's own starts, and
    the sums are summed over the mesh axes that shard `x`, so that no device gathers another's
    shard, each shard laid out as `order` says (`_sums`)."""
    spec = tuple(sharding.spec) + (None,) * (ndim - len(sharding.spec))
    names = [() if s is None else (s,) if isinstance(s, str) else tuple(s) for s in spec]
    summed = tuple(a for axes in names for a in axes)
    mesh = sharding.mesh

    def per_shard(x, starts):
        at = []
        for axes, n in zip(names, x.shape, strict=True):
            k = jnp.int32(0)
            for a in axes:
                k = k * mesh.shape[a] + jax.lax.axis_index(a)
            at.append(k.astype(jnp.uint32) * np.uint32(n))
        sums = _sums(x, starts + jnp.asarray(at, jnp.uint32), canonical, order)
        return jax.lax.psum(sums, summed) if summed else sums

    whole = PartitionSpec()
    return jax.jit(jax.shard_map(per_shard, mesh=mesh, in_specs=(PartitionSpec(*spec), whole),
                                 out_specs=whole))  # fmt: skip


checksum = _Checksum(False, """`x`'s checksum: uint32[2] of its elements' bits as they lie, the
    same for every sharding and layout of `x`, and equal to `checksum_host` of the same bytes (on
    a TPU, but for float16 and for a scalar of a float narrower than 32 bits: `_sums`). With
    `starts` (an index per axis), the checksum of `x` as the part of a larger array that begins at
    `starts`: the checksums of parts that tile an array sum, modulo 2**32, to the array's. Inside
    a traced program on a TPU, a narrow float array must be one device's or a shard in
    `shard_map` (jax partitions no Pallas kernel), and one that is the program's input in a
    layout other than row-major is copied by XLA first, which canonicalizes its bits.""")  # fmt: skip
canonical_checksum = _Checksum(True, """`checksum` of `x` with its denormals and NaNs
    canonicalized (`_canonical`) by integer ops on its exact bits: of its values as a TPU's
    programs that compute with them leave them, so that an array such a program made and the bits
    it was made from have one sum, on a TPU and on a CPU alike.""")  # fmt: skip

# The bytes of a block that `_bit_sums` reads into VMEM at a time (its next block is read while it
# sums one), a block's most columns, the columns of a chunk (of whole lanes where the block's
# columns are) and the elements of a 1-D array's chunk, the part of a block it sums at a time in
# vector registers.
_SUM_BLOCK_BYTES = 2 << 20
_SUM_COLS = 4096
_SUM_CHUNK_COLS = 512
_SUM_CHUNK = 4096
# The TensorCores that `_bit_sums`' blocks are split between: a megacore chip's two. A chip of one
# runs the second half of the grid after the first.
_SUM_CORES = 2


def _sum_blocks(shape: tuple, itemsize: int) -> tuple:
    """How `_bit_sums` reads an array of `shape` (of rank 1 or more): as (leading axes, rows,
    columns), a 1-D array as one row; a block's extent along the leading axes merged, the rows and
    the columns; and a chunk's rows and columns. A block's rows are whole tiles of the array in
    HBM or all of its rows."""
    if len(shape) == 1:
        (n,) = shape
        tc = min(1 << (n.bit_length() - 1), _SUM_BLOCK_BYTES // itemsize)
        tc = n if n <= _SUM_CHUNK else tc
        return ((), 1, n), (1, 1, tc), (1, min(tc, _SUM_CHUNK))
    *lead, rows, cols = shape
    tile = 8 * (4 // itemsize)
    tc = min(cols, _SUM_COLS)
    cw = math.gcd(tc, _SUM_CHUNK_COLS) if tc % 128 == 0 else tc
    row_bytes = -(-tc // 128) * 128 * itemsize
    if rows < tile:
        tr = ch = rows
        tb = max(1, min(math.prod(lead), _SUM_BLOCK_BYTES // (tile * row_bytes)))
    else:
        tr = min(rows // tile * tile, max(tile, _SUM_BLOCK_BYTES // row_bytes // tile * tile))
        ch = tile
        tb = max(1, min(math.prod(lead), _SUM_BLOCK_BYTES // (tr * row_bytes))) if tr == rows else 1
    return (tuple(lead), rows, cols), (tb, tr, tc), (ch, cw)


def _unravel(g, counts: tuple) -> tuple:
    """Block `g` (int32) of a grid of `counts` blocks, row-major, as its index along each axis."""
    _, nr, nc = (np.int32(n) for n in counts)
    return jax.lax.div(g, nr * nc), jax.lax.rem(jax.lax.div(g, nc), nr), jax.lax.rem(g, nc)


def _bit_sums_kernel(base_ref, x_ref, out_ref, *, mults, view, block, chunk, canonical):
    """Adds the lanes of the elements of each block `x_ref` (`_sum_blocks`) to this core's
    `out_ref`, per lane an element of a chunk. Each block is read through a view of it as unsigned
    integers, so that no vector op sees a float. `base_ref` holds the positions' term of the
    starts (int32)."""
    (lead, rows, cols), (tb, tr, tc), (ch, cw) = view, block, chunk
    counts = (-(-math.prod(lead) // tb), -(-rows // tr), -(-cols // tc))
    *lead_mults, m_r, m_c = mults
    core, step = pl.program_id(0), pl.program_id(1)
    g = core * pl.num_programs(1) + step

    @pl.when(step == 0)
    def _():
        out_ref[...] = jnp.zeros(out_ref.shape, out_ref.dtype)

    @pl.when(g < math.prod(counts))
    def _():
        bi, ri, ci = _unravel(g, counts)
        unsigned = jnp.dtype(f"uint{8 * x_ref.dtype.itemsize}")
        bits = x_ref if x_ref.ndim == 1 else x_ref.bitcast(unsigned)
        chunks = (tr // ch) * (tc // cw)

        def lead_row(j, acc):
            b = bi * tb + j
            # The positions' term of the leading axes, with the starts'.
            p0, at = base_ref[0], b
            for n, m in zip(reversed(lead), reversed(lead_mults), strict=True):
                p0 = p0 + jax.lax.rem(at, np.int32(n)) * np.uint32(m).view(np.int32)
                at = jax.lax.div(at, np.int32(n))
            p0 = p0.astype(jnp.uint32)
            # 0 for a row of the last block past the leading axes' end, else 1.
            keep = None if math.prod(lead) % tb == 0 else (b < math.prod(lead)).astype(jnp.uint32)

            def one_chunk(k, acc):
                r0 = 0 if tr == ch else pl.multiple_of(jax.lax.div(k, tc // cw) * ch, ch)
                c0 = 0 if tc == cw else pl.multiple_of(jax.lax.rem(k, tc // cw) * cw, cw)
                if x_ref.ndim == 1:
                    # Pallas bitcasts no 1-D ref: the loaded vector is bitcast instead.
                    w = jax.lax.bitcast_convert_type(x_ref[pl.ds(c0, cw)], unsigned)
                else:
                    w = bits[j, pl.ds(r0, ch), pl.ds(c0, cw)]
                w = w.astype(jnp.uint32)
                if canonical:
                    w = _canonical(w, x_ref.dtype)
                col = jax.lax.broadcasted_iota(jnp.uint32, w.shape, w.ndim - 1)
                col = col + (ci * tc + c0).astype(jnp.uint32)
                p = p0 + col * m_c
                valid = col < cols if cols % tc else None
                if w.ndim == 2:
                    row = jax.lax.broadcasted_iota(jnp.uint32, w.shape, 0)
                    row = row + (ri * tr + r0).astype(jnp.uint32)
                    p = p + row * m_r
                    if rows % tr:
                        valid = row < rows if valid is None else valid & (row < rows)
                lane0, lane1 = _mixed(w, _fmix32(p))
                if valid is not None:
                    lane0, lane1 = jnp.where(valid, lane0, 0), jnp.where(valid, lane1, 0)
                if keep is not None:
                    lane0, lane1 = lane0 * keep, lane1 * keep
                return acc[0] + lane0, acc[1] + lane1

            # Two chunks at a time, or a block's rows of one chunk each eight at a time, so that
            # the hashes' chains of dependent ops interleave.
            return jax.lax.fori_loop(0, chunks, one_chunk, acc, unroll=min(chunks, 2))

        zeros = jnp.zeros(out_ref.shape[2:], jnp.uint32)
        unroll = min(tb, 8) if chunks == 1 else 1
        acc = jax.lax.fori_loop(0, tb, lead_row, (zeros, zeros), unroll=unroll)
        out_ref[0, 0] += acc[0]
        out_ref[0, 1] += acc[1]


def _bit_sums(x: jax.Array, starts: jax.Array, canonical: bool, order=None, interpret=False):
    """`_xla_sums` of `x`, an array (of rank 1 or more) of floats narrower than 32 bits on one
    TPU, at `starts` (uint32, one an axis), by a Pallas kernel (`_bit_sums_kernel`) that reads `x`
    in blocks through a view of each as unsigned integers: XLA's own bitcast of such floats to
    integers unpacks them to f32 on a TPU. A Pallas kernel takes its operand row-major, so `x` is
    taken with its axes in the order of its layout, major to minor (`order`, None for row-major):
    a transpose that XLA makes a bitcast. Leading axes are merged, which leaves the layout in HBM
    as it is. The chip's TensorCores each sum half of the blocks. `interpret` runs the kernel in
    Pallas's interpreter (off TPU)."""
    order = tuple(range(x.ndim)) if order is None else order
    x = jnp.transpose(x, order)
    mults = (0,) * (x.ndim == 1) + tuple(_AXIS[a] for a in order)
    base = sum((starts[a] + 1) * np.uint32(_AXIS[a]) for a in order)
    base = jax.lax.bitcast_convert_type(jnp.asarray(base, jnp.uint32), jnp.int32).reshape(1)
    view, block, chunk = _sum_blocks(x.shape, x.dtype.itemsize)
    (lead, rows, cols), (tb, tr, tc) = view, block
    counts = (-(-math.prod(lead) // tb), -(-rows // tr), -(-cols // tc))
    steps = -(-math.prod(counts) // _SUM_CORES)
    acc = chunk[1:] if x.ndim == 1 else chunk
    acc_at = (0,) * len(acc)

    def x_index(core, step, base_ref):
        g = jnp.minimum(core * steps + step, math.prod(counts) - 1)
        bi, ri, ci = _unravel(g, counts)
        return (ci,) if x.ndim == 1 else (bi, ri, ci)

    kernel = functools.partial(_bit_sums_kernel, mults=tuple(np.uint32(m) for m in mults),
                               view=view, block=block, chunk=chunk, canonical=canonical)  # fmt: skip
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(_SUM_CORES, steps),
            in_specs=[pl.BlockSpec((tc,) if x.ndim == 1 else block, x_index)],
            out_specs=pl.BlockSpec((1, 2, *acc), lambda core, step, base_ref: (core, 0, *acc_at)),
        ),
        out_shape=jax.ShapeDtypeStruct(
            (_SUM_CORES, 2, *acc), jnp.uint32, manual_axis_type=jax.typeof(x).mat
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        interpret=interpret,
        name="bit_sums",
    )
    out = _on_target(call, base, x if x.ndim == 1 else x.reshape(-1, rows, cols))
    return jnp.sum(out.reshape(_SUM_CORES, 2, -1), axis=(0, 2), dtype=jnp.uint32)


def _on_target(fn, *args) -> jax.Array:
    """`fn(*args)` (of one output), traced again where it is lowered, under an abstract mesh whose
    device is the program's: a Pallas kernel's TPU lowering reads the TPU's version from the
    abstract mesh's device, and else from the process's default device, a CPU where a program
    for a TPU is compiled on a CPU host."""
    (out_aval,) = jax.make_jaxpr(fn)(*args).out_avals
    return _on_target_p.bind(*args, fn=fn, out_aval=out_aval)


def _on_target_lowering(ctx, *args, fn, out_aval):
    """`_on_target_p`'s lowering: `fn` traced and lowered under the abstract mesh with the device
    of the module's backend, the client of the devices that the program is compiled for (jax
    lowers a program of one device with no device assignment). A client's devices are all of one
    kind. `fn` is traced here, not where `_on_target` is called, since each equation is lowered
    under the abstract mesh it was traced under."""
    mesh = jax.sharding.get_abstract_mesh()
    backend = ctx.module_context.get_backend(optional=True)
    if backend is not None:
        d = backend.devices()[0]
        # Only a TPU device has `num_cores`; a CPU's lowers the kernel for Pallas's interpreter.
        device = AbstractDevice(d.device_kind, getattr(d, "num_cores", None), d.platform)
        mesh = mesh.update(abstract_device=device)
    with jax.sharding.use_abstract_mesh(mesh):
        return mlir.lower_fun(fn, multiple_results=False)(ctx, *args)


_on_target_p = Primitive("on_target")
_on_target_p.def_impl(lambda *args, fn, out_aval: fn(*args))
_on_target_p.def_abstract_eval(lambda *avals, fn, out_aval: out_aval)
mlir.register_lowering(_on_target_p, _on_target_lowering, cacheable=False)


def element_sums(words: jax.Array, index: list, valid: jax.Array) -> jax.Array:
    """The part of an array's checksum that some of its elements make: uint32[2], the lanes of
    the elements of bits `words` (uint32, one per element) at the logical indices `index` (one
    uint32 array per axis, each of `words`' shape), those where `valid` holds. For use inside a
    traced program."""
    assert len(index) <= len(_AXIS), len(index)
    p = jnp.zeros(words.shape, jnp.uint32)
    for i, mult in zip(index, _AXIS, strict=False):
        p = p + (i.astype(jnp.uint32) + 1) * np.uint32(mult)
    return _lanes(words, _fmix32(p), valid)


def checksum_host(x: np.ndarray, starts=None) -> np.ndarray:
    """`checksum` of a host array, computed with numpy; equal to the device result."""
    bits = x.dtype.itemsize * 8
    unsigned = {8: np.uint8, 16: np.uint16, 32: np.uint32}.get(bits)
    if unsigned is None:
        raise ValueError(f"no checksum for {x.dtype}")
    w = np.ascontiguousarray(x).view(unsigned).astype(np.uint32)
    p = np.zeros(x.shape, np.uint32)
    for axis, mult in enumerate(_AXIS[: x.ndim]):
        shape = [1] * x.ndim
        shape[axis] = x.shape[axis]
        first = 1 + (0 if starts is None else int(starts[axis]))
        idx = np.arange(first, first + x.shape[axis], dtype=np.uint32).reshape(shape)
        p = p + idx * np.uint32(mult)
    with np.errstate(over="ignore"):
        p = _fmix32(p)
        lane0 = _fmix32(w ^ p)
        lane1 = _fmix32((w * _SEED1) ^ (p >> np.uint32(16) | p << np.uint32(16)))
        return np.array([lane0.sum(dtype=np.uint32), lane1.sum(dtype=np.uint32)], np.uint32)
