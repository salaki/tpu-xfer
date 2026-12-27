"""Experimental backends of tpu_xfer_jax. `import tpu_xfer_jax` does not import this module, and
no agent moves bytes through a backend of it unless its caller adds one (`Agent.add_backend`).

- `JaxTransferBackend`, the `jax_transfer` backend: a peer's device memory into this process's,
  HBM to HBM, through a jax transfer server.

The backend depends on `jax.experimental.transfer`, an experimental JAX API: jax's API
compatibility policy lets anything in `jax.experimental` change or go in any release without
warning, and jax documents this module by its docstrings alone. The backend also poisons a failed
connection with `TransferConnection._poison_connection`, a private method of jaxlib's. So the
module imports only with exactly the jax and jaxlib of `tpu_xfer_jax.PINS` installed
(`check_versions`), and those pins move only once the backend's tests pass on the new release.
"""

import concurrent.futures
import datetime
import importlib.metadata
import json
import math
import sys
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import transfer
from jax.sharding import SingleDeviceSharding

from tpu_xfer_jax import PINS, _offsets, _read_words, _write_words, checksum


def check_versions() -> None:
    """Raises ImportError, naming each package's installed and required version, unless the
    installed jax and jaxlib are exactly `PINS`'s."""
    wrong = []
    for name in ("jax", "jaxlib"):
        try:
            got = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            got = "none"
        if got != PINS[name]:
            wrong.append(f"{name} {got} is installed where {PINS[name]} is required")
    if wrong:
        raise ImportError(
            "tpu_xfer_jax.experimental uses jax.experimental.transfer, an experimental JAX API, "
            "with exact versions only: " + "; ".join(wrong)
        )


check_versions()

# A transfer server's TCP streams to each peer, the copies it keeps in flight and the bytes of
# each. jaxlib registers 2 x copies x bytes of host memory for the server's DMA as it starts
# (16 GiB at these), held for the life of the process.
TRANSPORTS = 16
PARALLEL_COPIES = 32
TRANSFER_BYTES = 256 << 20
# The threads a backend's pulls run on: a pull holds one until it lands or fails.
PULLS = 64
# How often a backend sweeps its expired arms and its long idle connections.
SWEEP_EVERY_S = 1.0
# How long a backend keeps a connection no batch uses: a peer gone this long has likely ended,
# and a live one is connected to again at its next pull.
IDLE_CONNECTION_S = 300.0
# The low 40 bits of a sweep's throwaway arm's uuid, the sweep's count in the bits above: an
# agent's uuids are random, so one takes a sweep's at odds of 2**-64.
_SWEEP_UUID = (0xFFFF << 24) | 0xFFFFFF


def _when(deadline: float) -> datetime.datetime:
    """The wall-clock time of `deadline`, a `time.monotonic()` instant, as jax's transfer calls
    take a timeout."""
    return datetime.datetime.now() + datetime.timedelta(seconds=deadline - time.monotonic())


def _nbytes(array) -> int:
    """The bytes of `array`, an array or a `jax.ShapeDtypeStruct`."""
    return math.prod(array.shape) * jnp.dtype(array.dtype).itemsize


def _words(array) -> bool:
    """Whether `array`, an array or a `jax.ShapeDtypeStruct`, is of words: 1-D uint32."""
    return len(array.shape) == 1 and jnp.dtype(array.dtype) == jnp.uint32


def _lanes(x) -> tuple:
    return tuple(int(v) for v in np.asarray(x))


def _refused(moves) -> str | None:
    """Why the backend cannot make `moves`, or None. Each move pulls one lent descriptor whole,
    into the whole of its destination's region or into a part of a region of words (1-D uint32)
    that holds its array."""
    seen = set()
    for src, dst in moves:
        if src.offset != 0 or src.uuid in seen:
            return ("a lent descriptor lands whole in one destination descriptor: jax's transfer "
                    "server pulls an arm whole, once")  # fmt: skip
        seen.add(src.uuid)
        array = dst.owner.array
        whole = (dst.offset, dst.nbytes) == (0, _nbytes(array))
        part = (isinstance(array, jax.Array) and _words(array) and dst.offset % 4 == 0
                and dst.nbytes % 4 == 0)  # fmt: skip
        if not (whole or part):
            return (f"a lend lands in part of a region only of words (1-D uint32) that holds its "
                    f"array, not of a {array.dtype} {type(array).__name__} of shape "
                    f"{array.shape}")  # fmt: skip
    return None


class _Batch:
    """A batch's pulls not yet ended (`left`), its stop, the errors of the pulls that failed, and
    the moves whose bits landed with a checksum other than their source's, `(move, expected,
    got)` each."""

    def __init__(self, n: int, completion, deferred: bool):
        self.left, self.completion, self.deferred = n, completion, deferred
        self.stop = threading.Event()
        self.failed, self.corrupt = [], []


class JaxTransferBackend:
    """The `jax_transfer` backend: reads a peer's device regions into this process's, HBM to HBM,
    through a jax transfer server (`jax.experimental.transfer`) of `client`, the client of the
    devices it moves. The server listens on `host`, an address of this host that peers reach,
    with `transports` TCP streams to each peer and `parallel_copies` copies of `transfer_bytes`
    in flight.

    A source lends through it. It registers device regions bound to the backend
    (`Agent.register_device(array, backend="jax_transfer")`), grants a peer a read of descriptors
    lent through it (`Agent.expose_pending(sizes, via="jax_transfer")`), and binds each
    descriptor to a span of such a region (`Agent.land`). The lend arms the span on the server
    under the descriptor's uuid, for one pull until the grant's deadline, with the device checksum
    of the armed bits (`tpu_xfer_jax.checksum`), taken as it arms them. The span is armed as the
    region's array itself where it is all of the region, else as a copy of its words cut on the
    device, which only a region of words (1-D uint32) lends.

    A reader adds a backend of its own and requests the grant (`tpu_xfer.Remote(peer, grant)`)
    into descriptors of regions bound to its backend: one batch, each of whose moves pulls one
    lent descriptor whole, with the source's checksum, onto the destination region's device. A
    move fills either the whole of a region, whose array the landed array replaces, of the
    region's shape and dtype (a region registered as a `jax.ShapeDtypeStruct` holds the struct
    until then), or a part of a region of words, written in place by a program that donates the
    region's array. Before the landed bits go in the region, their checksum is checked against
    the source's: a mismatch fails the read with an `IntegrityError` naming the source descriptor.
    A deferred request (`verify="deferred"`) puts the bits in their region unchecked instead, and
    its report gives the checksum each was lent with (`armed_sums`) beside the one it landed with.
    Each move's checksum where it landed is reported too, of a region of words as words at their
    word index in the region, else as the array's `checksum`, so that the descriptors' own device
    sums are checked as well.

    Pulls run on `pulls` threads, each bounded by its batch's deadline: one still waiting then has
    its connection poisoned, which fails it. A batch's pulls from a peer share one connection.
    Once they have all landed, the connection is kept idle for a later batch's pulls from the peer
    (for `IDLE_CONNECTION_S`), and each new connection comes with a spare, left idle. A pull that
    fails poisons its connection, which fails the batch's other pulls on it, and is logged with
    its error; the batch fails, and later batches connect again. A cancel poisons the batch's
    connections.

    jaxlib's server takes no arm back, and drops an expired arm only as it takes the next one: a
    thread of the backend's takes a throwaway arm with a past deadline every `SWEEP_EVERY_S` once
    one of its arms has expired. So a descriptor withdrawn, or of a grant ended, stays pullable,
    with the bytes it was lent with, until its deadline, and its armed array is held until then: a
    region's array lent whole must not be donated meanwhile, and the same descriptor is not lent
    again until then."""

    name = "jax_transfer"
    pairs = ()
    reads = (("device", "device"),)

    def __init__(self, client, host: str, transports: int = TRANSPORTS,
                 parallel_copies: int = PARALLEL_COPIES, transfer_bytes: int = TRANSFER_BYTES,
                 pulls: int = PULLS):  # fmt: skip
        self.device = client.local_devices()[0]
        self.server = transfer.start_transfer_server(
            client, f"{host}:0", [f"{host}:0"] * transports, parallel_copies, transfer_bytes
        )
        self.address = self.server.address()
        self._lock = threading.Lock()
        # The deadline (time.monotonic()) of each arm by its uuid, until a sweep drops it.
        self._arms: dict[int, float] = {}
        # Each batch's connection to each address it pulls from, by (batch id, address).
        self._conns: dict[tuple, transfer.TransferConnection] = {}
        # Per address, the idle connections, each with when it went idle (time.monotonic()).
        self._idle: dict[str, list[tuple[transfer.TransferConnection, float]]] = {}
        # The batches whose pulls run, by id.
        self._batches: dict[int, _Batch] = {}
        # Held by each write of a move into part of a region, whose program donates the region's
        # array: a batch's moves into one region land on threads of their own.
        self._writes = threading.Lock()
        # The connections made, spares among them; the sweeps that took a throwaway arm; the
        # connections poisoned.
        self.connects = self.sweeps = self.poisoned = 0
        self._pulls = concurrent.futures.ThreadPoolExecutor(
            pulls, thread_name_prefix="tpu-xfer-jax-transfer-pull"
        )
        self._closed = threading.Event()
        self._sweeper = threading.Thread(
            target=self._sweep_every, daemon=True, name="tpu-xfer-jax-transfer-sweep"
        )
        self._sweeper.start()

    # The agent's backend protocol (`tpu_xfer.Agent.add_backend`). The backend keeps nothing of a
    # region but what a lend arms.

    def register(self, info: dict) -> None:
        """Ignores the region: the backend keeps nothing of a region but what a lend arms."""

    def deregister(self, info: dict) -> None:
        """Ignores the region: the backend keeps nothing of a region but what a lend arms."""

    def lend(self, uuid: int, span, timeout_s: float) -> None:
        """Arms the span's array, or part of it, with its device checksum on jax's transfer server
        under `uuid`, until `timeout_s` seconds have passed."""
        deadline = time.monotonic() + timeout_s
        array = span.owner.array
        if not isinstance(array, jax.Array):
            raise TypeError("a region lends only once an array has landed in it")
        if (span.offset, span.nbytes) == (0, array.nbytes):
            armed = array
        elif _words(array) and span.offset % 4 == 0 and span.nbytes % 4 == 0:
            dtype, x64 = _offsets(array.shape[0])
            with x64:
                armed = _read_words(array, dtype(span.offset // 4), span.nbytes // 4)
        else:
            raise ValueError(f"part of a region is lent only of words (1-D uint32), not of a "
                             f"{array.dtype} array of shape {array.shape}")  # fmt: skip
        summed = checksum(armed)
        with self._lock:
            until = self._arms.get(uuid)
            if until is not None:
                raise ValueError(f"uuid {uuid} is armed for {until - time.monotonic():.1f} s more: "
                                 "jax's transfer server takes no arm back")  # fmt: skip
            self._arms[uuid] = deadline
        self.server.await_pull(uuid, [armed, summed], timeout=_when(deadline))

    def unlend(self, uuid: int) -> None:
        """Does nothing: jax's transfer server takes no arm back, so the arm lasts until its deadline
        (`sweep` drops it)."""

    def post(self, batch, completion) -> None:
        """Queues one pull for each move of the batch, or ends the batch at once if a move is
        refused or it has none."""
        refused = _refused(batch.moves)
        if refused is not None:
            completion.done(error=refused)
            return
        if not batch.moves:
            completion.done()
            return
        deadline = time.monotonic() + batch.timeout_s
        b = _Batch(len(batch.moves), completion, batch.deferred)
        with self._lock:
            self._batches[batch.id] = b
        for i, (src, dst) in enumerate(batch.moves):
            self._pulls.submit(self._move, batch.id, b, i, src, dst, deadline)

    def cancel(self, batch_id: int) -> None:
        """Stops the pulls of a batch."""
        with self._lock:
            b = self._batches.get(batch_id)
        if b is not None:
            b.stop.set()
            self._forget(batch_id)

    def close(self) -> bool:
        """Ends the backend's threads, once its pulls running have ended. The agent calls it at the
        interpreter's exit, once the backend's batches have ended. jax offers no stop of the
        server, which goes with the process."""
        self._closed.set()
        self._sweeper.join()
        self._pulls.shutdown()
        return True

    # The pulls.

    def _move(self, batch_id: int, b: _Batch, i: int, src, dst, deadline: float) -> None:
        """Pulls move `i` of batch `batch_id`, the lend `src` into `dst`, by `deadline`; checks it
        against its source's checksum and puts it in its region, or of a deferred batch puts it
        there and reports the two checksums."""
        try:
            buf = dst.owner
            (device,) = buf.array.sharding.device_set
            on = SingleDeviceSharding(device)
            whole = (dst.offset, dst.nbytes) == (0, _nbytes(buf.array))
            if whole:
                shape, dtype = buf.array.shape, buf.array.dtype
            else:
                shape, dtype = (dst.nbytes // 4,), jnp.uint32
            specs = [jax.ShapeDtypeStruct(shape, dtype, sharding=on),
                     jax.ShapeDtypeStruct((2,), jnp.uint32, sharding=on)]  # fmt: skip

            def pull(conn):
                return jax.block_until_ready(conn.pull(src.uuid, specs, timeout=_when(deadline)))

            x, lent = self._bounded((batch_id, src.address), src.uuid, deadline, b.stop, pull)
            lent = _lanes(lent)
            if b.deferred:
                # Landed unchecked: the agent reports the lend's checksum beside the landed one.
                landed = self._put(buf, dst, x, None, whole)
                b.completion.armed_sum(i, self._armed_where_landed(dst, x, lent, landed))
                b.completion.device_summed(i, landed)
                b.completion.landed(dst.nbytes)
            elif lent != (got := _lanes(checksum(x))):
                with self._lock:
                    b.corrupt.append((i, lent, got))
            else:
                b.completion.device_summed(i, self._put(buf, dst, x, got, whole))
                b.completion.landed(dst.nbytes)
        except Exception as e:  # noqa: BLE001 - fails the batch, which fails its request
            with self._lock:
                b.failed.append(f"{type(e).__name__}: {e}")
        self._settle(batch_id, b)

    @staticmethod
    def _armed_where_landed(dst, x: jax.Array, lent: tuple, landed: tuple) -> tuple:
        """The checksum `lent`, which a lend is armed with, of its words at index 0, as the
        words of `x` would have it at the index of `dst` in its region, where `landed` is their
        checksum: the checksum weighs a word by its index, so two taken at other indices differ
        for the same words. `lent` itself if the words of `x` do not have it, and for a
        destination at index 0, where the two are comparable as they are."""
        if dst.offset == 0 or _lanes(checksum(x)) != lent:
            return lent
        return landed

    def _put(self, buf, dst, x: jax.Array, got: tuple, whole: bool) -> tuple:
        """Puts `x`, landed for `dst`, in `dst`'s region (whose owner is `buf`): in place of its
        array if `x` is all of it, of checksum `got` (taken of `x` once it has landed if `got` is
        None), else written into its words. The checksum of `x` where it landed."""
        if whole:
            buf.array = x
            return got if got is not None else _lanes(checksum(x))
        dtype, x64 = _offsets(buf.array.shape[0])
        with self._writes, x64:
            at = jnp.array([dst.offset // 4], dtype)
            buf.array, (summed,) = _write_words(buf.array, (x,), at, (x.shape,))
        return _lanes(summed)

    def _settle(self, batch_id: int, b: _Batch) -> None:
        """Counts one of `b`'s pulls ended, and ends the batch with its last."""
        with self._lock:
            b.left -= 1
            if b.left:
                return
            del self._batches[batch_id]
        if b.stop.is_set():
            b.completion.done(cancelled=True)
        elif b.corrupt or b.failed:
            self._forget(batch_id)
            if b.corrupt:
                b.completion.done(integrity=min(b.corrupt))
            else:
                b.completion.done(error=b.failed[0])
        else:
            self._keep_idle(batch_id)
            b.completion.done()

    def _bounded(self, key: tuple, uuid: int, deadline: float, stop: threading.Event, run):
        """`run(conn)` on batch `key[0]`'s connection to address `key[1]`, its connection poisoned
        at `deadline` if it still runs then: jax's own timeout of a pull does not end its wait for
        an arm that never comes. A failure, of the pull of `uuid`, poisons the connection, is
        logged and lets the connection go. Raises, running nothing, once `stop` is set: the check
        and the connection's taking are one step under the lock, so that `_forget` after the stop
        poisons every connection a pull of the batch runs on."""
        with self._lock:
            if stop.is_set():
                raise RuntimeError(f"batch {key[0]}'s pulls were stopped")
            conn = self._take(key)
        poisoned = threading.Event()

        def poison():
            poisoned.set()
            self._poison(conn)

        timer = threading.Timer(max(0.0, deadline - time.monotonic()), poison)
        timer.daemon = True
        timer.start()
        try:
            out = run(conn)
        except Exception as e:
            timer.cancel()
            timer.join()
            at_deadline = poisoned.is_set()
            if not at_deadline:
                poison()
            self._drop(key, conn)
            failed = {"batch": key[0], "address": key[1], "uuid": uuid,
                      "at_deadline": at_deadline, "error": f"{type(e).__name__}: {e}"}  # fmt: skip
            print(f"tpu_xfer_jax: a pull failed: {json.dumps(failed)}", file=sys.stderr,
                  flush=True)  # fmt: skip
            raise
        # Joined, the timer has either poisoned the connection or never will.
        timer.cancel()
        timer.join()
        if poisoned.is_set():
            self._drop(key, conn)
        return out

    # The connections.

    def _take(self, key: tuple) -> transfer.TransferConnection:
        """Batch `key[0]`'s connection to address `key[1]`, taken now if it has none: the latest
        idle one to the address, else a new one, with a spare left idle beside it. Called with
        `_lock` held."""
        conn = self._conns.get(key)
        if conn is not None:
            return conn
        idle = self._idle.get(key[1])
        if idle:
            conn = idle.pop()[0]
        else:
            # A connect returns at once and its sockets come up in the background, so a later
            # batch that takes the spare finds its handshakes done, off its path.
            conn = self.server.connect(key[1])
            spare = self.server.connect(key[1])
            self._idle.setdefault(key[1], []).append((spare, time.monotonic()))
            self.connects += 2
        self._conns[key] = conn
        return conn

    def _poison(self, conn: transfer.TransferConnection) -> None:
        conn._poison_connection()
        with self._lock:
            self.poisoned += 1

    def _drop(self, key: tuple, conn: transfer.TransferConnection) -> None:
        with self._lock:
            if self._conns.get(key) is conn:
                del self._conns[key]

    def _forget(self, batch_id: int) -> None:
        """Lets batch `batch_id`'s connections go, poisoned, which fails its pulls still running on
        them."""
        with self._lock:
            keys = [k for k in self._conns if k[0] == batch_id]
            conns = [self._conns.pop(k) for k in keys]
        for conn in conns:
            self._poison(conn)

    def _keep_idle(self, batch_id: int) -> None:
        """Makes batch `batch_id`'s connections idle, for later batches' pulls from their
        addresses: every pull of the batch has landed, so none runs on them."""
        now = time.monotonic()
        with self._lock:
            for key in [k for k in self._conns if k[0] == batch_id]:
                self._idle.setdefault(key[1], []).append((self._conns.pop(key), now))

    # The arms.

    def armed(self) -> int:
        """The arms not yet dropped by a sweep."""
        with self._lock:
            return len(self._arms)

    def sweep(self) -> int:
        """Drops the arms past their deadline: once any is, takes a throwaway arm with a past
        deadline, which makes the server drop every expired arm. Returns how many expired. Lets go
        of the connections idle past `IDLE_CONNECTION_S`."""
        now = time.monotonic()
        with self._lock:
            expired = [u for u, d in self._arms.items() if d <= now]
            for u in expired:
                del self._arms[u]
            for address, idle in list(self._idle.items()):
                idle[:] = [(c, t) for c, t in idle if now - t < IDLE_CONNECTION_S]
                if not idle:
                    del self._idle[address]
        if expired:
            x = jax.device_put(np.zeros(1024, np.float32), self.device)
            uuid = ((self.sweeps & 0xFFFFFF) << 40) | _SWEEP_UUID
            self.server.await_pull(uuid, [x], timeout=_when(now - 1.0))
            self.sweeps += 1
        return len(expired)

    def _sweep_every(self) -> None:
        while not self._closed.wait(SWEEP_EVERY_S):
            self.sweep()
