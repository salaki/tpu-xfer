"""Distributed transfer primitives: broadcast to many hosts, scatter and many-to-many, built from
the agent's grants and reads, with no runtime of their own. The Rust module is `tpu_xfer::dist`;
this is its mirror, with the same names and the same behaviour.

Values (`Chunks`, `PeerSpec`, `Tree`, `Layout`, `Read`, `RelayParams`, `RelayInfo`, `BroadcastOpts`)
are dataclasses with `to_dict`/`from_dict` and `to_bytes`/`from_bytes` (JSON), the encoding
the caller's channel carries. A `Relay` event, a `Broadcast` order, a report and a snapshot travel
the same way, as dicts whose `kind` names the variant (see the Rust docs for each), durations as
seconds and bytes as hex.

    layout = Layout(chunks, peers, Tree.fan_out(len(peers), 2), fan_out=2)
    layout.add_peer(PeerSpec("late", meta=meta, place=["z0", "r1", "h4"]))  # the reads it adds

A call that waits (`Relay.wait`, `Relay.close`, `Exchange.run`) runs with the GIL released.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar

from tpu_xfer import Agent, DescList, Error, Grant, Invalid, Peer, Remote, Revoked, _native

DEFAULT_CHUNK_BYTES = 128 << 20

log = logging.getLogger(__name__)

Event = dict[str, Any]
Order = dict[str, Any]


def _dumps(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode()


class _Value:
    """The JSON encoding of a value that travels on the caller's channel: `to_dict` and `_build`
    give a value's fields, and the Rust side checks every value read back."""

    _kind: ClassVar[str] = ""

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def _build(cls, d: dict[str, Any]):
        raise NotImplementedError

    @classmethod
    def from_dict(cls, d: dict[str, Any]):
        """The value `d` encodes; `Invalid` for a dict that is not one."""
        if not cls._kind:
            raise NotImplementedError
        checked = _native.dist_validate(cls._kind, json.dumps(d).encode())
        return cls._build(json.loads(checked))

    def to_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), separators=(",", ":")).encode()

    @classmethod
    def from_bytes(cls, b: bytes):
        try:
            d = json.loads(b)
        except ValueError as e:
            raise Invalid(f"a {cls.__name__}: {e}") from e
        return cls.from_dict(d)


@dataclass(frozen=True)
class Chunks(_Value):
    """The payload's chunk grid, the same on every node."""

    _kind: ClassVar[str] = "chunks"
    lens: list[int]
    content: str = ""

    @staticmethod
    def even(total: int, chunk_bytes: int = DEFAULT_CHUNK_BYTES, content: str = "") -> Chunks:
        return Chunks._build(json.loads(_native.dist_chunks_even(total, chunk_bytes, content)))

    def to_dict(self) -> dict[str, Any]:
        return {"lens": list(self.lens), "content": self.content}

    @classmethod
    def _build(cls, d: dict[str, Any]) -> Chunks:
        return cls(list(d["lens"]), d["content"])

    def count(self) -> int:
        return len(self.lens)

    def total(self) -> int:
        return sum(self.lens)

    def window(self, i: int) -> tuple[int, int]:
        """Chunk `i`'s byte range `[start, end)` in the payload."""
        start = sum(self.lens[:i])
        return start, start + self.lens[i]

    def missing(self, have: list[int]) -> list[int]:
        held = set(have)
        return [i for i in range(len(self.lens)) if i not in held]


@dataclass(frozen=True)
class PeerSpec(_Value):
    _kind: ClassVar[str] = "peer"
    id: str
    meta: bytes = b""
    place: list[str] = field(default_factory=list)
    have: list[int] = field(default_factory=list)
    leaf_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "meta": self.meta.hex(),
            "place": list(self.place),
            "have": list(self.have),
            "leaf_only": self.leaf_only,
        }

    @classmethod
    def _build(cls, d: dict[str, Any]) -> PeerSpec:
        meta = bytes.fromhex(d["meta"])
        return cls(d["id"], meta, list(d["place"]), list(d["have"]), d["leaf_only"])


@dataclass(frozen=True)
class Tree(_Value):
    _kind: ClassVar[str] = "tree"
    parent: list[int | None]

    def to_dict(self) -> dict[str, Any]:
        return {"parent": list(self.parent)}

    @classmethod
    def _build(cls, d: dict[str, Any]) -> Tree:
        return cls(list(d["parent"]))

    @staticmethod
    def chain(n: int) -> Tree:
        return Tree._build(json.loads(_native.dist_tree("chain", n, 0)))

    @staticmethod
    def star(n: int) -> Tree:
        return Tree._build(json.loads(_native.dist_tree("star", n, 0)))

    @staticmethod
    def fan_out(n: int, k: int) -> Tree:
        return Tree._build(json.loads(_native.dist_tree("fan_out", n, k)))

    @staticmethod
    def host_first(peers: list[PeerSpec], k: int) -> Tree:
        listed = json.dumps([p.to_dict() for p in peers]).encode()
        return Tree._build(json.loads(_native.dist_host_first(listed, k)))

    @staticmethod
    def grouped(peers: list[PeerSpec], k: int) -> Tree:
        listed = json.dumps([p.to_dict() for p in peers]).encode()
        return Tree._build(json.loads(_native.dist_grouped(listed, k)))

    def children(self, i: int) -> list[int]:
        return [j for j, parent in enumerate(self.parent) if parent == i]

    def depth(self, i: int) -> int:
        depth = 0
        while (i := self.parent[i]) is not None:
            depth += 1
        return depth

    def height(self) -> int:
        return max((self.depth(i) for i in range(len(self.parent))), default=0)


@dataclass(frozen=True)
class Read(_Value):
    """Peer `reader` reads `chunks` from peer `source`."""

    _kind: ClassVar[str] = "read"
    reader: int
    source: int
    chunks: list[int]

    def to_dict(self) -> dict[str, Any]:
        return {"reader": self.reader, "source": self.source, "chunks": list(self.chunks)}

    @classmethod
    def _build(cls, d: dict[str, Any]) -> Read:
        return cls(d["reader"], d["source"], list(d["chunks"]))


@dataclass
class Layout(_Value):
    """The topology of a broadcast: the grid, the peers, who reads from whom."""

    _kind: ClassVar[str] = "layout"
    chunks: Chunks
    peers: list[PeerSpec]
    tree: Tree
    fan_out: int

    def __post_init__(self) -> None:
        _native.dist_validate("layout", self.to_bytes())

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunks": self.chunks.to_dict(),
            "peers": [p.to_dict() for p in self.peers],
            "tree": self.tree.to_dict(),
            "fan_out": self.fan_out,
        }

    @classmethod
    def _build(cls, d: dict[str, Any]) -> Layout:
        peers = [PeerSpec._build(p) for p in d["peers"]]
        return cls(Chunks._build(d["chunks"]), peers, Tree._build(d["tree"]), d["fan_out"])

    def _adopt(self, other: Layout) -> None:
        self.chunks, self.peers, self.tree, self.fan_out = (
            other.chunks,
            other.peers,
            other.tree,
            other.fan_out,
        )

    def reads(self) -> list[Read]:
        return [Read._build(r) for r in json.loads(_native.dist_layout_reads(self.to_bytes()))]

    def add_peer(self, p: PeerSpec, starved: Sequence[int] = ()) -> list[Read]:
        """Adds `p` as the last peer and re-attaches `starved`; returns the reads that are new."""
        out = json.loads(_native.dist_layout_add_peer(self.to_bytes(), p.to_bytes(), list(starved)))
        self._adopt(Layout._build(out["layout"]))
        return [Read._build(r) for r in out["reads"]]

    def remove(self, id: str) -> list[int]:
        """Drops the peer `id`; returns the peers that read from it, now without a source."""
        out = json.loads(_native.dist_layout_remove(self.to_bytes(), id))
        self._adopt(Layout._build(out["layout"]))
        return out["starved"]


@dataclass(frozen=True)
class RelayParams(_Value):
    _kind: ClassVar[str] = "relay_params"
    id: str
    peer: str
    role: dict[str, Any]  # {"kind": "node"} or {"kind": "root", "root": "held" | "pending"}
    chunks: Chunks
    have: list[int] = field(default_factory=list)
    deadline: float = 3600.0
    stall: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "peer": self.peer,
            "role": dict(self.role),
            "chunks": self.chunks.to_dict(),
            "have": list(self.have),
            "deadline": self.deadline,
            "stall": self.stall,
        }

    @classmethod
    def _build(cls, d: dict[str, Any]) -> RelayParams:
        chunks = Chunks._build(d["chunks"])
        return cls(
            d["id"], d["peer"], d["role"], chunks, list(d["have"]), d["deadline"], d.get("stall")
        )


@dataclass(frozen=True)
class RelayInfo(_Value):
    _kind: ClassVar[str] = "relay_info"
    id: str
    peer: str
    state: str  # idle, reading, starved, staging, complete, closed
    held: list[int]
    sources: list[str]
    edges: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "peer": self.peer,
            "state": self.state,
            "held": list(self.held),
            "sources": list(self.sources),
            "edges": list(self.edges),
        }

    @classmethod
    def _build(cls, d: dict[str, Any]) -> RelayInfo:
        return cls(d["id"], d["peer"], d["state"], d["held"], d["sources"], d["edges"])


class RelayWatch:
    """A relay's events as they happen."""

    def __init__(self, native: _native.RelayWatch, on_report=None):
        self._native, self._on_report = native, on_report

    def events(self) -> list[Event]:
        """The events since the last call, in order."""
        events = json.loads(self._native.events())
        for event in events:
            if event["kind"] == "complete" and self._on_report is not None:
                self._on_report(event["report"])
        return events

    def changed(self, timeout: float | None = None) -> bool:
        """Waits for events not yet read: true; false on `timeout` or once closed and drained."""
        return self._native.changed(timeout)


class Relay:
    """One peer's side of one broadcast. Closing it is idempotent; dropping it does not close
    it, which its deadline does."""

    def __init__(self, native: _native.Relay, id: str = "", peer: str = ""):
        self._native, self._id, self._peer, self._logged = native, id, peer, False

    def _log_report(self, report: dict[str, Any]) -> None:
        """Logs the phases of the relay at debug level, one line, the first time its report is
        read: when the bytes landed (`recv`), the held chunks were summed (`sum`) and chunks were
        armed for children (`arm`), as seconds from the start, and the CRC-32C seconds taken. The
        chunks of `arm` wait for their sums: `gate` names the pass that takes them."""
        if self._logged:
            return
        self._logged = True
        if not log.isEnabledFor(logging.DEBUG):
            return
        ph = report["phases"]

        def span(name):
            s = ph[name]
            return "-" if s is None else f"{s['first']:.3f}-{s['last']:.3f}s"

        log.debug(
            "relay %s %s: bytes %d in %.3fs; recv %s; sum %s; crc %.3fs; arm %s; gate %s",
            self._id, self._peer, report["bytes"], report["seconds"], span("recv"), span("sum"),
            ph["crc_s"], span("arm"), "sum" if ph["sum"] else "land",
        )  # fmt: skip

    def add_source(self, source: str, peer: Peer, grant: Grant) -> None:
        """Reads the chunks not held from `source`'s grant for this relay too; a source added to
        a relay that is reading joins the running read."""
        self._native.add_source(source, peer, grant)

    def drop_source(self, source: str, why: str) -> None:
        self._native.drop_source(source, why)

    def open_edge(self, child: str) -> Grant:
        return self._native.open_edge(child)

    def close_edge(self, child: str) -> None:
        self._native.close_edge(child)

    def land(self, chunk: int, crc32c: int | None = None) -> None:
        """Of a pending root: chunk `chunk`'s bytes are in the destination. The last chunk of
        the grid is held back from the edges until `commit`."""
        self._native.land(chunk, crc32c)

    def commit(self) -> None:
        """Of a pending root: arms the held-back last chunk and completes the root. `Invalid`,
        at once, unless every chunk, the last included, has landed."""
        self._native.commit()

    def fail(self, why: str) -> None:
        self._native.fail(why)

    def watch(self) -> RelayWatch:
        return RelayWatch(self._native.watch(), self._log_report)

    def wait(self, timeout: float | None = None) -> dict[str, Any]:
        """The report, once every chunk is held and checked; `TimeoutError` past `timeout`."""
        report = json.loads(self._native.wait(timeout))
        self._log_report(report)
        return report

    def close(self) -> None:
        self._native.close()


def relay(agent: Agent, params: RelayParams, dest: DescList) -> Relay:
    """Starts a relay into `dest`, one host descriptor for each chunk."""
    return Relay(_native.dist_relay(agent, params.to_bytes(), dest), params.id, params.peer)


def relays(agent: Agent, id_prefix: str) -> list[RelayInfo]:
    """The agent's open relays whose id starts with `id_prefix`."""
    return [RelayInfo._build(d) for d in json.loads(_native.dist_relays(agent, id_prefix))]


@dataclass(frozen=True)
class BroadcastOpts(_Value):
    fan_out: int = 2
    repairs_per_holder: int = 2
    max_sources: int = 4
    stall: float | None = None
    deadline: float = 3600.0


class Broadcast:
    """The coordinator's plan: events in, orders out, no I/O."""

    def __init__(
        self,
        id: str,
        chunks: Chunks,
        peers: list[PeerSpec],
        tree: Tree,
        root: str,  # "held" or "pending"
        opts: BroadcastOpts | None = None,
    ) -> None:
        self._plan = _native.DistBroadcast(
            id,
            chunks.to_bytes(),
            _dumps([p.to_dict() for p in peers]),
            tree.to_bytes(),
            root,
            _dumps(asdict(opts or BroadcastOpts())),
        )

    def start(self) -> list[Order]:
        return json.loads(self._plan.start())

    def on_event(self, peer: str, event: Event) -> list[Order]:
        return json.loads(self._plan.on_event(peer, _dumps(event)))

    def on_grant(self, holder: str, child: str, grant: bytes) -> list[Order]:
        return json.loads(self._plan.on_grant(holder, child, grant))

    def add_peer(self, p: PeerSpec) -> list[Order]:
        """A late joiner, a replacement holder or a replacement root: the one call."""
        return json.loads(self._plan.add_peer(p.to_bytes()))

    def mark_suspect(self, peer: str) -> list[Order]:
        return json.loads(self._plan.mark_suspect(peer))

    def cancel(self, peer: str | None = None) -> list[Order]:
        return json.loads(self._plan.cancel(peer))

    def report(self) -> dict[str, Any]:
        return json.loads(self._plan.report())

    def snapshot(self) -> bytes:
        return self._plan.snapshot()

    @staticmethod
    def resume(snapshot: bytes, survey: list[RelayInfo]) -> tuple[Broadcast, list[Order]]:
        plan, orders = _native.DistBroadcast.resume(snapshot, _dumps([asdict(r) for r in survey]))
        broadcast = Broadcast.__new__(Broadcast)
        broadcast._plan = plan
        return broadcast, json.loads(orders)


class ScatterOffer:
    """The grants of one scatter, one for each peer."""

    def __init__(
        self, agent: Agent, grants: list[tuple[str, Grant]], pending_counts: list[int] | None
    ):
        self._agent = agent
        self._grants = grants
        # The descriptors of each grant, when the grants are pending.
        self._pending_counts = pending_counts

    def grants(self) -> list[tuple[str, Grant]]:
        """Each peer's grant, in the order of the parts given to `scatter`."""
        return list(self._grants)

    def revoke(self) -> None:
        """Revokes every grant of the offer."""
        for _, grant in self._grants:
            self._agent.revoke(grant)

    def withdraw(self) -> None:
        """Withdraws every pending grant of the offer, so no peer reads what the caller has not
        landed."""
        if self._pending_counts is None:
            return
        for (_, grant), count in zip(self._grants, self._pending_counts, strict=True):
            try:
                self._agent.withdraw(grant, list(range(count)))
            except Revoked:
                pass  # a grant that has ended holds nothing to withdraw


def _check_disjoint(id: str, parts: list[tuple[str, DescList]]) -> None:
    """`Invalid` if two parts hold a byte in common: one's blocks overlap another's."""
    blocks = []
    for part, (_, descs) in enumerate(parts):
        for i in range(len(descs)):
            desc = descs[i]
            for k in range(desc.count):
                start = desc.offset + k * (desc.stride if desc.count > 1 else 0)
                if desc.block_nbytes > 0:
                    blocks.append((desc.region, start, start + desc.block_nbytes, part))
    blocks.sort()
    reach = None  # the block that reaches furthest so far in the region being swept
    for region, start, end, part in blocks:
        if reach and reach[0] == region and start < reach[1] and reach[2] != part:
            raise Invalid(
                f"scatter {id}: parts {parts[reach[2]][0]} and {parts[part][0]} overlap in region "
                f"{region} at byte {start}"
            )
        if not (reach and reach[0] == region and reach[1] >= end):
            reach = (region, end, part)


def scatter(
    agent: Agent,
    id: str,
    parts: list[tuple[str, DescList]],
    timeout: float = 600.0,
    uses: int = 1,
    pending: bool = False,
) -> ScatterOffer:
    """Offers each of `parts`, a peer's name and the descriptors that peer reads, as one grant: all
    or none, so a failing exposure revokes the earlier ones and no half-made offer leaves a grant.
    With `pending`, each descriptor is read only once `agent.landed` arms it.
    `Invalid` for descriptors that overlap across parts, repeated names, or no parts."""
    names = {name for name, _ in parts}
    if not parts or len(names) != len(parts):
        raise Invalid(f"scatter {id}: {len(parts)} parts under {len(names)} names")
    _check_disjoint(id, parts)
    grants: list[tuple[str, Grant]] = []
    try:
        for name, descs in parts:
            grants.append(
                (name, agent.expose(descs, deadline_s=timeout, uses=uses, pending=pending))
            )
    except BaseException:
        for _, grant in grants:
            agent.revoke(grant)
        raise
    return ScatterOffer(agent, grants, [len(d) for _, d in parts] if pending else None)


# How long each pull of an exchange may take from its post, whatever the life of its grant.
_PULL_DEADLINE_S = 600.0


class Exchange:
    """One node's side of a many-to-many exchange among `n` nodes."""

    def __init__(self, agent: Agent, id: str, me: int, n: int, concurrency: int):
        if not (0 <= me < n and n >= 2 and concurrency >= 1):
            raise Invalid(f"exchange {id}: node {me} of {n} with {concurrency} pulls at a time")
        self._agent, self._id, self._me, self._n = agent, id, me, n
        self._concurrency = concurrency
        self._pulls: list[tuple[int, Peer, Grant, DescList]] = []

    def _check_other(self, node: int) -> None:
        if not (0 <= node < self._n) or node == self._me:
            raise Invalid(
                f"exchange {self._id}: node {node} is not another node of {self._n} "
                f"(this is {self._me})"
            )

    def offer(
        self, to: int, descs: DescList, timeout: float = 600.0, uses: int = 1, pending: bool = False
    ) -> Grant:
        """Offers `descs`, this node's part for node `to`, as a grant, for the caller to send to
        `to`. With `pending`, each descriptor is read only once `agent.landed` arms it. `Invalid`
        for `to` of this node or not a node."""
        self._check_other(to)
        return self._agent.expose(descs, deadline_s=timeout, uses=uses, pending=pending)

    def pull(self, source: int, peer: Peer, grant: Grant, into: DescList) -> None:
        """Registers a pull of node `source`'s part into `into`: `grant` is its grant, and `peer`
        the agent that gave it, loaded from that agent's `local_meta`. `Invalid` for `source` of
        this node or not a node, or one registered already."""
        self._check_other(source)
        if any(p[0] == source for p in self._pulls):
            raise Invalid(f"exchange {self._id}: a pull from node {source} is registered already")
        self._pulls.append((source, peer, grant, into))

    def run(self) -> dict[str, Any]:
        """Runs the registered pulls, each its own request so that one failure stops no other, at
        most `concurrency` at once, in the order of `schedule`. Returns once every pull has ended:
        one entry of `pairs` for each pull, in the order they were registered, with its error if
        it failed. Each pull has a deadline of 600 s from its post, whatever the life of its grant:
        no deployment has needed another bound, so it is a constant."""
        pulls, self._pulls = self._pulls, []
        rank = {source: k for k, source in enumerate(self.schedule(self._n, self._me))}
        order = sorted(range(len(pulls)), key=lambda i: rank[pulls[i][0]])
        with ThreadPoolExecutor(max_workers=self._concurrency) as pool:
            ended = {i: pool.submit(self._pull_one, *pulls[i]) for i in order}
        return {"pairs": [ended[i].result() for i in range(len(pulls))]}

    def _pull_one(self, source: int, peer: Peer, grant: Grant, into: DescList) -> dict[str, Any]:
        started = time.monotonic()
        log.debug("exchange %s node %d: pull from node %d begins", self._id, self._me, source)
        try:
            request = self._agent.request(Remote(peer, grant), into, deadline_s=_PULL_DEADLINE_S)
            nbytes, error = request.post().wait()["bytes"], None
        except Error as e:
            nbytes, error = 0, str(e)
        seconds = time.monotonic() - started
        log.debug(
            "exchange %s node %d: pull from node %d ends after %.3fs with %d bytes, error %s",
            self._id, self._me, source, seconds, nbytes, error,
        )  # fmt: skip
        return {"peer": source, "bytes": nbytes, "seconds": seconds, "error": error}

    @staticmethod
    def schedule(n: int, me: int) -> list[int]:
        """The nodes node `me` of `n` pulls from, in order: `me+1`, `me+2`, ... modulo `n`, so
        that with equal parts each node serves about `concurrency` readers at a time."""
        assert 0 <= me < n, (me, n)
        return [(me + k) % n for k in range(1, n)]


def exchange(agent: Agent, id: str, me: int, n: int, concurrency: int) -> Exchange:
    """Node `me`'s side of the exchange `id` among `n` nodes, with at most `concurrency` pulls in
    flight. `Invalid` unless `me < n`, `n >= 2` and `concurrency >= 1`."""
    return Exchange(agent, id, me, n, concurrency)
