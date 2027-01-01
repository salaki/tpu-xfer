"""Fakes that test the harness itself before the library's relays and plan exist: a relay that
copies a whole payload from one source through the agent's real reads, and a plan that sends it
store and forward over a tree. They speak the library's JSON (orders, events, `RelayInfo` dicts,
the report), so the harness runs them exactly as it runs the real ones.

`FakeRelay` has the methods of `dist.Relay` the harness calls, but it holds no chunk partly: it
is `idle`, `reading` (one source at a time, the others queued), `starved` after a failed read,
and `complete` after a whole one. A node serves an edge only once complete."""

from __future__ import annotations

import json
import threading
import time

from tpu_xfer import Error, Remote


class FakeWatch:
    def __init__(self, relay: FakeRelay):
        self._relay = relay

    def events(self) -> list[dict]:
        with self._relay.cv:
            out, self._relay.pending = self._relay.pending, []
            return out

    def changed(self, timeout=None) -> bool:
        r = self._relay
        with r.cv:
            r.cv.wait_for(lambda: r.pending or r.state == "closed", timeout)
            return bool(r.pending)


class FakeRelay:
    def __init__(self, agent, params: dict, dest, read_delay: float):
        self.agent, self.params, self.dest, self.delay = agent, params, dest, read_delay
        self.n = len(params["chunks"]["lens"])
        role = params["role"]
        self.root = role["kind"] == "root"
        held_root = self.root and role["root"] == "held"
        self.held = set(range(self.n)) if held_root else set(params["have"])
        self.landed: set[int] = set()
        self.cv = threading.Condition()
        self.pending: list[dict] = []
        self.queue: list[tuple] = []
        self.sources: list[str] = []
        self.edges: dict = {}
        self.state = "idle" if not self.root else "staging"
        if len(self.held) == self.n:
            self._complete()
        threading.Thread(target=self._reads, daemon=True).start()

    def _emit(self, event: dict) -> None:
        with self.cv:
            self.pending.append(event)
            self.cv.notify_all()

    def _complete(self) -> None:
        self.held = set(range(self.n))
        self.state = "complete"
        self._emit({"kind": "complete", "report": {"bytes": 0}})

    def _reads(self) -> None:
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.queue or self.state in ("closed", "complete"))
                if self.state in ("closed", "complete"):
                    return
                source, peer, grant = self.queue.pop(0)
                self.state = "reading"
            time.sleep(self.delay)
            try:
                self.agent.request(Remote(peer, grant), self.dest, deadline_s=20).post().wait()
            except Error as e:
                with self.cv:
                    if self.state == "closed":
                        return
                    self.state = "starved"
                    self.sources.remove(source)
                self._emit(
                    {
                        "kind": "source_failed",
                        "from": source,
                        "fail": "error",
                        "chunk": None,
                        "why": str(e),
                    }
                )
                self._emit({"kind": "starved", "missing": self.n - len(self.held)})
            else:
                self._complete()
                return

    def add_source(self, source: str, peer, grant) -> None:
        assert self.state in ("idle", "reading", "starved"), self.state
        with self.cv:
            self.sources.append(source)
            self.queue.append((source, peer, grant))
            self.cv.notify_all()

    def drop_source(self, source: str, why: str) -> None:
        with self.cv:
            self.queue = [q for q in self.queue if q[0] != source]
            self.sources.remove(source)

    def open_edge(self, child: str):
        assert self.state == "complete", f"an edge is opened by a complete relay, not {self.state}"
        grant = self.agent.expose(self.dest, deadline_s=120.0, uses=1)
        self.edges[child] = grant
        return grant

    def close_edge(self, child: str) -> None:
        grant = self.edges.pop(child, None)
        if grant is not None:
            self.agent.revoke(grant)

    def land(self, chunk: int) -> None:
        assert self.root and chunk not in self.landed, (self.root, chunk)
        self.landed.add(chunk)

    def commit(self) -> None:
        assert len(self.landed) == self.n, f"{len(self.landed)} of {self.n} chunks landed"
        self._complete()

    def fail(self, why: str) -> None:
        self.close(why)

    def watch(self) -> FakeWatch:
        return FakeWatch(self)

    def close(self, why: str = "closed") -> None:
        for child in list(self.edges):
            self.close_edge(child)
        with self.cv:
            self.state = "closed"
            self.pending.append({"kind": "closed", "why": why})
            self.cv.notify_all()

    def info(self) -> dict:
        return {
            "id": self.params["id"],
            "peer": self.params["peer"],
            "state": self.state,
            "held": sorted(self.held),
            "sources": list(self.sources),
            "edges": list(self.edges),
        }


class Fakes:
    """What a node process builds its relays with, in place of the library's."""

    def __init__(self, agent, read_delay: float):
        self.agent, self.read_delay, self.relays = agent, read_delay, {}

    def spawn(self, params: dict, dest) -> FakeRelay:
        relay = FakeRelay(self.agent, params, dest, self.read_delay)
        self.relays[params["id"]] = relay
        return relay

    def survey(self, prefix: str) -> list[dict]:
        return [r.info() for i, r in self.relays.items() if i.startswith(prefix)]


class FakePlan:
    """`dist.Broadcast`'s methods over a tree, store and forward: a holder opens an edge to a
    child once the holder is complete. A peer whose source is lost reads from any complete holder
    that is not suspect, and waits for one if there is none."""

    def __init__(self, id: str, chunks: dict, peers: list[dict], parents: list, root: str):
        self.id, self.chunks, self.root = id, chunks, root
        self.specs = {p["id"]: p for p in peers}
        self.parent = {
            p["id"]: None if a is None else peers[a]["id"] for p, a in zip(peers, parents)
        }
        self.status = {p["id"]: "waiting" for p in peers}
        self.source: dict[str, str | None] = {p["id"]: None for p in peers}
        self.suspect: set[str] = set()
        self.lost: set[str] = set()  # peers that read from a parent that is not their own

    def _spawn(self, peer: str, kind: str, have=()) -> dict:
        role = {"kind": "root", "root": kind} if kind else {"kind": "node"}
        params = {
            "id": self.id,
            "peer": peer,
            "role": role,
            "chunks": self.chunks,
            "have": list(have),
            "deadline": 300.0,
            "stall": None,
        }
        return {"kind": "spawn", "peer": peer, "params": params}

    def start(self) -> list[dict]:
        roots = [p for p, a in self.parent.items() if a is None]
        rest = [p for p in self.specs if p not in roots]
        return [self._spawn(p, self.root, self.specs[p]["have"]) for p in roots] + [
            self._spawn(p, "", self.specs[p]["have"]) for p in rest
        ]

    def _holders(self) -> list[str]:
        return [p for p, s in self.status.items() if s == "complete" and p not in self.suspect]

    def _serve(self) -> list[dict]:
        """Opens an edge to each peer that has no source and can have one."""
        orders = []
        for peer, status in self.status.items():
            if status == "complete" or peer in self.suspect or self.source[peer] is not None:
                continue
            parent = self.parent[peer]
            held = self._holders()
            if peer not in self.lost and parent in held:
                holder = parent
            elif (peer in self.lost or parent in self.suspect) and held:
                holder = next(h for h in held if h != peer)
            else:
                continue
            self.source[peer] = holder
            orders.append({"kind": "open_edge", "holder": holder, "child": peer})
        return orders

    def on_event(self, peer: str, ev: dict) -> list[dict]:
        if ev["kind"] == "complete":
            self.status[peer] = "complete"
            return self._serve()
        if ev["kind"] == "source_failed":
            if self.source[peer] != ev["from"]:
                return []  # the peer has been given another source since
            self.lost.add(peer)
            self.source[peer] = None
            return self._serve()
        if ev["kind"] == "closed":
            return self.mark_suspect(peer)
        return []

    def on_grant(self, holder: str, child: str, grant: bytes) -> list[dict]:
        if self.source[child] != holder:
            return [{"kind": "close_edge", "holder": holder, "child": child}]
        return [
            {
                "kind": "add_source",
                "peer": child,
                "from": holder,
                "meta": self.specs[holder]["meta"],
                "grant": grant.hex(),
            }
        ]

    def add_peer(self, spec: dict) -> list[dict]:
        peer = spec["id"]
        self.specs[peer], self.status[peer], self.source[peer] = spec, "waiting", None
        self.parent[peer] = None
        self.lost.add(peer)
        kind = "held" if len(spec["have"]) == len(self.chunks["lens"]) else ""
        return [self._spawn(peer, kind, spec["have"])] + self._serve()

    def mark_suspect(self, peer: str) -> list[dict]:
        self.suspect.add(peer)
        self.status[peer] = "closed"
        for reader, source in self.source.items():
            if source == peer and self.status[reader] != "complete":
                self.source[reader] = None
                self.lost.add(reader)
        return self._serve()

    def cancel(self, peer: str | None = None) -> list[dict]:
        peers = [peer] if peer else list(self.specs)
        return [{"kind": "close", "peer": p} for p in peers]

    def report(self) -> dict:
        live = [s for p, s in self.status.items() if p not in self.suspect]
        kind = "complete" if all(s == "complete" for s in live) else "running"
        peers = [{"id": p, "status": s} for p, s in self.status.items()]
        return {"status": {"kind": kind}, "peers": peers}

    def snapshot(self) -> bytes:
        keys = ("id", "chunks", "root", "specs", "parent", "status", "source")
        state = {k: getattr(self, k) for k in keys}
        state |= {"suspect": sorted(self.suspect), "lost": sorted(self.lost)}
        return json.dumps(state).encode()

    @classmethod
    def resume(cls, snapshot: bytes, survey: list[dict]) -> tuple[FakePlan, list[dict]]:
        """The plan of `snapshot` with each relay's state as the survey gives it; a peer with no
        relay in the survey is closed. An edge a holder opened whose grant never reached its
        child is closed and opened again."""
        s = json.loads(snapshot)
        plan = cls.__new__(cls)
        plan.id, plan.chunks, plan.root = s["id"], s["chunks"], s["root"]
        plan.specs, plan.parent, plan.source = s["specs"], s["parent"], s["source"]
        plan.suspect, plan.lost = set(s["suspect"]), set(s["lost"])
        info = {i["peer"]: i for i in survey}
        plan.status = {p: info[p]["state"] if p in info else "closed" for p in s["status"]}
        plan.suspect |= {p for p in plan.status if p not in info}
        orders = []
        for reader, holder in plan.source.items():
            if holder is None or reader in plan.suspect or plan.status[reader] == "complete":
                continue
            if holder in plan.suspect:
                plan.source[reader] = None
                plan.lost.add(reader)
            elif holder not in info[reader]["sources"]:
                plan.source[reader] = None
                if reader in info[holder]["edges"]:
                    orders.append({"kind": "close_edge", "holder": holder, "child": reader})
        return plan, orders + plan._serve()
