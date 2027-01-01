"""A multi-process harness for the distributed primitives: each node is an OS process with an
agent of its own, and a coordinator in the test's process drives a broadcast plan over pipes.

Everything between the coordinator and a node is JSON, as the library's values are: the plan's
orders go to a node as lines on its stdin, and the node's relay events, the grants of its edges
and the replies to its commands come back as lines on its stdout. The coordinator holds a plan
that has `dist.Broadcast`'s methods (`start`, `on_event`, `on_grant`, `add_peer`, `mark_suspect`,
`cancel`, `report`, `snapshot`) and nothing else of the library, so the same code runs the real
plan, the real relays, and the fakes of `dist_fakes.py` that test the harness itself.

A test starts a `Cluster` of nodes, builds a plan over their `Cluster.spec`s, hands both to a
`Coordinator`, and steps it: `run_until` a condition, then `kill` a node, `restart` the
coordinator from its snapshot, or add a peer, and run on. `Cluster.assert_exact` compares each
node's bytes with the payload, chunk by chunk.

Run as a script, `dist_harness.py node NAME ...` is a node, which the cluster starts."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class NodeDied(AssertionError):
    """A node's process ended that the test had not killed."""


def payload(seed: int, total: int) -> np.ndarray:
    """The bytes every node of a cluster agrees a broadcast carries."""
    return np.random.default_rng(seed).integers(0, 256, total, dtype=np.uint8)


def even_lens(total: int, chunk: int) -> list[int]:
    """The chunk lengths of `total` bytes in chunks of `chunk`, the last one the remainder."""
    return [chunk] * (total // chunk) + ([total % chunk] if total % chunk else [])


def windows(lens: list[int]) -> list[tuple[int, int]]:
    ends = np.cumsum(lens).tolist()
    return list(zip([0, *ends[:-1]], ends, strict=True))


def digests(data: np.ndarray, lens: list[int]) -> list[str]:
    return [hashlib.sha256(data[a:b]).hexdigest() for a, b in windows(lens)]


class Node:
    """One node's process, as the coordinator sees it: orders in, events and replies out."""

    def __init__(self, name, hub, log_dir, seed, relay, read_delay):
        self.name, self.killed, self._hub = name, False, hub
        self._replies: queue.Queue = queue.Queue()
        self._ids = iter(range(1, 1 << 30))
        self._log = Path(log_dir) / f"{name}.err"
        cmd = [sys.executable, str(HERE / "dist_harness.py"), "node", name]
        cmd += ["--seed", str(seed), "--relay", relay, "--read-delay", str(read_delay)]
        with open(self._log, "wb") as err:
            self.proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err
            )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            msg = json.loads(line)
            if msg["type"] in ("hello", "reply"):
                self._replies.put(msg)
            else:
                self._hub.put((self.name, msg))
        self._replies.put({"type": "eof"})
        self._hub.put((self.name, {"type": "eof"}))

    def stderr_tail(self, n: int = 3000) -> str:
        return self._log.read_text(errors="replace")[-n:]

    def _reply(self, timeout: float) -> dict:
        try:
            msg = self._replies.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"node {self.name} did not answer in {timeout} s") from None
        if msg["type"] == "eof":
            self._replies.put(msg)
            raise NodeDied(f"node {self.name} died ({self.proc.poll()}): {self.stderr_tail()}")
        return msg

    def wait_ready(self, timeout: float = 120.0) -> bytes:
        """The node's agent metadata, once its agent listens."""
        self.meta = bytes.fromhex(self._reply(timeout)["meta"])
        return self.meta

    @property
    def alive(self) -> bool:
        return not self.killed and self.proc.poll() is None

    def send(self, msg: dict) -> None:
        """Writes `msg` to the node; to a node that is gone, as to a closed connection, nothing."""
        if not self.alive:
            return
        try:
            self.proc.stdin.write(json.dumps(msg).encode() + b"\n")
            self.proc.stdin.flush()
        except BrokenPipeError:
            pass

    def call(self, cmd: str, timeout: float = 60.0, **kw):
        """Sends a command and returns its reply. Every message the node wrote before the reply is
        in the hub when this returns."""
        n = next(self._ids)
        self.send({"cmd": cmd, "id": n, **kw})
        reply = self._reply(timeout)
        assert reply["id"] == n, (reply, n)
        return reply["result"]

    def kill(self) -> None:
        """SIGKILL: no atexit, no close, sockets reset by the kernel."""
        self.killed = True
        self.proc.kill()
        self.proc.wait()

    def close(self, timeout: float = 30.0) -> int:
        if self.alive:
            self.send({"cmd": "exit"})
            try:
                self.proc.wait(timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        return self.proc.returncode


class Cluster:
    """The nodes of one test and the payload they agree on."""

    def __init__(self, log_dir, total, chunk, seed=7, relay="real", read_delay=0.0):
        self.log_dir, self.seed, self.relay, self.read_delay = log_dir, seed, relay, read_delay
        self.total = total
        self.chunks = {"lens": even_lens(total, chunk), "content": f"payload-{seed}"}
        self.hub: queue.Queue = queue.Queue()
        self.nodes: dict[str, Node] = {}

    def start(self, *names: str) -> None:
        """Starts one process for each name, together, and waits until every agent listens."""
        new = [
            Node(n, self.hub, self.log_dir, self.seed, self.relay, self.read_delay) for n in names
        ]
        self.nodes.update((n.name, n) for n in new)
        for n in new:
            n.wait_ready()

    def spec(self, name, have=(), place=(), leaf_only=False) -> dict:
        """The plan's `PeerSpec` of a started node, as a dict."""
        return {
            "id": name,
            "meta": self.nodes[name].meta.hex(),
            "place": list(place),
            "have": list(have),
            "leaf_only": leaf_only,
        }

    def live(self) -> list[str]:
        return [n for n, node in self.nodes.items() if node.alive]

    def expected(self) -> list[str]:
        return digests(payload(self.seed, self.total), self.chunks["lens"])

    def digests(self, name: str) -> list[str]:
        return self.nodes[name].call("digests")

    def assert_exact(self, names) -> None:
        """Each node of `names` holds every chunk of the payload, byte for byte."""
        want = self.expected()
        for name in names:
            assert self.digests(name) == want, f"{name} holds other bytes than the payload's"

    def survey(self, prefix: str) -> list[dict]:
        """The relays of every live node whose id starts with `prefix`."""
        return [info for n in self.live() for info in self.nodes[n].call("survey", prefix=prefix)]

    def settle(self) -> None:
        """Waits until every live node has written what it had to write, then forgets it, as a
        coordinator that was not running would not have read it."""
        for n in self.live():
            self.nodes[n].call("ping")
        while True:
            try:
                self.hub.get_nowait()
            except queue.Empty:
                return

    def close(self) -> None:
        codes = {n: node.close() for n, node in self.nodes.items() if not node.killed}
        bad = {n: c for n, c in codes.items() if c != 0}
        assert not bad, {n: (c, self.nodes[n].stderr_tail()) for n, c in bad.items()}


class Coordinator:
    """Carries a plan's orders to the nodes and the nodes' events and grants back to the plan."""

    def __init__(self, cluster: Cluster, plan, id: str):
        self.cluster, self.plan, self.id = cluster, plan, id
        self.events: dict[str, list[dict]] = defaultdict(list)
        self.orders: list[dict] = []
        # What happened and in which order, for tests of ordering: ("event", peer, kind), or
        # ("land" | "commit" | "fail" | "kill", peer).
        self.trace: list[tuple] = []

    def start(self) -> None:
        self.apply(self.plan.start())

    def apply(self, orders: list[dict]) -> None:
        for order in orders:
            self.orders.append(order)
            target = order["holder"] if "holder" in order else order["peer"]
            self.cluster.nodes[target].send({"cmd": "order", "order": order})

    def _handle(self, name: str, msg: dict) -> None:
        if msg["type"] == "event":
            self.events[name].append(msg["event"])
            self.trace.append(("event", name, msg["event"]["kind"]))
            self.apply(self.plan.on_event(name, msg["event"]))
        elif msg["type"] == "grant":
            grant = bytes.fromhex(msg["grant"])
            self.apply(self.plan.on_grant(msg["holder"], msg["child"], grant))
        elif msg["type"] == "eof":
            if not self.cluster.nodes[name].killed:
                raise NodeDied(f"node {name}: {self.cluster.nodes[name].stderr_tail()}")
        else:
            raise AssertionError(msg)

    def run_until(self, done: Callable[[], bool], timeout: float = 90.0) -> None:
        """Handles the nodes' messages until `done()`."""
        end = time.monotonic() + timeout
        while not done():
            try:
                name, msg = self.cluster.hub.get(timeout=max(0.0, end - time.monotonic()))
            except queue.Empty:
                raise TimeoutError(f"timed out after {timeout} s: {self.describe()}") from None
            self._handle(name, msg)

    def pump(self, seconds: float) -> None:
        """Handles the nodes' messages for `seconds`, as time that passes in a broadcast."""
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            try:
                name, msg = self.cluster.hub.get(timeout=left)
            except queue.Empty:
                return
            self._handle(name, msg)

    def describe(self) -> str:
        peers = {p["id"]: p["status"] for p in self.plan.report()["peers"]}
        events = {n: [e["kind"] for e in evs] for n, evs in self.events.items()}
        tails = {n: node.stderr_tail(500) for n, node in self.cluster.nodes.items() if node.alive}
        return f"plan {peers}; events {events}; stderr {tails}"

    def complete(self, peers=None) -> Callable[[], bool]:
        """A condition for `run_until`: the plan reports each of `peers` complete, by default each
        node that has not been killed."""

        def done() -> bool:
            status = {p["id"]: p["status"] for p in self.plan.report()["peers"]}
            names = peers if peers is not None else self.cluster.live()
            return all(status.get(n) == "complete" for n in names)

        return done

    def landed(self, peer: str) -> int:
        """The chunks `peer`'s relay has reported landed."""
        return sum(e["chunks"] for e in self.events[peer] if e["kind"] == "landed")

    def kill(self, peer: str) -> None:
        """SIGKILLs `peer`'s process, and tells the plan, as a caller that sees its process die."""
        self.cluster.nodes[peer].kill()
        self.trace.append(("kill", peer))
        self.apply(self.plan.mark_suspect(peer))

    def land(self, peer: str, chunk: int) -> None:
        """Of a pending root: the chunk's bytes are written into its memory and landed."""
        self.trace.append(("land", peer))
        self.cluster.nodes[peer].send({"cmd": "land", "chunk": chunk})

    def commit(self, peer: str) -> None:
        self.trace.append(("commit", peer))
        self.cluster.nodes[peer].send({"cmd": "commit"})

    def fail(self, peer: str, why: str = "stage failed") -> None:
        self.trace.append(("fail", peer))
        self.cluster.nodes[peer].send({"cmd": "fail", "why": why})

    def restart(self, resume: Callable[[bytes, list[dict]], tuple[object, list[dict]]]):
        """A new coordinator for the same nodes, as after the old one died: its plan is
        `resume(snapshot, survey)`, from the old plan's snapshot and the nodes' relays. What the
        nodes wrote since the old coordinator last read is lost."""
        snapshot = self.plan.snapshot()
        self.cluster.settle()
        plan, orders = resume(snapshot, self.cluster.survey(self.id))
        new = Coordinator(self.cluster, plan, self.id)
        new.apply(orders)
        return new


# ---- the node process ----


def _node(name: str, seed: int, relay: str, read_delay: float) -> None:
    from tpu_xfer import Agent, DescList, Grant, Invalid

    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # a library's prints go to the log, not the protocol
    lock = threading.Lock()

    def send(msg: dict) -> None:
        with lock:
            out.write(json.dumps(msg) + "\n")
            out.flush()

    agent = Agent(name, listen="127.0.0.1:0", threads_per_node=2, runtime_workers=2)
    if relay == "fake":
        import dist_fakes

        impl = dist_fakes.Fakes(agent, read_delay)
    else:
        impl = _Real(agent)
    send({"type": "hello", "meta": agent.local_meta().hex()})

    held = []  # the relay's memory, kept alive for the process's life
    relay_, buf, wins, want = None, None, None, None

    def pump(r, peer):
        watch = r.watch()
        while watch.changed():
            for event in watch.events():
                send({"type": "event", "peer": peer, "event": event})

    def spawn(params: dict) -> None:
        nonlocal relay_, buf, wins, want
        lens = params["chunks"]["lens"]
        wins, want = windows(lens), payload(seed, sum(lens))
        buf = np.zeros(sum(lens), np.uint8)
        region = agent.register_host(buf)
        role = params["role"]
        have = range(len(lens)) if role == {"kind": "root", "root": "held"} else params["have"]
        for i in have:
            buf[slice(*wins[i])] = want[slice(*wins[i])]
        dest = DescList([region.desc(a, b - a) for a, b in wins])
        held.append((buf, region))
        relay_ = impl.spawn(params, dest)
        threading.Thread(target=pump, args=(relay_, params["peer"]), daemon=True).start()

    def order(o: dict) -> None:
        match o["kind"]:
            case "spawn":
                spawn(o["params"])
            case "open_edge":
                grant = relay_.open_edge(o["child"]).to_bytes().hex()
                send({"type": "grant", "holder": o["holder"], "child": o["child"], "grant": grant})
            case "add_source":
                peer, grant = agent.load_remote(bytes.fromhex(o["meta"])), bytes.fromhex(o["grant"])
                try:
                    relay_.add_source(o["from"], peer, Grant.from_bytes(grant))
                except Invalid:
                    # The order was sent before the relay completed and arrived after.
                    if [i["state"] for i in impl.survey("")] != ["complete"]:
                        raise
            case "drop_source":
                relay_.drop_source(o["from"], o["why"])
            case "close_edge":
                relay_.close_edge(o["child"])
            case "close":
                relay_.close()
            case _:
                raise AssertionError(o)

    for line in sys.stdin:
        msg = json.loads(line)
        result = None
        match msg["cmd"]:
            case "order":
                order(msg["order"])
            case "land":
                a, b = wins[msg["chunk"]]
                buf[a:b] = want[a:b]
                relay_.land(msg["chunk"])
            case "commit":
                relay_.commit()
            case "fail":
                relay_.fail(msg["why"])
            case "flip":
                buf[wins[msg["chunk"]][0]] ^= 0xFF
            case "survey":
                result = impl.survey(msg["prefix"])
            case "digests":
                result = digests(buf, [b - a for a, b in wins])
            case "ping":
                result = "pong"
            case "exit":
                break
            case _:
                raise AssertionError(msg)
        if "id" in msg:
            send({"type": "reply", "id": msg["id"], "result": result})
    if relay_ is not None:
        relay_.close()


class _Real:
    """The library's relays."""

    def __init__(self, agent):
        self.agent = agent

    def spawn(self, params: dict, dest):
        from tpu_xfer import dist

        return dist.relay(self.agent, dist.RelayParams.from_dict(params), dest)

    def survey(self, prefix: str) -> list[dict]:
        from tpu_xfer import dist

        return [info.to_dict() for info in dist.relays(self.agent, prefix)]


if __name__ == "__main__":
    assert sys.argv[1] == "node", sys.argv
    opts = dict(zip(sys.argv[3::2], sys.argv[4::2], strict=True))
    _node(sys.argv[2], int(opts["--seed"]), opts["--relay"], float(opts["--read-delay"]))
