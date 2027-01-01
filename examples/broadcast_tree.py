"""Broadcast one payload from node n0 to n nodes over a fan-out tree, one process per node.

`python examples/broadcast_tree.py [N]` runs the coordinator, which starts N nodes (this file
again, as `node NAME`), carries the plan's orders and the nodes' events between them as JSON
lines, and checks every node's bytes. Across hosts the lines would travel over any channel."""

import hashlib
import json
import queue
import subprocess
import sys
import threading

import numpy as np
from tpu_xfer import Agent, Grant, dist

TOTAL, CHUNK = 64 << 20, 8 << 20
DATA = np.random.default_rng(0).integers(0, 256, TOTAL, dtype=np.uint8)


def say(**msg):
    print(json.dumps(msg), flush=True)


def node(name):
    """One host: an agent, the memory its relay fills, and the coordinator's orders."""
    agent = Agent(name, listen="127.0.0.1:0")
    buf = np.zeros(TOTAL, np.uint8)
    dest = agent.register_host(buf).descs(chunk_bytes=CHUNK)
    relay = None

    def events():
        watch = relay.watch()
        while watch.changed():
            for event in watch.events():
                say(kind="event", peer=name, event=event)

    say(kind="hello", meta=agent.local_meta().hex())
    for line in sys.stdin:
        order = json.loads(line)
        match order["kind"]:
            case "spawn":
                params = dist.RelayParams.from_dict(order["params"])
                if params.role["kind"] == "root":
                    buf[:] = DATA  # the root holds the payload before the broadcast starts
                relay = dist.relay(agent, params, dest)
                threading.Thread(target=events, daemon=True).start()
            case "open_edge":
                grant = relay.open_edge(order["child"]).to_bytes().hex()
                say(kind="grant", holder=name, child=order["child"], grant=grant)
            case "add_source":
                peer = agent.load_remote(bytes.fromhex(order["meta"]))
                relay.add_source(
                    order["from"], peer, Grant.from_bytes(bytes.fromhex(order["grant"]))
                )
            case "close":
                relay.close()
                say(kind="digest", digest=hashlib.sha256(buf).hexdigest())
                return


def coordinator(n):
    """Starts the nodes, drives the plan until every node holds the payload, then closes them."""
    pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "text": True}
    procs = {
        f"n{i}": subprocess.Popen([sys.executable, __file__, "node", f"n{i}"], **pipes)
        for i in range(n)
    }
    inbox = queue.Queue()

    def read(name, proc):
        for line in proc.stdout:
            inbox.put((name, json.loads(line)))

    for name, proc in procs.items():
        threading.Thread(target=read, args=(name, proc), daemon=True).start()

    def send(orders):
        for order in orders:
            out = procs[order.get("holder") or order["peer"]].stdin
            out.write(json.dumps(order) + "\n")
            out.flush()

    meta = {name: msg["meta"] for name, msg in (inbox.get() for _ in procs)}
    peers = [dist.PeerSpec(name, bytes.fromhex(meta[name])) for name in procs]
    plan = dist.Broadcast(
        "demo", dist.Chunks.even(TOTAL, CHUNK), peers, dist.Tree.fan_out(n, 2), "held"
    )
    send(plan.start())
    while plan.report()["status"]["kind"] != "complete":
        name, msg = inbox.get(timeout=120)
        if msg["kind"] == "grant":
            send(plan.on_grant(msg["holder"], msg["child"], bytes.fromhex(msg["grant"])))
        elif msg["kind"] == "event":
            send(plan.on_event(name, msg["event"]))
    send({"kind": "close", "peer": name} for name in procs)
    digests = {}
    while len(digests) < n:
        name, msg = inbox.get(timeout=60)
        if msg["kind"] == "digest":
            digests[name] = msg["digest"]
    assert set(digests.values()) == {hashlib.sha256(DATA).hexdigest()}, digests
    print(f"broadcast ok: {n} nodes hold the payload")


if __name__ == "__main__":
    if sys.argv[1] == "node":
        node(sys.argv[2])
    else:
        coordinator(int(sys.argv[1]))
