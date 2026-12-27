"""A `GrpcServer` publishing host memory, read by an agent of the same process as `grpc://` objects:
a region's bytes served in place, a version for each publication, the many keys of two servers
read by one request, and what a read of a replaced or withdrawn key raises."""

import numpy as np
import pytest
import tpu_xfer as xfer


def _pattern(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8)


def test_published_memory_is_read_as_an_object_at_the_version_published():
    agent = xfer.Agent("a", threads_per_node=2)
    server = xfer.GrpcServer()
    host, port = server.address.rsplit(":", 1)
    assert host == "127.0.0.1" and int(port) > 0
    n = (3 << 20) + 11
    want = _pattern(n, 1)
    held = agent.register_host(want.copy())
    v1 = server.publish("w/a", held)
    server.publish("w/inner", held, 1000, 5000)

    o = agent.register_object(f"grpc://{server.address}/w/a")
    assert (o.kind, o.nbytes) == ("object", n)
    got = np.zeros(n, np.uint8)
    agent.request(o.descs(), agent.register_host(got).descs()).post().wait()
    assert np.array_equal(got, want)
    inner = agent.register_object(f"grpc://{server.address}/w/inner")
    assert inner.nbytes == 5000
    got = np.zeros(5000, np.uint8)
    agent.request(inner.descs(), agent.register_host(got).descs()).post().wait()
    assert np.array_equal(got, want[1000:6000])

    # Published again, the key has a new version: a read of the object looked up before raises.
    assert server.publish("w/a", held) > v1
    sink = agent.register_host(np.zeros(n, np.uint8))
    with pytest.raises(xfer.NotFound):
        agent.request(o.descs(), sink.descs()).post().wait()
    # Withdrawn, the key is not there.
    assert server.withdraw("w/a") is True
    assert server.withdraw("w/a") is False
    with pytest.raises(xfer.NotFound):
        agent.register_object(f"grpc://{server.address}/w/a")


def test_one_request_reads_the_keys_of_two_servers_and_a_missing_key_is_not_found():
    agent = xfer.Agent("a", threads_per_node=2)
    servers = [xfer.GrpcServer(), xfer.GrpcServer()]
    values = [_pattern(70_000 + 1000 * i, 10 + i) for i in range(4)]
    held = [agent.register_host(v.copy()) for v in values]
    for i, region in enumerate(held):
        servers[i % 2].publish(f"shard/{i}", region)
    urls = [f"grpc://{servers[i % 2].address}/shard/{i}" for i in range(4)]
    objects = agent.register_objects(urls)
    assert [o.nbytes for o in objects] == [len(v) for v in values]
    # Ranges of the four keys, in the order of the request, into one buffer.
    pieces = [(3, 100, 5000), (0, 0, 70_000), (2, 20_000, 40_000), (1, 7, 7)]
    descs = xfer.DescList([objects[i].desc(at, n) for i, at, n in pieces])
    got = np.zeros(sum(n for _, _, n in pieces), np.uint8)
    agent.request(descs, agent.register_host(got).descs()).post().wait()
    want = np.concatenate([values[i][at : at + n] for i, at, n in pieces])
    assert np.array_equal(got, want)

    sizes = agent.register_objects(urls[:2], [10, None])
    assert [o.nbytes for o in sizes] == [10, len(values[1])]
    with pytest.raises(ValueError):
        agent.register_objects(urls, [1])
    with pytest.raises(xfer.NotFound):
        agent.register_objects([urls[0], f"grpc://{servers[0].address}/shard/none"])
