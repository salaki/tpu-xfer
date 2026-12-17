"""The device checksum (`tpu_xfer_jax.checksum`) sums an array's bits as they lie, as the host's
(`checksum_host`) sums the same bytes: NaN payloads and subnormals of 16-bit floats among them, on
one CPU device, sharded over eight with no gather, and per shard inside `shard_map`; a sharded
array's call runs the program its `lower` compiled. The TPU kernel that reads the bits of floats
narrower than 32 bits runs here in Pallas's interpreter, over shapes that cut its blocks and chunks
part-way. `canonical_checksum` sums the bits with denormals and NaNs canonicalized by integer ops,
the same on every platform."""

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tpu_xfer_jax as xjax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

# Bits that a TPU program unpacking a 16-bit float to f32 and packing it back would change: NaNs
# with payloads, of either sign, and the smallest subnormals of either sign.
PLANTED = {2: (0x7FCC, 0xFFED, 0x7F81, 0x0001, 0x8001), 1: (0x7F, 0xFF, 0x01, 0x81)}
NARROW = (jnp.bfloat16, jnp.float16)
SHAPES = [(), (5,), (1000,), (4096,), (40, 384), (7, 13, 33), (10, 1, 128), (3, 16, 2, 128)]
# Meshes of eight devices (axes "a", "b") and specs that shard an array over them.
SHARDINGS = [((8,), P("a")), ((8,), P(None, "a")), ((4, 2), P("a", "b")), ((4, 2), P("b")),
             ((4, 2), P(("a", "b")))]  # fmt: skip


def _planted(shape, dtype, seed=0) -> np.ndarray:
    """Random bits of `dtype` and `shape`, each of `PLANTED` at a few places."""
    itemsize = jnp.dtype(dtype).itemsize
    rng = np.random.default_rng(seed)
    unsigned = np.dtype(f"uint{8 * itemsize}")
    flat = rng.integers(0, 1 << (8 * itemsize), max(1, int(np.prod(shape))), dtype=unsigned)
    for bits in PLANTED[itemsize]:
        flat[rng.integers(0, flat.size, 3)] = bits
    return flat[: int(np.prod(shape))].reshape(shape).view(dtype)


def _canonical_host(x: np.ndarray) -> np.ndarray:
    """`x` with denormals made signed zero and NaNs the quiet NaN, by `xjax._CANONICAL`'s masks."""
    masks = xjax._CANONICAL.get(jnp.dtype(x.dtype))
    if masks is None:
        return x
    exp, man, sign, nan = masks
    unsigned = np.dtype(f"uint{8 * x.dtype.itemsize}")
    w = x.view(unsigned).astype(np.uint32)
    e, m = w & exp, w & man
    w = np.where((e == 0) & (m != 0), w & sign, w)
    w = np.where((e == exp) & (m != 0), nan, w)
    return w.astype(unsigned).view(x.dtype)


@pytest.mark.parametrize("dtype", NARROW)
@pytest.mark.parametrize("shape", SHAPES)
def test_a_16_bit_float_arrays_checksum_sums_its_bits_as_they_lie(shape, dtype):
    x = _planted(shape, dtype)
    y = jnp.asarray(x)
    np.testing.assert_array_equal(np.asarray(y).view(np.uint16), x.view(np.uint16))
    for starts in (None, [3 + a for a in range(len(shape))]):
        np.testing.assert_array_equal(
            np.asarray(xjax.checksum(y, starts)), xjax.checksum_host(x, starts)
        )


@pytest.mark.parametrize("dtype", NARROW)
@pytest.mark.parametrize("axes, spec", SHARDINGS)
def test_a_sharded_arrays_checksum_sums_its_shards_bits_with_no_gather(axes, spec, dtype):
    mesh = Mesh(np.array(jax.devices()[:8]).reshape(axes), ("a", "b")[: len(axes)])
    x = _planted((64, 256), dtype)
    y = jax.device_put(x, NamedSharding(mesh, spec))
    for starts in (None, [5, 7]):
        np.testing.assert_array_equal(
            np.asarray(xjax.checksum(y, starts)), xjax.checksum_host(x, starts)
        )
    program = xjax._sharded_sums(y.sharding, y.ndim, False)
    assert "all-gather" not in program.lower(y, jnp.zeros(2, jnp.uint32)).compile().as_text()


@contextlib.contextmanager
def _compiles():
    """The names of the programs XLA compiles inside the block."""
    names = []

    def listen(event, duration, **kwargs):
        if event == "/jax/core/compile/backend_compile_duration":
            names.append(kwargs["fun_name"])

    jax.monitoring.register_event_duration_secs_listener(listen)
    try:
        yield names
    finally:
        jax.monitoring.unregister_event_duration_listener(listen)


@pytest.mark.parametrize("canonical", (False, True))
@pytest.mark.parametrize("dtype", (jnp.bfloat16, jnp.float8_e4m3fn))
@pytest.mark.parametrize("axes, spec", SHARDINGS)
def test_a_sharded_arrays_checksum_runs_the_program_its_lower_built(axes, spec, dtype, canonical):
    fn = xjax.canonical_checksum if canonical else xjax.checksum
    mesh = Mesh(np.array(jax.devices()[:8]).reshape(axes), ("a", "b")[: len(axes)])
    # A shape no other test sums, so that no other test's call compiled the program.
    x = _planted((48, 512), dtype)
    y = jax.device_put(x, NamedSharding(mesh, spec))
    fn.lower(jax.ShapeDtypeStruct(y.shape, y.dtype, sharding=y.sharding)).compile()
    with _compiles() as compiled:
        got = [fn(y), fn(y, [5, 7])]
    assert not compiled, compiled
    host = _canonical_host(x) if canonical else x
    np.testing.assert_array_equal(np.asarray(got[0]), xjax.checksum_host(host))
    np.testing.assert_array_equal(np.asarray(got[1]), xjax.checksum_host(host, [5, 7]))


def test_a_shards_checksum_inside_shard_map_is_of_the_shard_at_its_starts():
    mesh = Mesh(np.array(jax.devices()[:8]), ("a",))
    x = _planted((64, 128), jnp.bfloat16)
    y = jax.device_put(x, NamedSharding(mesh, P("a")))
    per_shard = jax.shard_map(
        lambda s: xjax.checksum(s, [jax.lax.axis_index("a") * 8, 0])[None],
        mesh=mesh, in_specs=P("a"), out_specs=P("a"),
    )  # fmt: skip
    got = np.asarray(per_shard(y)).sum(axis=0, dtype=np.uint32)
    np.testing.assert_array_equal(got, xjax.checksum_host(x))


@pytest.mark.parametrize("dtype", (jnp.bfloat16, jnp.float8_e4m3fn))
@pytest.mark.parametrize(
    "shape",
    [(7,), (4096,), (5000,), (40, 384), (33, 200), (7, 13, 33), (10, 1, 128),
     (3, 16, 2, 128), (2, 48, 640)],
)  # fmt: skip
def test_the_tpu_kernel_sums_the_bits_of_its_blocks_as_the_host_does(monkeypatch, shape, dtype):
    # Small blocks and chunks: grids of many steps, odd counts of blocks to split between the
    # cores, and blocks and chunks that end past the array's edges.
    monkeypatch.setattr(xjax, "_SUM_BLOCK_BYTES", 8192)
    monkeypatch.setattr(xjax, "_SUM_COLS", 256)
    monkeypatch.setattr(xjax, "_SUM_CHUNK_COLS", 128)
    monkeypatch.setattr(xjax, "_SUM_CHUNK", 1024)
    x = _planted(shape, dtype, seed=len(shape))
    starts = [3 + a for a in range(len(shape))]
    # The axes in the order of a layout that is not row-major, which the kernel takes them in.
    turned = tuple(reversed(range(len(shape))))
    for canonical, order in ((False, None), (True, None), (False, turned)):
        sums = jax.jit(functools.partial(xjax._bit_sums, canonical=canonical, order=order,
                                         interpret=True))  # fmt: skip
        got = sums(jnp.asarray(x), jnp.asarray(starts, jnp.uint32))
        want = xjax.checksum_host(_canonical_host(x) if canonical else x, starts)
        np.testing.assert_array_equal(np.asarray(got), want)


@pytest.mark.parametrize("dtype", (jnp.bfloat16, jnp.float16, jnp.float32))
def test_a_canonical_checksum_sums_the_bits_with_denormals_and_nans_canonicalized(dtype):
    x = _planted((40, 384), jnp.bfloat16).view(np.uint16).astype(np.uint32)
    x = (x | x << 16).view(np.float32) if dtype == jnp.float32 else x.astype(np.uint16).view(dtype)
    for starts in (None, [2, 9]):
        got = np.asarray(xjax.canonical_checksum(jnp.asarray(x), starts))
        np.testing.assert_array_equal(got, xjax.checksum_host(_canonical_host(x), starts))
    if dtype == jnp.bfloat16:
        assert not np.array_equal(got, xjax.checksum_host(x, starts))
