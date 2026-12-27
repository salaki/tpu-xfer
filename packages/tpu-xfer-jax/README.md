# tpu-xfer-jax

The HBM client of [tpu-xfer](https://github.com/salaki/tpu-xfer), a data-movement library for TPU
hosts. `tpu_xfer` itself imports no jax; this package adds the `hbm` backend, which moves bytes
between a TPU's HBM and pinned host memory, and the device checksum, in pure Python over JAX.

```sh
pip install "tpu-xfer-jax[tpu]"      # HBM moves on a TPU host (brings jax, jaxlib, libtpu)
pip install tpu-xfer-jax             # the HBM client on a CPU host, for tests (no libtpu)
```

The package pins `jax` and `jaxlib` 0.12.1 exactly, and `libtpu` 0.0.53.1 under its `tpu` extra.
It checks them when it is imported, and raises `ImportError` on a mismatch. A CPU host has no
`libtpu`, and the check passes without it.

```python
import jax
import numpy as np
import tpu_xfer as xfer
import tpu_xfer_jax as xjax

nbytes = 1 << 30
device = jax.local_devices()[0]
agent = xfer.Agent("loader")
agent.add_backend(xjax.HbmBackend())  # before the pools: it allocates them

# A device region is a 1-D uint32 array of whole 4 KiB pages; reshape or bitcast it on the device.
(hbm,) = agent.register_device(jax.device_put(np.zeros(nbytes // 4, np.uint32), device))
ckpt = agent.register_file("/mnt/disk/ckpt.bin", nbytes, direct=True)

# No backend moves disk to HBM directly, so the request runs through a ring of pinned memory.
agent.request(ckpt.descs(), hbm.descs(), chunk_bytes=64 << 20).post().wait()
weights = hbm.owner.array  # the array the bytes landed in
```

Requirements: Linux on x86_64 and CPython 3.12 or 3.13, as for `tpu-xfer`.

The [repository's README](https://github.com/salaki/tpu-xfer#readme) has what `tpu-xfer` is for and
when not to use it, the API, the supported pairs, the rates measured and the known limits.

Licensed under the Apache License, Version 2.0. See `LICENSE`.
