"""The tracked code uses only its dependencies' public APIs and the public package indexes: no
private module or name of jax, jaxlib or XLA, no monkey-patch of them, no import of a package that
is neither the standard library's, tpu-xfer's own nor locked from PyPI, no read of the environment
in the libraries, no PJRT or libtpu symbol in the Rust crate, and locks that resolve only from PyPI
and crates.io. Each check also runs on planted samples, so that a check that stops matching
fails. The benches, design notes and release checks are in internal/, which leaves the release, so
they are not checked."""

import ast
import importlib.metadata
import re
import subprocess
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# Tracked paths the release leaves out, as the release export does.
NOT_SHIPPED = re.compile(r"^internal/")
# The libraries, which take their settings from their callers, never from the environment.
LIBRARIES = re.compile(r"^(python/tpu_xfer|packages/[^/]+/src)/")
OWN = {"tpu_xfer", "tpu_xfer_jax"}
JAX = {"jax", "jaxlib"}
# Modules of jax and jaxlib that are private wherever they appear, beside every `_` name.
PRIVATE_PARTS = {"lib", "xla_bridge", "xla_client", "xla_extension"}
# Public-looking modules no jax document describes.
UNDOCUMENTED = ("jax.experimental.transfer",)
# Attributes that give a jax or jaxlib object: a `_` name of what they give is private too.
JAX_OBJECTS = {"addressable_shards", "client", "data", "device", "devices", "format", "sharding"}
RUST = re.compile(r"\bdlopen\b|\bdlsym\b|\bPJRT_[A-Za-z]|libtpu\.so")
RUST_ENV = re.compile(r"\benv::var(_os)?\s*\(")
PYPI = "https://pypi.org/simple"
PYPI_FILES = "https://files.pythonhosted.org/"
CRATES_IO = "registry+https://github.com/rust-lang/crates.io-index"


def _private_name(part: str) -> bool:
    return part.startswith("_") and not (part.startswith("__") and part.endswith("__"))


def _private_module(name: str) -> bool:
    parts = name.split(".")
    return parts[0] in JAX and (
        any(_private_name(p) or p in PRIVATE_PARTS for p in parts[1:])
        or any(name == u or name.startswith(u + ".") for u in UNDOCUMENTED)
    )


def _chain(node: ast.expr) -> tuple[ast.expr, list[str], bool]:
    """The root of an attribute chain, its attribute names from the root out, and whether the
    chain is attributes alone."""
    names, plain = [], True
    while True:
        if isinstance(node, ast.Attribute):
            names.append(node.attr)
            node = node.value
        elif isinstance(node, ast.Call | ast.Subscript):
            plain, node = False, node.func if isinstance(node, ast.Call) else node.value
        else:
            return node, names[::-1], plain


def python_findings(source: str, importable: set[str], library: bool) -> list[str]:
    """What `source` does that the release rule forbids, a line each: `importable` is the
    top-level modules it may import beside the standard library's and tpu-xfer's own; a
    `library` reads no environment."""
    found, bound = [], {}

    def hit(node: ast.AST, what: str) -> None:
        found.append(f"{node.lineno}: {what}")

    def imported(node: ast.AST, module: str) -> None:
        top = module.split(".")[0]
        if top not in sys.stdlib_module_names and top not in OWN and top not in importable:
            hit(node, f"import of {module}, neither the standard library's, own nor locked")
        if _private_module(module):
            hit(node, f"import of private {module}")

    def jax_root(node: ast.expr) -> str | None:
        root, names, plain = _chain(node)
        full = bound.get(root.id) if isinstance(root, ast.Name) else None
        if full is None or full.split(".")[0] not in JAX:
            return None
        return ".".join([full, *names]) if plain else full

    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imported(node, a.name)
                top = a.name.split(".")[0]
                bound[a.asname or top] = a.name if a.asname else top
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported(node, node.module)
            for a in node.names:
                if _private_module(f"{node.module}.{a.name}"):
                    hit(node, f"import of private {node.module}.{a.name}")
                bound[a.asname or a.name] = f"{node.module}.{a.name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            full = jax_root(node)
            _, names, _ = _chain(node)
            if full is not None and (_private_module(full) or any(map(_private_name, names))):
                hit(node, f"private jax name {ast.unparse(node)}")
            given = node.value
            while isinstance(given, ast.Call | ast.Subscript):
                given = given.func if isinstance(given, ast.Call) else given.value
            if (_private_name(node.attr) and isinstance(given, ast.Attribute)
                    and given.attr in JAX_OBJECTS):  # fmt: skip
                hit(node, f"private name of a jax object {ast.unparse(node)}")
        if isinstance(node, ast.Assign | ast.AugAssign | ast.AnnAssign | ast.Delete):
            targets = node.targets if isinstance(node, ast.Assign | ast.Delete) else [node.target]
            for t in targets:
                if isinstance(t, ast.Attribute | ast.Subscript) and jax_root(t) is not None:
                    hit(node, f"monkey-patch of jax: {ast.unparse(t)}")
        if isinstance(node, ast.Call) and node.args:
            f, first = node.func, node.args[0]
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name in ("setattr", "delattr") and (
                jax_root(first) is not None
                or (isinstance(first, ast.Constant) and str(first.value).split(".")[0] in JAX)
            ):
                hit(node, f"monkey-patch of jax: {ast.unparse(node)}")
        if (library and isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv")
                and isinstance(node.value, ast.Name) and bound.get(node.value.id) == "os"):  # fmt: skip
            hit(node, f"read of the environment in a library: {ast.unparse(node)}")
    return sorted(set(found), key=lambda s: int(s.split(":")[0]))


def rust_findings(source: str, library: bool) -> list[str]:
    """The lines of `source` that name a PJRT or libtpu symbol, or in a `library` read the
    environment."""
    return [
        f"{n}: {line.strip()}"
        for n, line in enumerate(source.splitlines(), 1)
        if not line.lstrip().startswith("//")
        and (RUST.search(line) or (library and RUST_ENV.search(line)))
    ]


def uv_lock_findings(lock: dict) -> list[str]:
    """The packages of a parsed uv.lock that resolve from other than PyPI or this repository."""
    found = []
    for p in lock.get("package", []):
        source = p.get("source", {})
        if "registry" in source and source["registry"] != PYPI:
            found.append(f"{p['name']}: registry {source['registry']}")
        if not {"registry", "editable", "virtual", "directory"} & set(source):
            found.append(f"{p['name']}: source {source}")
        for f in [p.get("sdist", {}), *p.get("wheels", [])]:
            if "url" in f and not f["url"].startswith(PYPI_FILES):
                found.append(f"{p['name']}: file {f['url']}")
    return found


def cargo_lock_findings(lock: dict) -> list[str]:
    """The packages of a parsed Cargo.lock that resolve from other than crates.io."""
    return [
        f"{p['name']}: {p['source']}"
        for p in lock.get("package", [])
        if "source" in p and p["source"] != CRATES_IO
    ]


def _locked_imports(lock: dict) -> set[str]:
    """The top-level modules of the installed distributions uv.lock locks."""
    locked = {re.sub(r"[-_.]+", "-", p["name"]).lower() for p in lock["package"]}
    return {
        module
        for module, dists in importlib.metadata.packages_distributions().items()
        if any(re.sub(r"[-_.]+", "-", d).lower() in locked for d in dists)
    }


def _tracked() -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(REPO), "ls-files"], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    return [name for name in out if not NOT_SHIPPED.match(name)]


def test_the_tracked_code_uses_only_public_apis():
    uv_lock = tomllib.loads((REPO / "uv.lock").read_text())
    importable = _locked_imports(uv_lock)
    hits = []
    for name in _tracked():
        text = (REPO / name).read_text(errors="replace")
        if name.endswith(".py"):
            found = python_findings(text, importable, bool(LIBRARIES.match(name)))
        elif name.endswith(".rs"):
            found = rust_findings(text, name.startswith("src/"))
        else:
            continue
        hits += [f"{name}:{f}" for f in found]
    assert hits == [], "\n".join(hits)


def test_the_locks_resolve_only_from_pypi_and_crates_io():
    uv_lock = tomllib.loads((REPO / "uv.lock").read_text())
    cargo_lock = tomllib.loads((REPO / "Cargo.lock").read_text())
    assert uv_lock_findings(uv_lock) + cargo_lock_findings(cargo_lock) == []


# Each planted sample breaks the rule once, at its last line.
PLANTED_PYTHON = [
    "from jax._src.typing import DLDeviceType",
    "import jax._src.dlpack",
    "import jaxlib.xla_extension as xe",
    "from jaxlib import xla_client",
    "from jax import lib",
    "from jax.experimental import transfer",
    "from jax.experimental.transfer import start_transfer_server",
    "import jax\njax._src.config.update('x', 1)",
    "import jax.numpy as jnp\njnp._private()",
    "import jax\njax.devices()[0]._raw_platform",
    "def f(x):\n    return x.client._raw_platform",
    "def f(x):\n    return x.sharding._device",
    "def f(x):\n    return x.addressable_shards[0].data._value",
    "import jax\njax.device_put = None",
    "import jax\nsetattr(jax, 'device_put', None)",
    "def f(monkeypatch):\n    monkeypatch.setattr('jax.device_put', None)",
    "import jax.numpy as jnp\ndef f(monkeypatch):\n    monkeypatch.setattr(jnp, 'zeros', None)",
    "import some_internal_package",
    "from some_internal_package.client import submit",
]
PLANTED_LIBRARY = [
    "import os\nos.environ.get('TPU_ACCELERATOR_TYPE')",
    "import os\nos.getenv('TPU_LOG_DIR')",
]
CLEAN_PYTHON = """\
import os
import jax
import jax.numpy as jnp
import numpy as np
import tpu_xfer._native as native
from jax.sharding import SingleDeviceSharding

def f(x, hbm, monkeypatch):
    jax.device_put(np.zeros(4), SingleDeviceSharding(jax.devices()[0], memory_kind="pinned_host"))
    x.client.dma_map(0, 4096)
    x.__dlpack__()
    hbm._jobs.put(None)
    native._ChunkServer("127.0.0.1:0")
    monkeypatch.setattr(os, "getcwd", None)
    return jnp.zeros(3), jax.dlpack.from_dlpack(x), os.environ.get("TPU_XFER_TEST_DIR")
"""
PLANTED_RUST = [
    'let lib = libc::dlopen(c"libtpu.so".as_ptr(), 0);',
    "let api = GetPjrtApi(); let c = PJRT_Client_Create_Args::default();",
]


def test_the_checks_catch_each_planted_sample_and_pass_clean_code():
    importable = {"jax", "jaxlib", "numpy"}
    for sample in PLANTED_PYTHON:
        last = sample.count("\n") + 1
        got = python_findings(sample, importable, library=False)
        assert got and all(f.startswith(f"{last}: ") for f in got), (sample, got)
    for sample in PLANTED_LIBRARY:
        assert python_findings(sample, importable, library=False) == [], sample
        assert python_findings(sample, importable, library=True), sample
    assert python_findings(CLEAN_PYTHON, importable, library=False) == []
    for sample in PLANTED_RUST:
        assert rust_findings(sample, library=False), sample
    assert rust_findings('let dir = std::env::var_os("TPU_XFER_TEST_DIR");', library=True)
    assert rust_findings('let dir = std::env::var_os("TPU_XFER_TEST_DIR");', library=False) == []
    assert rust_findings("// libtpu.so opens the chips through vfio", library=True) == []


def test_the_lock_checks_catch_each_planted_source():
    pypi = {"name": "numpy", "source": {"registry": PYPI},
            "wheels": [{"url": PYPI_FILES + "packages/n/numpy.whl"}]}  # fmt: skip
    own = {"name": "tpu-xfer", "source": {"editable": "."}}
    assert uv_lock_findings({"package": [pypi, own]}) == []
    off_pypi = {"name": "d", "source": {"registry": PYPI}, "wheels": [{"url": "https://x.invalid"}]}
    planted = [
        {"name": "a", "source": {"registry": "https://pypi.example.invalid/simple"}},
        {"name": "b", "source": {"git": "https://example.invalid/b.git"}},
        {"name": "c", "source": {"url": "https://example.invalid/c.whl"}},
        off_pypi,
    ]
    for p in planted:
        assert uv_lock_findings({"package": [p]}), p
    assert cargo_lock_findings({"package": [{"name": "tokio", "source": CRATES_IO}]}) == []
    planted = {"name": "x", "source": "registry+https://crates.example.invalid/index"}
    assert cargo_lock_findings({"package": [planted]}) == [f"x: {planted['source']}"]
