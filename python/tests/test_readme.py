"""Every fenced block of README.md, run or checked on CPU, by its language and the heading it is
under. A block this test does not know fails it.

Run, the Python ones each in a Python process of its own:
- the Python quick start "a peer's host memory into pinned memory", as written;
- the Python quick start "a file on local disk into HBM", with three changes, each of text the test
  asserts is there: the checkpoint path is a file the test writes and checks the landed bytes
  against, of 256 MiB instead of 1 GiB; the HBM backend imports pinned slots by CPU's stand-in
  (`test_tpu_xfer_jax._imported`), since CPU has no kDLTPUHost import; and the file is read
  without direct I/O where the test's filesystem has none (tmpfs);
- the Rust quick start, which is `examples/quick_start.rs` character for character: the Rust test
  `tests/readme_quick_start.rs` compares the two and runs it.

Only checked:
- the `jax_transfer` example, which needs a reader agent in another process: parsed, and its
  imports run (test_tpu_xfer_jax_experimental.py runs the backend between two processes);
- the TOML blocks: parsed, each naming this repository, the crate's version and features it has,
  and the Cargo.toml of the Rust quick start tokio with the features `#[tokio::main]` needs;
- the shell blocks, which install from PyPI or build the repository as CI's own steps do: parsed
  by bash, each `pip install` naming a package of this repository and extras it has, each script
  one that exists;
- the BibTeX entry: of the crate's version and repository.

The links within the README are checked too, each to one of its headings."""

import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import tpu_xfer as xfer
from packaging.requirements import Requirement

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
README = (REPO / "README.md").read_text()
CARGO = tomllib.loads((REPO / "Cargo.toml").read_text())
VERSION = CARGO["package"]["version"]
URL = CARGO["package"]["repository"]
HOST = "Python: a peer's host memory into pinned memory"
DISK = "Python: a file on local disk into HBM"
JAX_TRANSFER = "`jax_transfer`: a peer's HBM into HBM through jax's transfer server"
RUST = "Rust"


def _blocks(text: str) -> list[tuple[str, str, str]]:
    """Each fenced block of `text` as `(heading, language, code)`, by the last heading before it."""
    out, heading, lang, code = [], None, None, []
    for line in text.splitlines(keepends=True):
        if lang is None and line.startswith("```"):
            lang, code = line[3:].strip(), []
        elif lang is None and line.startswith("#"):
            heading = line.lstrip("#").strip()
        elif line.startswith("```"):
            out.append((heading, lang, "".join(code)))
            lang = None
        elif lang is not None:
            code.append(line)
    return out


BLOCKS = _blocks(README)


def _of(lang: str) -> list[tuple[str, str]]:
    return [(heading, code) for heading, lang_, code in BLOCKS if lang_ == lang]


def _block(heading: str) -> str:
    (code,) = [code for h, code in _of("python") if h == heading]
    return code


def _sub(code: str, old: str, new: str) -> str:
    assert code.count(old) == 1, old
    return code.replace(old, new)


def test_every_block_is_of_a_language_and_heading_this_test_runs_or_checks():
    assert {lang for _, lang, _ in BLOCKS} == {"python", "rust", "toml", "sh", "bibtex"}
    assert sorted(h for h, _ in _of("python")) == sorted([HOST, DISK, JAX_TRANSFER])
    assert [h for h, _ in _of("rust")] == [RUST]


def _python(code: str) -> None:
    """Runs `code` in a Python process of its own, as a reader of the README would."""
    run = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr


def test_the_host_memory_quick_start_runs_as_written():
    _python(_block(HOST))


def test_the_disk_to_hbm_quick_start_runs_on_cpu_with_a_file_of_its_own(tmp_path):
    nbytes = 256 << 20
    path = tmp_path / "ckpt.bin"
    np.random.default_rng(0).integers(0, 256, nbytes, dtype=np.uint8).tofile(path)
    code = _sub(_block(DISK), '"/mnt/disk/ckpt.bin"', repr(str(path)))
    code = _sub(code, "nbytes = 1 << 30", f"nbytes = {nbytes}")
    code = _sub(code, "xjax.HbmBackend()", "xjax.HbmBackend(import_pinned=_imported)")
    try:
        xfer.Agent("direct-io-probe").register_file(str(path), nbytes, direct=True)
    except xfer.Invalid as e:
        assert "does no direct I/O" in str(e), e
        code = _sub(code, "direct=True", "direct=False")
    _python(
        f"import sys\nsys.path.insert(0, {str(HERE)!r})\nfrom test_tpu_xfer_jax import _imported\n"
        f"{code}assert np.asarray(weights).tobytes() == open({str(path)!r}, 'rb').read()\n"
    )


def test_the_jax_transfer_example_compiles_and_its_imports_run():
    tree = ast.parse(_block(JAX_TRANSFER))
    imports = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)]
    assert imports
    _python(ast.unparse(ast.Module(imports, type_ignores=[])))


def test_the_toml_blocks_name_this_repository_at_its_version_with_features_it_has():
    features = set(CARGO["features"])
    tokio = CARGO["dependencies"]["tokio"]["version"]
    blocks = _of("toml")
    assert blocks
    for _, code in blocks:
        doc = tomllib.loads(code)
        deps = doc.get("dependencies", {})
        sources = doc.get("tool", {}).get("uv", {}).get("sources", {})
        assert "tpu-xfer" in deps or sources, code
        if "tpu-xfer" in deps:
            dep = deps["tpu-xfer"]
            assert dep.get("version", VERSION) == VERSION and dep.get("git", URL) == URL, dep
            assert set(dep.get("features", [])) <= features, dep
        if "version" in deps.get("tpu-xfer", {}):
            # The Cargo.toml the Rust quick start builds with.
            assert deps["tokio"]["version"].split(".")[0] == tokio.split(".")[0], deps
            assert {"macros", "rt-multi-thread"} <= set(deps["tokio"]["features"]), deps
        for name, source in sources.items():
            assert source["git"] == URL, source
            pyproject = REPO / source.get("subdirectory", ".") / "pyproject.toml"
            assert tomllib.loads(pyproject.read_text())["project"]["name"] == name, source


def test_the_shell_blocks_parse_and_name_packages_extras_and_scripts_that_exist():
    extras = {}
    for pyproject in (REPO / "pyproject.toml", REPO / "packages/tpu-xfer-jax/pyproject.toml"):
        project = tomllib.loads(pyproject.read_text())["project"]
        extras[project["name"]] = set(project.get("optional-dependencies", {}))
    blocks = _of("sh")
    assert blocks
    for _, code in blocks:
        subprocess.run(["bash", "-n", "-c", code], check=True)
        for spec in re.findall(r'pip install "?([\w.\[\],-]+)', code):
            req = Requirement(spec)
            assert req.name in extras and req.extras <= extras[req.name], spec
        for script in re.findall(r"\bscripts/[\w.]+", code):
            assert (REPO / script).is_file(), script


def test_each_link_within_the_readme_is_to_one_of_its_headings():
    # GitHub's anchor of a heading: lower case, without punctuation, spaces as hyphens.
    headings = re.findall(r"^#+ (.+)$", re.sub(r"(?ms)^```.*?^```$", "", README), re.MULTILINE)
    anchors = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}
    links = re.findall(r"\]\(#([^)]+)\)", README)
    assert links and set(links) <= anchors, set(links) - anchors


def test_the_citation_entry_is_of_the_crates_version_and_repository():
    ((_, code),) = _of("bibtex")
    assert f"version = {{{VERSION}}}" in code and f"url     = {{{URL}}}" in code, code
