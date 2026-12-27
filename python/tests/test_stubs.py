"""The type stubs of the compiled extension (`python/tpu_xfer/_native.pyi`) list its public
classes, functions, exceptions and constants, and each class's public members, no more and no
fewer, and give each class that is no exception a docstring. A change to the bindings that the
stubs miss fails this test."""

import ast
from pathlib import Path

import pytest
from tpu_xfer import _native

STUB = Path(__file__).resolve().parents[1] / "tpu_xfer" / "_native.pyi"
TREE = ast.parse(STUB.read_text())
CLASSES = {n.name: n for n in TREE.body if isinstance(n, ast.ClassDef)}


def _public(name: str) -> bool:
    return not name.startswith("_")


def _members(cls: ast.ClassDef) -> set[str]:
    """The public methods, properties and attributes the stub gives `cls`."""
    names = set()
    for n in cls.body:
        if isinstance(n, ast.FunctionDef):
            names.add(n.name)
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            names.add(n.target.id)
    return {name for name in names if _public(name)}


def test_the_stubs_list_the_extensions_public_names_and_no_others():
    stubbed = set()
    for n in TREE.body:
        if isinstance(n, ast.ClassDef | ast.FunctionDef):
            stubbed.add(n.name)
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            stubbed.add(n.target.id)
    assert {n for n in stubbed if _public(n)} == {n for n in dir(_native) if _public(n)}


@pytest.mark.parametrize("name", sorted(CLASSES))
def test_the_stubs_list_each_classs_public_members_and_no_others(name):
    runtime = getattr(_native, name)
    if issubclass(runtime, BaseException):
        assert not _members(CLASSES[name])
        return
    assert ast.get_docstring(CLASSES[name]), name
    assert _members(CLASSES[name]) == {n for n in dir(runtime) if _public(n)}
