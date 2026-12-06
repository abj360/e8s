#!/usr/bin/env python3

"""
test_core_stubs.py --- tests that the compiled core's stubs run as modules on every Python

The API snapshot executes each stub in e8s/_core/ as a module; the stubs are read from the
installed e8s package, so the check also runs against a wheel. Python 3.13 evaluates every
annotation when its definition runs, so a name an annotation reads must already be bound
there; Python 3.14 defers annotations and hides such a name. The scan below applies 3.13's
rule on any Python, so the gate fails on the interpreter that runs it.

Contains:
    unbound_annotation_names(): lists each annotation name a stub reads before it is bound
    test_regression_core_stubs_evaluate_on_python_313_annotations: no stub reads a name in an
        annotation before it is bound
    test_unbound_annotation_scan_flags_forward_and_self_references: proves the scan can fail
"""

import ast
import builtins
from pathlib import Path

import e8s

# The stubs that ship beside the imported extension: the source tree in a development build,
# the installed wheel in the Docker image, which has no e8s source tree.
CORE_STUB_ROOT = Path(e8s.__file__).resolve().parent / "_core"
MIN_STUBS = 8


def _read_names(nodes: list[ast.expr | None]) -> list[ast.Name]:
    return [
        name
        for node in nodes
        if node is not None
        for name in ast.walk(node)
        if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Load)
    ]


def _function_reads(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.Name]:
    arguments = function.args
    every = [
        *arguments.posonlyargs,
        *arguments.args,
        *arguments.kwonlyargs,
        *([arguments.vararg] if arguments.vararg else []),
        *([arguments.kwarg] if arguments.kwarg else []),
    ]
    nodes: list[ast.expr | None] = [argument.annotation for argument in every]
    nodes += [function.returns, *function.decorator_list, *arguments.defaults]
    nodes += arguments.kw_defaults
    return _read_names(nodes)


def _bound_names(statement: ast.stmt) -> list[str]:
    match statement:
        case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
            return [(alias.asname or alias.name).split(".")[0] for alias in aliases]
        case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
            return [name]
        case ast.AnnAssign(target=ast.Name(id=name)):
            return [name]
        case ast.Assign(targets=targets):
            return [
                node.id
                for target in targets
                for node in ast.walk(target)
                if isinstance(node, ast.Name)
            ]
        case _:
            return []


def _statement_reads(statement: ast.stmt) -> list[ast.Name]:
    match statement:
        case ast.FunctionDef() | ast.AsyncFunctionDef():
            return _function_reads(statement)
        case ast.AnnAssign(annotation=annotation, value=value):
            return _read_names([annotation, value])
        case ast.Assign(value=value):
            return _read_names([value])
        case ast.ClassDef():
            return _read_names([*statement.bases, *statement.decorator_list])
        case _:
            return []


def _type_parameters(statement: ast.stmt) -> set[str]:
    if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return {
            parameter.name
            for parameter in statement.type_params
            if isinstance(parameter, ast.TypeVar | ast.ParamSpec | ast.TypeVarTuple)
        }
    return set()


def _scan_body(body: list[ast.stmt], bound: set[str], found: list[str]) -> None:
    for statement in body:
        visible = bound | _type_parameters(statement)
        found.extend(
            f"{name.lineno}:{name.id}"
            for name in _statement_reads(statement)
            if name.id not in visible
        )
        if isinstance(statement, ast.ClassDef):
            _scan_body(statement.body, bound | _type_parameters(statement), found)
        bound.update(_bound_names(statement))


def unbound_annotation_names(source: str) -> list[str]:
    """Lists each name an annotation, default or decorator reads before it is bound.

    The module and each class body run in order: a name is bound once an import, assignment,
    function or class defines it, and a class's own name only after its body has run. A
    function's or class's type parameters are bound within it.

    Args:
        source: The text of a stub.

    Returns:
        names: `line:name` for each such read, in source order.
    """
    found: list[str] = []
    _scan_body(ast.parse(source).body, set(dir(builtins)), found)
    return found


def test_regression_core_stubs_evaluate_on_python_313_annotations() -> None:
    stubs = sorted(CORE_STUB_ROOT.glob("*.pyi"))
    assert len(stubs) >= MIN_STUBS
    problems = {
        stub.name: unbound_annotation_names(stub.read_text(encoding="utf-8")) for stub in stubs
    }
    assert {name: names for name, names in problems.items() if names} == {}


def test_unbound_annotation_scan_flags_forward_and_self_references() -> None:
    source = (
        "from typing import Self\n"
        "class Clock:\n"
        "    def copy(self) -> Self: ...\n"
        "    def again(self) -> Clock: ...\n"
        "    def quoted(self) -> 'Clock': ...\n"
        "def later() -> Later: ...\n"
        "class Later: ...\n"
        "def now() -> Later: ...\n"
        "LIMIT: int = Later\n"
        "def pick[V](options: dict[str, V]) -> V: ...\n"
        "def stray(value: V) -> V: ...\n"
    )
    assert unbound_annotation_names(source) == ["4:Clock", "6:Later", "11:V", "11:V"]
