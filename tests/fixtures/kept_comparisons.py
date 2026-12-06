#!/usr/bin/env python3

"""
kept_comparisons.py --- runs library code with every comparison's result kept alive

The storage fuzz job's comparison hook (atheris' `_trace_cmp`) returns each comparison's result
with one reference too many, so every object that `<`, `<=`, `==`, `!=`, `>` or `>=` returns in
instrumented code stays alive for the rest of the process. Bools, numpy's two bool scalars and
NotImplemented are singletons, so that costs nothing for them; an elementwise array comparison
leaks its whole result array on every call. This fixture routes the comparisons of loaded library
modules through such a hook, so a test can count what a long fuzz run would pile up. Chained
comparisons (`a < b < c`) are not routed, and neither are modules imported after the hook is set.

Contains:
    KeptComparisons: the comparison hook, holding every result that is not a singleton
    keep_comparison_results(): swaps the code of the functions and methods of loaded modules for
        code that routes each comparison through a KeptComparisons hook
"""

import ast
import builtins
import inspect
import operator
import sys
from collections.abc import Callable, Iterator
from functools import cached_property
from pathlib import Path
from types import CodeType, FunctionType, ModuleType

import numpy as np
import pytest

SINGLETON_RESULTS = (True, False, np.True_, np.False_, NotImplemented)
HOOK_NAME = "__kept_comparison__"
COMPARE_OPERATORS: dict[type[ast.cmpop], str] = {
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Eq: "eq",
    ast.NotEq: "ne",
    ast.Gt: "gt",
    ast.GtE: "ge",
}


class KeptComparisons:
    """Compares two values and keeps the result alive unless it is one of SINGLETON_RESULTS.

    Attributes:
        compared: How many comparisons went through the hook.
        results: Every result that a leaked reference would keep alive, in comparison order.
    """

    def __init__(self) -> None:
        self.compared = 0
        self.results: list[object] = []

    def __call__(self, left: object, name: str, right: object) -> object:
        """Returns `left <name> right`, keeping the result unless it is a singleton."""
        compare: Callable[[object, object], object] = getattr(operator, name)
        result = compare(left, right)
        self.compared += 1
        if not any(result is singleton for singleton in SINGLETON_RESULTS):
            self.results.append(result)
        return result


class _RouteComparisons(ast.NodeTransformer):
    """Rewrites each single comparison into a call of the hook named HOOK_NAME."""

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if len(node.ops) != 1 or type(node.ops[0]) not in COMPARE_OPERATORS:
            return node
        name = ast.Constant(COMPARE_OPERATORS[type(node.ops[0])])
        call = ast.Call(ast.Name(HOOK_NAME, ast.Load()), [node.left, name, node.comparators[0]])
        return ast.copy_location(call, node)


def _routed_namespace(module: ModuleType, hook: KeptComparisons) -> dict[str, object]:
    """Runs the module's source, comparisons routed through the hook, in a fresh namespace."""
    source_file = Path(str(module.__file__))
    tree = _RouteComparisons().visit(
        ast.parse(source_file.read_text(encoding="utf-8"), str(source_file))
    )
    code = compile(ast.fix_missing_locations(tree), str(source_file), "exec")
    namespace: dict[str, object] = {
        "__name__": module.__name__,
        "__file__": str(source_file),
        "__package__": module.__package__,
        "__builtins__": builtins,
        HOOK_NAME: hook,
    }
    exec(code, namespace)
    return namespace


def _functions(member: object) -> list[FunctionType]:
    """Lists the plain functions behind a member: function, method, property or cached property."""
    if isinstance(member, staticmethod | classmethod):
        member = member.__func__
    if isinstance(member, property):
        found: list[object] = [member.fget, member.fset, member.fdel]
    elif isinstance(member, cached_property):
        found = [member.func]
    else:
        found = [member]
    unwrapped = [inspect.unwrap(f) if callable(f) else f for f in found]
    return [f for f in unwrapped if isinstance(f, FunctionType)]


def _code_swaps(
    module: ModuleType, routed: dict[str, object]
) -> Iterator[tuple[FunctionType, CodeType]]:
    """Pairs each function the module defines with the routed code of the same definition."""
    for name, fresh in routed.items():
        real = getattr(module, name, None)
        if getattr(fresh, "__module__", None) != module.__name__ or real is None:
            continue
        pairs = [(fresh, real)]
        if isinstance(fresh, type) and isinstance(real, type):
            pairs = [
                (vars(fresh)[key], value) for key, value in vars(real).items() if key in vars(fresh)
            ]
        for fresh_member, real_member in pairs:
            for new, old in zip(_functions(fresh_member), _functions(real_member), strict=False):
                if new.__code__.co_freevars == old.__code__.co_freevars:
                    yield old, new.__code__


def keep_comparison_results(
    monkeypatch: pytest.MonkeyPatch, prefixes: tuple[str, ...]
) -> KeptComparisons:
    """Routes every single comparison of the loaded modules under some prefixes through one hook.

    Args:
        monkeypatch: Restores every swapped code object and module global after the test.
        prefixes: Module name prefixes, such as `e8s.show.`; compiled modules are skipped.

    Returns:
        hook: The hook every routed comparison now runs through.
    """
    hook = KeptComparisons()
    names = [n for n in sorted(sys.modules) if n.startswith(prefixes)]
    for module in (sys.modules[n] for n in names):
        if not str(getattr(module, "__file__", "")).endswith(".py"):
            continue
        monkeypatch.setattr(module, HOOK_NAME, hook, raising=False)
        for function, code in list(_code_swaps(module, _routed_namespace(module, hook))):
            monkeypatch.setattr(function, "__code__", code)
    return hook
