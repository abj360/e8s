#!/usr/bin/env python3

"""
test_curve_nesting.py --- tests that deeply nested joins and trims fail closed, never crash

Each case runs in a subprocess on a thread with a small stack (512 KiB, macOS's default for a
thread; 128 KiB, musl's; and 64 KiB), so a stack overflow kills the subprocess and fails the
test instead of the test runner. A platform that refuses a size (aarch64 Linux refuses 64 KiB)
runs the probe at the next size it accepts, doubling, and the probe reports the size it used.

Contains:
    set_stack_size(): sets the next thread's stack to a size, or the next the platform accepts
    run_nested(): runs one nesting probe in a subprocess and returns its outcome per call
    test_regression_deep_curve_nesting_raises_geometry_error: refuses a 20,000-level chain of
        trims, joins or both alternating with GeometryError while it is built, instead of
        overflowing a stack when the chain is evaluated or dropped
    test_curve_nesting_at_the_cap_evaluates_on_a_small_stack: evaluates trims, joins and both
        alternating, MAX_CURVE_DEPTH levels deep, with every operation on 128 KiB and 64 KiB
        thread stacks
    run_shared(): runs one probe of joins that share parts, built with model_construct
    test_regression_shared_parts_convert_on_a_small_stack: evaluates a diamond of shared joins
        and a wide join of one shared chain, 127 levels deep, on 128 KiB and 64 KiB stacks
    test_regression_shared_parts_past_the_cap_raise_geometry_error: refuses a diamond one level
        past the cap, and a join whose longest path passes the cap while a shorter path to the
        same part does not, in either part order
    test_stack_size_steps_up_from_a_size_the_platform_refuses: doubles past refused sizes
    test_stack_size_keeps_a_size_the_platform_accepts: asks once when the size is accepted
    test_stack_size_refuses_when_no_size_up_to_the_limit_is_accepted: raises past the limit
"""

import inspect
import json
import subprocess
import sys
import threading
from collections.abc import Callable

import pytest

from e8s.geo.curves import MAX_CURVE_DEPTH

SMALL_STACK_BYTES = 512 * 1024
KIB = 1024
CAP_STACKS_BYTES = (128 * KIB, 64 * KIB)
DEEP_LEVELS = 20_000
PROBE_TIMEOUT_S = 120
MAX_STACK_BYTES = 8 * 1024 * KIB


def set_stack_size(requested: int, stack_size: Callable[[int], int], limit: int) -> int:
    """Sets the stack size of threads started next, doubling past sizes the platform refuses.

    Its source runs inside the probes too, so it uses nothing from this module.

    Args:
        requested: The stack size wanted, in bytes.
        stack_size: Sets the size, raising ValueError for one the platform refuses, as
            threading.stack_size does.
        limit: The largest size to try.

    Returns:
        used: The size set: `requested` when the platform accepts it.
    """
    size = requested
    while size <= limit:
        try:
            stack_size(size)
        except ValueError:
            size *= 2
            continue
        return size
    raise ValueError(f"no thread stack size from {requested} to {limit} bytes is accepted")


STACK_SETTER = (
    "from collections.abc import Callable\n"
    f"{inspect.getsource(set_stack_size)}\nSTACK_LIMIT = {MAX_STACK_BYTES}\n"
)
OPERATIONS = ("length", "point_at", "tangent_at", "_breaks", "to_polyline", "project")
PROBE = (
    STACK_SETTER
    + """
import json, sys, threading
from e8s.core.errors import E8sError
from e8s.geo.curves import CompositeCurve, Segment

kind, levels, stack = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
calls = {
    "length": lambda c: c.length(),
    "point_at": lambda c: c.point_at(0.5),
    "tangent_at": lambda c: c.tangent_at(0.5),
    "_breaks": lambda c: c._breaks(),
    "to_polyline": lambda c: c.to_polyline(0.1),
    "project": lambda c: c.project((0.5, 1.0)),
}
outcome = {}

def nest(curve):
    if kind == "trimmed" or (kind == "mixed" and nest.level % 2):
        nest.level += 1
        return curve.substring(0.0, 1.0)
    nest.level += 1
    return CompositeCurve(parts=(curve,))

nest.level = 0

def run():
    curve = Segment(a=(0.0, 0.0), b=(1.0, 0.0))
    try:
        for _ in range(levels):
            curve = nest(curve)
    except E8sError as error:
        outcome["build"] = type(error).__name__
        outcome["built"] = nest.level - 1
    for name, call in calls.items():
        try:
            call(curve)
            outcome[name] = "ok"
        except E8sError as error:
            outcome[name] = type(error).__name__

outcome["stack_used"] = set_stack_size(stack, threading.stack_size, STACK_LIMIT)
thread = threading.Thread(target=run)
thread.start()
thread.join()
print(json.dumps(outcome))
"""
)


SHARED_PROBE = (
    STACK_SETTER
    + """
import json, sys, threading
from e8s.core.errors import E8sError
from e8s.geo.curves import CircleCurve, CompositeCurve

shape, levels, stack = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
outcome = {}

def join(*parts):
    return CompositeCurve.model_construct(parts=parts, closed=True, kind="composite")

def chain(base, levels):
    for _ in range(levels):
        base = join(base)
    return base

def build():
    root = join(CircleCurve(center=(0.0, 0.0), radius=1.0))
    if shape == "diamond":
        for _ in range(levels):
            root = join(join(root), root)
        return root
    if shape == "wide":
        shared = chain(root, levels - 1)
        return join(*([shared] * 50))
    deep = chain(root, levels - 4)
    longer = chain(deep, 3)
    return join(deep, longer) if shape == "longest_last" else join(longer, deep)

def run():
    curve = build()
    for name, call in (
        ("length", lambda: curve.length()),
        ("point_at", lambda: curve.point_at(0.5)),
        ("tangent_at", lambda: curve.tangent_at(0.5)),
        ("project", lambda: curve.project((0.5, 1.0))),
    ):
        try:
            call()
            outcome[name] = "ok"
        except E8sError as error:
            outcome[name] = type(error).__name__

outcome["stack_used"] = set_stack_size(stack, threading.stack_size, STACK_LIMIT)
thread = threading.Thread(target=run)
thread.start()
thread.join()
print(json.dumps(outcome))
"""
)
SHARED_OPERATIONS = ("length", "point_at", "tangent_at", "project")
# A diamond adds two levels per step on top of its one-level root: 63 steps nest 127 deep.
DIAMOND_STEPS_AT_CAP = (MAX_CURVE_DEPTH - 1) // 2


def _accepted_stack(requested: int) -> int:
    """Returns the size this platform accepts for `requested`, restoring the default after."""
    previous = threading.stack_size()
    try:
        return set_stack_size(requested, threading.stack_size, MAX_STACK_BYTES)
    finally:
        threading.stack_size(previous)


def _checked_stack(outcome: dict[str, object], requested: int) -> dict[str, object]:
    """Checks the probe ran at the requested stack, or the size this platform accepts for it.

    Args:
        outcome: The probe's JSON record, holding `stack_used`.
        requested: The stack size the test asked for.

    Returns:
        outcome: The record without `stack_used`.
    """
    used = outcome.pop("stack_used")
    assert isinstance(used, int)
    assert used >= requested
    assert used == _accepted_stack(requested)
    return outcome


def run_nested(kind: str, levels: int, stack: int = SMALL_STACK_BYTES) -> dict[str, object]:
    """Runs one nesting probe in a subprocess on a thread with a small stack.

    Args:
        kind: "trimmed" nests substrings, "composite" nests one-part joins, "mixed" alternates.
        levels: How many levels to nest.
        stack: The thread's stack size in bytes.

    Returns:
        outcome: Call name to "ok" or the class of the E8sError it raised; "build" names the
            error that stopped the nesting, if one did, and "built" how many levels were built.
    """
    done = subprocess.run(
        [sys.executable, "-c", PROBE, kind, str(levels), str(stack)],
        capture_output=True,
        text=True,
        timeout=PROBE_TIMEOUT_S,
        check=False,
    )
    assert done.returncode == 0, f"probe died with {done.returncode}: {done.stderr[-500:]}"
    return _checked_stack(json.loads(done.stdout), stack)


@pytest.mark.parametrize(
    ("kind", "built", "operations"),
    [
        ("trimmed", MAX_CURVE_DEPTH + 1, "GeometryError"),
        ("composite", MAX_CURVE_DEPTH, "ok"),
        ("mixed", MAX_CURVE_DEPTH, "ok"),
    ],
    ids=["trimmed", "composite", "mixed"],
)
def test_regression_deep_curve_nesting_raises_geometry_error(
    kind: str, built: int, operations: str
) -> None:
    """Refuses a 20,000-level chain while it is built; it used to overflow a thread's stack.

    A join measures itself while it is built, so the join that would nest MAX_CURVE_DEPTH + 1
    levels deep is refused and the curve left is MAX_CURVE_DEPTH deep, which evaluates. A trim
    measures only its base, so one trim past the cap is built and every operation on it is
    refused; the next trim is refused while it is built.
    """
    outcome = run_nested(kind, DEEP_LEVELS)
    expected = {"build": "GeometryError", "built": built}
    assert outcome == expected | dict.fromkeys(OPERATIONS, operations)


@pytest.mark.parametrize("stack", CAP_STACKS_BYTES, ids=lambda stack: f"{stack // KIB}KiB")
@pytest.mark.parametrize("kind", ["trimmed", "composite", "mixed"])
def test_curve_nesting_at_the_cap_evaluates_on_a_small_stack(kind: str, stack: int) -> None:
    """Evaluates every operation MAX_CURVE_DEPTH levels deep on a 128 KiB or 64 KiB stack."""
    outcome = run_nested(kind, MAX_CURVE_DEPTH, stack)
    assert outcome == dict.fromkeys(OPERATIONS, "ok")


def run_shared(shape: str, levels: int, stack: int) -> dict[str, object]:
    """Runs one probe of joins that share parts, built with model_construct, in a subprocess.

    Args:
        shape: "diamond" joins each level with a join of itself; "wide" joins 50 uses of one
            chain; "longest_first" and "longest_last" reach one chain by a short and a 3-level
            longer path, listing the longer path first or last.
        levels: Diamond steps, or how deep the deepest shared chain nests; the outer join adds
            one level, so a chain of MAX_CURVE_DEPTH levels makes the whole one too deep while
            the short path to the shared part stays 3 levels under the cap.
        stack: The thread's stack size in bytes.

    Returns:
        outcome: Call name to "ok" or the class of the E8sError it raised.
    """
    done = subprocess.run(
        [sys.executable, "-c", SHARED_PROBE, shape, str(levels), str(stack)],
        capture_output=True,
        text=True,
        timeout=PROBE_TIMEOUT_S,
        check=False,
    )
    assert done.returncode == 0, f"probe died with {done.returncode}: {done.stderr[-500:]}"
    return _checked_stack(json.loads(done.stdout), stack)


@pytest.mark.parametrize("stack", CAP_STACKS_BYTES, ids=lambda stack: f"{stack // KIB}KiB")
@pytest.mark.parametrize(
    ("shape", "levels"),
    [("diamond", DIAMOND_STEPS_AT_CAP), ("wide", MAX_CURVE_DEPTH - 1)],
    ids=["diamond", "wide"],
)
def test_regression_shared_parts_convert_on_a_small_stack(
    shape: str, levels: int, stack: int
) -> None:
    """Converts joins sharing parts innermost first; one converted late used to recurse."""
    outcome = run_shared(shape, levels, stack)
    assert outcome == dict.fromkeys(SHARED_OPERATIONS, "ok")


@pytest.mark.parametrize(
    ("shape", "levels"),
    [
        ("diamond", DIAMOND_STEPS_AT_CAP + 1),
        ("longest_first", MAX_CURVE_DEPTH),
        ("longest_last", MAX_CURVE_DEPTH),
    ],
    ids=["diamond", "longest_first", "longest_last"],
)
def test_regression_shared_parts_past_the_cap_raise_geometry_error(shape: str, levels: int) -> None:
    """Measures nesting by the longest path to a shared part, not by the first path seen."""
    outcome = run_shared(shape, levels, CAP_STACKS_BYTES[0])
    assert outcome == dict.fromkeys(SHARED_OPERATIONS, "GeometryError")


REFUSED_BELOW_BYTES = 128 * KIB


class _StackSizes:
    """Stands in for threading.stack_size, refusing sizes below a floor as aarch64 Linux does.

    Attributes:
        floor: The smallest size accepted.
        asked: Every size asked for, in order.
    """

    def __init__(self, floor: int) -> None:
        self.floor = floor
        self.asked: list[int] = []

    def __call__(self, size: int) -> int:
        self.asked.append(size)
        if size < self.floor:
            raise ValueError(f"size not valid: {size} bytes")
        return 0


def test_stack_size_steps_up_from_a_size_the_platform_refuses() -> None:
    sizes = _StackSizes(REFUSED_BELOW_BYTES)
    assert set_stack_size(16 * KIB, sizes, MAX_STACK_BYTES) == REFUSED_BELOW_BYTES
    assert sizes.asked == [16 * KIB, 32 * KIB, 64 * KIB, 128 * KIB]


def test_stack_size_keeps_a_size_the_platform_accepts() -> None:
    sizes = _StackSizes(REFUSED_BELOW_BYTES)
    assert set_stack_size(512 * KIB, sizes, MAX_STACK_BYTES) == 512 * KIB
    assert sizes.asked == [512 * KIB]


def test_stack_size_refuses_when_no_size_up_to_the_limit_is_accepted() -> None:
    sizes = _StackSizes(2 * MAX_STACK_BYTES)
    with pytest.raises(ValueError, match="no thread stack size"):
        set_stack_size(64 * KIB, sizes, MAX_STACK_BYTES)
    assert sizes.asked[-1] == MAX_STACK_BYTES
