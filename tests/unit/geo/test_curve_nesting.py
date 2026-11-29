#!/usr/bin/env python3

"""
test_curve_nesting.py --- tests that deeply nested joins and trims fail closed, never crash

Each case runs in a subprocess on a thread with a small stack (512 KiB, macOS's default for a
thread; 128 KiB, musl's; and 64 KiB), so a stack overflow kills the subprocess and fails the
test instead of the test runner.

Contains:
    run_nested(): runs one nesting probe in a subprocess and returns its outcome per call
    test_regression_deep_curve_nesting_raises_geometry_error: refuses a 20,000-level chain of
        trims or joins with GeometryError instead of overflowing the stack
    test_curve_nesting_at_the_cap_evaluates_on_a_small_stack: evaluates trims, joins and both
        alternating, MAX_CURVE_DEPTH levels deep, with every operation on 128 KiB and 64 KiB
        thread stacks
"""

import json
import subprocess
import sys

import pytest

from e8s.geo.curves import MAX_CURVE_DEPTH

SMALL_STACK_BYTES = 512 * 1024
KIB = 1024
CAP_STACKS_BYTES = (128 * KIB, 64 * KIB)
DEEP_LEVELS = 20_000
PROBE_TIMEOUT_S = 120
OPERATIONS = ("length", "point_at", "tangent_at", "_breaks", "to_polyline", "project")
PROBE = """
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
    for name, call in calls.items():
        try:
            call(curve)
            outcome[name] = "ok"
        except E8sError as error:
            outcome[name] = type(error).__name__

threading.stack_size(stack)
thread = threading.Thread(target=run)
thread.start()
thread.join()
print(json.dumps(outcome))
"""


def run_nested(kind: str, levels: int, stack: int = SMALL_STACK_BYTES) -> dict[str, str]:
    """Runs one nesting probe in a subprocess on a thread with a small stack.

    Args:
        kind: "trimmed" nests substrings, "composite" nests one-part joins, "mixed" alternates.
        levels: How many levels to nest.
        stack: The thread's stack size in bytes.

    Returns:
        outcome: Call name to "ok" or the class of the E8sError it raised; "build" names the
            error that stopped the nesting, if one did.
    """
    done = subprocess.run(
        [sys.executable, "-c", PROBE, kind, str(levels), str(stack)],
        capture_output=True,
        text=True,
        timeout=PROBE_TIMEOUT_S,
        check=False,
    )
    assert done.returncode == 0, f"probe died with {done.returncode}: {done.stderr[-500:]}"
    outcome: dict[str, str] = json.loads(done.stdout)
    return outcome


@pytest.mark.parametrize(
    ("kind", "build"),
    [("trimmed", {"build": "GeometryError"}), ("composite", {})],
    ids=["trimmed", "composite"],
)
def test_regression_deep_curve_nesting_raises_geometry_error(
    kind: str, build: dict[str, str]
) -> None:
    """Refuses 20,000 nested levels with GeometryError; the core used to overflow its stack.

    A trim measures its base while it is built, so nesting stops past the cap; a one-part join
    measures nothing, so the chain builds and every operation on it is refused.
    """
    outcome = run_nested(kind, DEEP_LEVELS)
    assert outcome == build | dict.fromkeys(OPERATIONS, "GeometryError")


@pytest.mark.parametrize("stack", CAP_STACKS_BYTES, ids=lambda stack: f"{stack // KIB}KiB")
@pytest.mark.parametrize("kind", ["trimmed", "composite", "mixed"])
def test_curve_nesting_at_the_cap_evaluates_on_a_small_stack(kind: str, stack: int) -> None:
    """Evaluates every operation MAX_CURVE_DEPTH levels deep on a 128 KiB or 64 KiB stack."""
    outcome = run_nested(kind, MAX_CURVE_DEPTH, stack)
    assert outcome == dict.fromkeys(OPERATIONS, "ok")
