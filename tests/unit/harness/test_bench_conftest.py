#!/usr/bin/env python3

"""
test_bench_conftest.py --- runs the bench conftest in a throwaway pytest session, offline

The runner factor is injected by replacing measure_runner_scale, and the reference by replacing
load_reference with a provisional one from an old Python, so no workload is timed and the
committed file is not read. The session holds two gating rows that request runner_budget and one
ratio row that does not.

Contains:
    run_bench_rows(): runs the copied bench conftest with an injected runner-to-reference ratio
    test_too_slow_runner_errors_every_gating_row: the cap fails each gating row and is logged
    test_scaled_rows_are_logged_in_the_summary: a slow runner passes with one line per row and
        the provisional and Python W: lines
"""

from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest

from tests.bench import reference_file, runner_scale
from tests.bench.reference_file import RunnerReference, reference_from_minimums
from tests.bench.runner_scale import RunnerScale

pytest_plugins = ["pytester"]

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BENCH_CONFTEST = PROJECT_ROOT / "tests" / "bench" / "conftest.py"
ROWS = """
def test_gated_first(runner_budget):
    assert 0.1 < runner_budget.budget("first", 0.1, 1.0)


def test_gated_second(runner_budget):
    assert 0.1 < runner_budget.budget("second", 0.1, 1.0)


def test_ratio_row():
    assert 2.0 < 6.0
"""
TOO_SLOW = 4.0
SLOW = 2.0
CAP_LINE = "E: runner is 4.00x slower than the reference (cap 3.0)"
OLD_PYTHON = "3.0.0"
MACHINE = "test machine"


def _provisional_reference() -> RunnerReference:
    return reference_from_minimums(
        [0.25], OLD_PYTHON, MACHINE, date(2026, 11, 30), provisional=True
    )


def _scale_with_ratio(ratio: float) -> Callable[[float], RunnerScale]:
    return lambda reference_s: RunnerScale(reference_s * ratio, reference_s)


def run_bench_rows(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, ratio: float
) -> pytest.RunResult:
    monkeypatch.setattr(runner_scale, "measure_runner_scale", _scale_with_ratio(ratio))
    monkeypatch.setattr(reference_file, "load_reference", _provisional_reference)
    pytester.syspathinsert(PROJECT_ROOT)
    pytester.makeini("[pytest]\n")
    pytester.makeconftest(BENCH_CONFTEST.read_text(encoding="utf-8"))
    pytester.makepyfile(ROWS)
    return pytester.runpytest_inprocess("-p", "no:cacheprovider")


def test_too_slow_runner_errors_every_gating_row(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = run_bench_rows(pytester, monkeypatch, TOO_SLOW)
    result.assert_outcomes(passed=1, errors=2)
    output = result.stdout.lines
    assert output.count(CAP_LINE) == 3
    assert any("ERROR at setup of test_gated_first" in line for line in output)
    assert any("ERROR at setup of test_gated_second" in line for line in output)


def test_scaled_rows_are_logged_in_the_summary(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = run_bench_rows(pytester, monkeypatch, SLOW)
    result.assert_outcomes(passed=3)
    output = result.stdout.lines
    assert any(line.startswith("W: runner factor 2.00: workload") for line in output)
    assert f"W: reference is provisional (recorded on {MACHINE})" in output
    assert any(
        line.startswith("W: runner Python ") and "reference's 3.0;" in line for line in output
    )
    assert "first: raw 100 ms, budget 1000 ms x 2.00 = 2000 ms" in output
    assert "second: raw 100 ms, budget 1000 ms x 2.00 = 2000 ms" in output
