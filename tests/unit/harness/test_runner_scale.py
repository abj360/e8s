#!/usr/bin/env python3

"""
test_runner_scale.py --- tests the runner factor that scales gating benchmark budgets, offline

Every timing here comes from an injected clock, so no result depends on the machine.

Contains:
    fake_clock(): returns a clock that yields the given readings in order
    test_factor_is_one_when_the_runner_matches_the_reference: same speed keeps budgets as strict
    test_factor_is_one_when_the_runner_is_faster: a faster runner never tightens budgets
    test_factor_is_two_when_the_runner_is_twice_as_slow: the factor is runner over reference
    test_factor_at_the_cap_passes: exactly MAX_FACTOR is accepted
    test_factor_above_the_cap_fails_with_an_e_line: a broken runner fails loudly
    test_non_positive_times_fail: a zero time cannot give a factor
    test_scale_derives_its_factor_from_the_two_times: the factor is never passed in
    test_scale_above_the_cap_cannot_be_built: a scale over the cap never exists
    test_runner_budget_lines_are_read_only: callers read the log, only budget() appends
    test_unscaled_scale_keeps_factor_one_past_the_cap: unscaled budgets never loosen or fail
    test_measure_can_leave_budgets_unscaled: the times are still measured and logged
    test_scaled_budget_is_never_below_the_base: a row's budget only grows
    test_row_stores_its_numbers_in_extra_info: the benchmark keeps raw and scaled budgets
    test_row_line_format: one terse line per scaled row, in milliseconds
    test_scale_line_warns_only_when_the_budgets_loosen: W: marks a slow runner
    test_runner_budget_logs_each_scaled_row: the session log gains one line per gating row
    test_measure_takes_the_fastest_timed_round: the warm-up is untimed, the minimum counts
    test_measure_times_runner_rounds_by_default: a session times RUNNER_ROUNDS rounds
"""

from collections.abc import Callable, Iterator

import pytest

from tests.bench.runner_scale import (
    MAX_FACTOR,
    RUNNER_ROUNDS,
    RunnerBudget,
    RunnerScale,
    RunnerScaleError,
    measure_runner_scale,
    runner_factor,
)


def fake_clock(readings: list[float]) -> Callable[[], float]:
    ticks: Iterator[float] = iter(readings)
    return lambda: next(ticks)


def test_factor_is_one_when_the_runner_matches_the_reference() -> None:
    assert runner_factor(0.25, 0.25) == 1.0


def test_factor_is_one_when_the_runner_is_faster() -> None:
    assert runner_factor(0.1, 0.25) == 1.0


def test_factor_is_two_when_the_runner_is_twice_as_slow() -> None:
    assert runner_factor(0.5, 0.25) == pytest.approx(2.0, abs=1e-12)


def test_factor_at_the_cap_passes() -> None:
    assert runner_factor(0.75, 0.25) == pytest.approx(MAX_FACTOR, abs=1e-12)


def test_factor_above_the_cap_fails_with_an_e_line() -> None:
    expected = "E: runner is 3.01x slower than the reference (cap 3.0)"
    with pytest.raises(RunnerScaleError) as raised:
        runner_factor(0.7525, 0.25)
    assert str(raised.value) == expected


def test_non_positive_times_fail() -> None:
    with pytest.raises(RunnerScaleError, match="must be positive"):
        runner_factor(0.0, 0.25)


def test_scale_derives_its_factor_from_the_two_times() -> None:
    assert RunnerScale(0.1, 0.25).factor == 1.0
    assert RunnerScale(0.5, 0.25).factor == 2.0


def test_scale_above_the_cap_cannot_be_built() -> None:
    with pytest.raises(RunnerScaleError, match=r"^E: runner is 4\.00x slower"):
        RunnerScale(1.0, 0.25)


def test_runner_budget_lines_are_read_only() -> None:
    budget = RunnerBudget(RunnerScale(0.25, 0.25))
    assert isinstance(budget.lines, tuple)
    assert budget.lines == ("Runner factor 1.00: workload 250.0 ms, reference 250.0 ms",)


def test_unscaled_scale_keeps_factor_one_past_the_cap() -> None:
    scale = RunnerScale(1.0, 0.25, scales_budgets=False)
    assert scale.factor == 1.0
    assert scale.scaled(0.02) == 0.02
    assert scale.line() == (
        "Runner factor 1.00 (unscaled, measured 4.00): workload 1000.0 ms, reference 250.0 ms"
    )
    with pytest.raises(RunnerScaleError, match="must be positive"):
        RunnerScale(0.0, 0.25, scales_budgets=False)


def test_measure_can_leave_budgets_unscaled() -> None:
    clock = fake_clock([0.0, 0.5, 1.0, 1.5])
    scale = measure_runner_scale(0.25, lambda: None, clock, rounds=2, scales_budgets=False)
    assert (scale.runner_s, scale.factor) == (0.5, 1.0)


def test_scaled_budget_is_never_below_the_base() -> None:
    fast = RunnerScale(0.1, 0.25)
    slow = RunnerScale(0.5, 0.25)
    assert fast.scaled(1.0) == 1.0
    assert slow.scaled(1.0) == pytest.approx(2.0, abs=1e-12)


def test_row_stores_its_numbers_in_extra_info() -> None:
    extra_info: dict[str, object] = {"tier": "M"}
    row = RunnerScale(0.5, 0.25).row("decode", 1.058, 1.0, extra_info)
    assert row.scaled_budget_s == 2.0
    assert extra_info == {
        "tier": "M",
        "factor": 2.0,
        "raw_s": 1.058,
        "budget_s": 1.0,
        "scaled_budget_s": 2.0,
    }


def test_row_line_format() -> None:
    clock_row = RunnerScale(0.3, 0.25).row("clock", 2.254e-7, 0.001)
    assert clock_row.line() == "clock: raw 0.0002254 ms, budget 1 ms x 1.20 = 1.2 ms"
    row = RunnerScale(0.3, 0.25).row("test_migrate::decode", 1.058, 1.0)
    assert row.line() == ("test_migrate::decode: raw 1058 ms, budget 1000 ms x 1.20 = 1200 ms")


def test_scale_line_warns_only_when_the_budgets_loosen() -> None:
    same = RunnerScale(0.25, 0.25)
    slow = RunnerScale(0.3, 0.25)
    assert same.line() == "Runner factor 1.00: workload 250.0 ms, reference 250.0 ms"
    assert slow.line() == "W: runner factor 1.20: workload 300.0 ms, reference 250.0 ms"


def test_runner_budget_logs_each_scaled_row() -> None:
    scale = RunnerScale(0.3, 0.25)
    budget = RunnerBudget(scale)
    extra_info: dict[str, object] = {}
    assert budget.budget("decode", 0.9, 1.0, extra_info) == pytest.approx(1.2, abs=1e-12)
    assert budget.budget("check_id", 0.015, 0.02) == pytest.approx(0.024, abs=1e-12)
    assert budget.lines == (
        "W: runner factor 1.20: workload 300.0 ms, reference 250.0 ms",
        "decode: raw 900 ms, budget 1000 ms x 1.20 = 1200 ms",
        "check_id: raw 15 ms, budget 20 ms x 1.20 = 24 ms",
    )
    assert extra_info["scaled_budget_s"] == pytest.approx(1.2, abs=1e-12)


def test_measure_takes_the_fastest_timed_round() -> None:
    calls: list[int] = []
    clock = fake_clock([0.0, 0.6, 1.0, 1.5, 2.0, 2.7])
    scale = measure_runner_scale(0.25, lambda: calls.append(1), clock, rounds=3)
    assert len(calls) == 4
    assert scale.runner_s == pytest.approx(0.5, abs=1e-12)
    assert scale.factor == pytest.approx(2.0, abs=1e-12)


def test_measure_times_runner_rounds_by_default() -> None:
    calls: list[int] = []
    clock = fake_clock([float(n) for n in range(2 * RUNNER_ROUNDS)])
    assert measure_runner_scale(1.0, lambda: calls.append(1), clock).factor == 1.0
    assert len(calls) == RUNNER_ROUNDS + 1
