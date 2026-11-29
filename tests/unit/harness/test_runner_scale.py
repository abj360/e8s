#!/usr/bin/env python3

"""
test_runner_scale.py --- tests the runner factor that scales gating benchmark budgets, offline

Every timing here comes from an injected clock, so no result depends on the machine.

Contains:
    fake_clock(): returns a clock that yields the given readings in order
    write_reference(): writes a reference file with some fields replaced
    test_factor_is_one_when_the_runner_matches_the_reference: same speed keeps budgets as strict
    test_factor_is_one_when_the_runner_is_faster: a faster runner never tightens budgets
    test_factor_is_two_when_the_runner_is_twice_as_slow: the factor is runner over reference
    test_factor_at_the_cap_passes: exactly MAX_FACTOR is accepted
    test_factor_above_the_cap_fails_with_an_e_line: a broken runner fails loudly
    test_non_positive_times_fail: a zero time cannot give a factor
    test_scale_derives_its_factor_from_the_two_times: the factor is never passed in
    test_scale_above_the_cap_cannot_be_built: a scale over the cap never exists
    test_runner_budget_lines_are_read_only: callers read the log, only budget() appends
    test_scaled_budget_is_never_below_the_base: a row's budget only grows
    test_row_stores_its_numbers_in_extra_info: the benchmark keeps raw and scaled budgets
    test_row_line_format: one terse line per scaled row, in milliseconds
    test_scale_line_warns_only_when_the_budgets_loosen: W: marks a slow runner
    test_runner_budget_logs_each_scaled_row: the session log gains one line per gating row
    test_measure_takes_the_fastest_timed_round: the warm-up is untimed, the minimum counts
    test_record_then_load_round_trips: a recorded file loads back unchanged
    test_committed_reference_matches_the_workload: the committed file fits the current workload
    test_missing_reference_fails_closed: no file, no factor
    test_invalid_json_reference_fails_closed: a corrupt file never passes
    test_reference_with_wrong_keys_fails_closed: a missing or extra key never passes
    test_reference_with_a_wrong_type_fails_closed: a string time never passes
    test_reference_with_a_zero_time_fails_closed: a zero reference time never passes
    test_reference_for_another_version_fails_closed: a stale workload version never passes
    test_reference_for_another_workload_fails_closed: another workload's time never passes
    test_reference_with_a_changed_digest_fails_closed: an edited workload needs a re-record
"""

import json
from collections.abc import Callable, Iterator
from dataclasses import asdict
from datetime import date
from pathlib import Path

import pytest

from tests.bench.runner_scale import (
    MAX_FACTOR,
    RECORD_COMMAND,
    REFERENCE_FILE,
    WORKLOAD_NAME,
    WORKLOAD_VERSION,
    RunnerBudget,
    RunnerScale,
    RunnerScaleError,
    load_reference,
    measure_runner_scale,
    record_reference,
    runner_factor,
    workload_digest,
)

RECORDED = date(2026, 11, 29)
MACHINE = "test machine"


def fake_clock(readings: list[float]) -> Callable[[], float]:
    ticks: Iterator[float] = iter(readings)
    return lambda: next(ticks)


def _reference(**changes: object) -> dict[str, object]:
    fields: dict[str, object] = {
        "workload": WORKLOAD_NAME,
        "version": WORKLOAD_VERSION,
        "digest": workload_digest(),
        "seconds": 0.25,
        "rounds": 10,
        "median_s": 0.26,
        "max_s": 0.3,
        "machine": MACHINE,
        "python": "3.14.0",
        "method": "fastest of 10 rounds",
        "recorded": RECORDED.isoformat(),
    }
    fields.update(changes)
    return fields


def write_reference(path: Path, **changes: object) -> Path:
    path.write_text(json.dumps(_reference(**changes)), encoding="utf-8")
    return path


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


def test_measure_takes_the_fastest_timed_round(tmp_path: Path) -> None:
    calls: list[int] = []
    reference = load_reference(write_reference(tmp_path / "reference.json"))
    clock = fake_clock([0.0, 0.6, 1.0, 1.5, 2.0, 2.7])
    scale = measure_runner_scale(reference, lambda: calls.append(1), clock, rounds=3)
    assert len(calls) == 4
    assert scale.runner_s == pytest.approx(0.5, abs=1e-12)
    assert scale.factor == pytest.approx(2.0, abs=1e-12)


def test_record_then_load_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "reference.json"
    clock = fake_clock([0.0, 0.3, 1.0, 1.25])
    recorded = record_reference(path, MACHINE, RECORDED, lambda: None, clock, rounds=2)
    assert load_reference(path) == recorded
    assert asdict(recorded) | {"python": "any"} == _reference(
        seconds=0.25, rounds=2, median_s=0.275, max_s=0.3, python="any", method=recorded.method
    )


def test_committed_reference_matches_the_workload() -> None:
    reference = load_reference(REFERENCE_FILE)
    assert reference.rounds >= 10
    assert reference.seconds <= reference.median_s <= reference.max_s


def test_missing_reference_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(RunnerScaleError, match=r"^E: absent\.json is missing; run uv run"):
        load_reference(tmp_path / "absent.json")


def test_invalid_json_reference_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "reference.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(RunnerScaleError, match="is not valid JSON"):
        load_reference(path)


def test_reference_with_wrong_keys_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "reference.json"
    fields = _reference()
    del fields["seconds"]
    path.write_text(json.dumps(fields), encoding="utf-8")
    with pytest.raises(RunnerScaleError, match="keys differ"):
        load_reference(path)


def test_reference_with_a_wrong_type_fails_closed(tmp_path: Path) -> None:
    path = write_reference(tmp_path / "reference.json", seconds="0.25")
    with pytest.raises(RunnerScaleError, match="seconds must be a positive time"):
        load_reference(path)


def test_reference_with_a_zero_time_fails_closed(tmp_path: Path) -> None:
    path = write_reference(tmp_path / "reference.json", seconds=0.0)
    with pytest.raises(RunnerScaleError, match="seconds must be a positive time"):
        load_reference(path)


def test_reference_for_another_version_fails_closed(tmp_path: Path) -> None:
    path = write_reference(tmp_path / "reference.json", version=WORKLOAD_VERSION + 1)
    with pytest.raises(
        RunnerScaleError, match=f"v{WORKLOAD_VERSION + 1}, the workload is"
    ) as raised:
        load_reference(path)
    assert str(raised.value).endswith(RECORD_COMMAND)


def test_reference_for_another_workload_fails_closed(tmp_path: Path) -> None:
    path = write_reference(tmp_path / "reference.json", workload="other")
    with pytest.raises(RunnerScaleError, match="recorded for other v"):
        load_reference(path)


def test_reference_with_a_changed_digest_fails_closed(tmp_path: Path) -> None:
    path = write_reference(tmp_path / "reference.json", digest="0" * 64)
    with pytest.raises(RunnerScaleError, match="the workload changed since") as raised:
        load_reference(path)
    assert str(raised.value).endswith(RECORD_COMMAND)
