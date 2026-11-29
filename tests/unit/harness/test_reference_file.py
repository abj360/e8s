#!/usr/bin/env python3

"""
test_reference_file.py --- tests reading, checking and writing the runner reference file, offline

Contains:
    reference_fields(): returns valid reference fields with some replaced
    write_fields(): writes reference fields to a file
    test_committed_reference_matches_the_workload: the committed file fits the current workload
    test_committed_reference_uses_the_bench_rounds: RUNNER_ROUNDS is the recorded round count
    test_written_reference_loads_back_unchanged: write then load round-trips
    test_reference_time_is_the_median_of_the_runs: the statistic over per-run minimums
    test_short_runs_stay_on_one_line: the JSON matches Prettier for a short list
    test_long_runs_fill_lines_of_a_hundred_columns: the JSON matches Prettier for a long list
    test_provisional_reference_logs_a_w_line: a Mac reference never ships silently
    test_other_python_minor_logs_a_w_line: the factor then includes the interpreter
    test_same_python_minor_logs_nothing: a patch release is not worth a line
    test_provisional_reference_on_ci_logs_unscaled_budgets: CI budgets stay as strict, loudly
    test_budgets_unscaled_only_for_a_provisional_reference_on_ci: the rule that keeps them so
    test_missing_reference_fails_closed: no file, no factor
    test_invalid_json_reference_fails_closed: a corrupt file never passes
    test_reference_with_wrong_keys_fails_closed: a missing or extra key never passes
    test_reference_with_a_wrong_type_fails_closed: a string time or flag never passes
    test_reference_with_a_zero_run_fails_closed: a zero run time never passes
    test_reference_without_runs_fails_closed: an empty run list never passes
    test_reference_whose_time_is_not_the_median_fails_closed: an edited time never passes
    test_reference_with_other_rounds_fails_closed: another statistic never passes
    test_reference_for_another_version_fails_closed: a stale workload version never passes
    test_reference_for_another_workload_fails_closed: another workload's time never passes
    test_reference_with_a_changed_digest_fails_closed: an edited workload needs a re-record
"""

import json
from datetime import date
from pathlib import Path

import pytest

from tests.bench.reference_file import (
    PRINT_WIDTH,
    RECORD_COMMAND,
    REFERENCE_FILE,
    REFERENCE_STATISTIC,
    budgets_unscaled,
    load_reference,
    reference_from_minimums,
    reference_json,
    reference_warnings,
    write_reference,
)
from tests.bench.runner_scale import (
    RUNNER_ROUNDS,
    WORKLOAD_NAME,
    WORKLOAD_VERSION,
    RunnerScaleError,
    workload_digest,
)

RECORDED = date(2026, 11, 30)
RUNNER = "GitHub-hosted ubuntu-24.04 runner"
PYTHON = "3.14.0"
MINIMUMS = (0.41, 0.4, 0.43, 0.39, 0.42)
LONG_RUNS = 7
LONG_RUN = 0.41234567890123456


def reference_fields(**changes: object) -> dict[str, object]:
    fields: dict[str, object] = {
        "workload": WORKLOAD_NAME,
        "version": WORKLOAD_VERSION,
        "digest": workload_digest(),
        "seconds": 0.25,
        "runs": [0.25],
        "rounds": RUNNER_ROUNDS,
        "statistic": REFERENCE_STATISTIC,
        "recorded_on": RUNNER,
        "python": PYTHON,
        "recorded": RECORDED.isoformat(),
        "provisional": False,
    }
    fields.update(changes)
    return fields


def write_fields(path: Path, **changes: object) -> Path:
    path.write_text(json.dumps(reference_fields(**changes)), encoding="utf-8")
    return path


def _loaded(tmp_path: Path, **changes: object) -> None:
    load_reference(write_fields(tmp_path / "reference.json", **changes))


def test_committed_reference_matches_the_workload() -> None:
    reference = load_reference(REFERENCE_FILE)
    assert reference.runs
    assert min(reference.runs) <= reference.seconds <= max(reference.runs)


def test_committed_reference_uses_the_bench_rounds() -> None:
    assert load_reference(REFERENCE_FILE).rounds == RUNNER_ROUNDS
    assert RUNNER_ROUNDS >= 10


def test_written_reference_loads_back_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "reference.json"
    reference = reference_from_minimums(MINIMUMS, PYTHON, RUNNER, RECORDED, provisional=False)
    write_reference(path, reference)
    assert load_reference(path) == reference


def test_reference_time_is_the_median_of_the_runs() -> None:
    reference = reference_from_minimums(MINIMUMS, PYTHON, RUNNER, RECORDED, provisional=False)
    assert reference.seconds == 0.41
    assert reference.runs == MINIMUMS
    assert reference.rounds == RUNNER_ROUNDS


def test_short_runs_stay_on_one_line() -> None:
    reference = reference_from_minimums(MINIMUMS, PYTHON, RUNNER, RECORDED, provisional=False)
    assert '\n  "runs": [0.41, 0.4, 0.43, 0.39, 0.42],\n' in reference_json(reference)


def test_long_runs_fill_lines_of_a_hundred_columns() -> None:
    runs = (LONG_RUN,) * LONG_RUNS
    text = reference_json(
        reference_from_minimums(runs, PYTHON, RUNNER, RECORDED, provisional=False)
    )
    four = ", ".join([repr(LONG_RUN)] * 4)
    three = ", ".join([repr(LONG_RUN)] * 3)
    assert f'\n  "runs": [\n    {four},\n    {three}\n  ],\n' in text
    assert len(f"    {four},") <= PRINT_WIDTH < len(f"    {four}, {LONG_RUN!r},")


def test_provisional_reference_logs_a_w_line() -> None:
    reference = reference_from_minimums([0.25], PYTHON, "a Mac", RECORDED, provisional=True)
    assert reference_warnings(reference, PYTHON, on_ci=False) == (
        "W: reference is provisional (recorded on a Mac)",
    )


def test_other_python_minor_logs_a_w_line() -> None:
    reference = reference_from_minimums([0.25], PYTHON, RUNNER, RECORDED, provisional=False)
    assert reference_warnings(reference, "3.13.9", on_ci=False) == (
        "W: runner Python 3.13.9 is not the reference's 3.14; the factor includes the interpreter",
    )


def test_same_python_minor_logs_nothing() -> None:
    reference = reference_from_minimums([0.25], PYTHON, RUNNER, RECORDED, provisional=False)
    assert reference_warnings(reference, "3.14.8", on_ci=True) == ()


def test_provisional_reference_on_ci_logs_unscaled_budgets() -> None:
    reference = reference_from_minimums([0.25], PYTHON, "a Mac", RECORDED, provisional=True)
    assert reference_warnings(reference, PYTHON, on_ci=True) == (
        "W: reference is provisional (recorded on a Mac)",
        "W: reference is provisional; budgets unscaled on CI",
    )


@pytest.mark.parametrize(
    ("provisional", "on_ci", "unscaled"),
    [(True, True, True), (True, False, False), (False, True, False), (False, False, False)],
)
def test_budgets_unscaled_only_for_a_provisional_reference_on_ci(
    provisional: bool, on_ci: bool, unscaled: bool
) -> None:
    reference = reference_from_minimums([0.25], PYTHON, RUNNER, RECORDED, provisional=provisional)
    assert budgets_unscaled(reference, on_ci=on_ci) is unscaled


def test_missing_reference_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(RunnerScaleError, match=r"^E: absent\.json is missing") as raised:
        load_reference(tmp_path / "absent.json")
    assert str(raised.value).endswith(RECORD_COMMAND)


def test_invalid_json_reference_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "reference.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(RunnerScaleError, match="is not valid JSON"):
        load_reference(path)


def test_reference_with_wrong_keys_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "reference.json"
    fields = reference_fields()
    del fields["provisional"]
    path.write_text(json.dumps(fields), encoding="utf-8")
    with pytest.raises(RunnerScaleError, match="keys differ"):
        load_reference(path)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("seconds", "0.25", "seconds must be a positive time"),
        ("provisional", "no", "provisional must be true or false"),
        ("rounds", True, "rounds must be an integer"),
    ],
)
def test_reference_with_a_wrong_type_fails_closed(
    tmp_path: Path, key: str, value: object, message: str
) -> None:
    with pytest.raises(RunnerScaleError, match=message):
        _loaded(tmp_path, **{key: value})


def test_reference_with_a_zero_run_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(RunnerScaleError, match="runs must be a positive time"):
        _loaded(tmp_path, runs=[0.25, 0.0])


def test_reference_without_runs_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(RunnerScaleError, match="runs must be a non-empty list"):
        _loaded(tmp_path, runs=[])


def test_reference_whose_time_is_not_the_median_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(RunnerScaleError, match="seconds is not the median of its runs"):
        _loaded(tmp_path, seconds=0.2, runs=[0.2, 0.3, 0.4])


def test_reference_with_other_rounds_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(RunnerScaleError, match=f"with {RUNNER_ROUNDS + 1} rounds per run"):
        _loaded(tmp_path, rounds=RUNNER_ROUNDS + 1)


def test_reference_for_another_version_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(
        RunnerScaleError, match=f"v{WORKLOAD_VERSION + 1}, the workload is"
    ) as raised:
        _loaded(tmp_path, version=WORKLOAD_VERSION + 1)
    assert str(raised.value).endswith(RECORD_COMMAND)


def test_reference_for_another_workload_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(RunnerScaleError, match="recorded for other v"):
        _loaded(tmp_path, workload="other")


def test_reference_with_a_changed_digest_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(RunnerScaleError, match="the workload changed since") as raised:
        _loaded(tmp_path, digest="0" * 64)
    assert str(raised.value).endswith(RECORD_COMMAND)
