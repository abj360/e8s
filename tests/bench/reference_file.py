#!/usr/bin/env python3

"""
reference_file.py --- reads, checks and writes the committed runner reference time

The reference machine is the one the gating budgets were set on: the GitHub-hosted ubuntu-24.04
runner of the nightly. Its time is the median of the per-run minimums over several nightly runs,
each a fresh process timing the fastest of RUNNER_ROUNDS rounds. A file not yet measured there is
marked provisional, and every session that reads it logs a W: line until it is replaced. Any file
the current workload or round count cannot trust fails closed.

Contains:
    REFERENCE_STATISTIC: how the reference time is computed from the runs
    RunnerReference: the reference time, its runs and where they were measured
    load_reference(): reads the reference file and fails closed on anything it cannot trust
    budgets_unscaled(): tells whether a provisional reference must leave CI budgets unscaled
    reference_warnings(): lists the W: lines a session logs for this reference and runner
    reference_from_minimums(): builds a reference from the per-run minimums
    reference_json(): formats a reference as the committed JSON text
    write_reference(): writes a reference file
"""

import json
import re
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from tests.bench.runner_scale import (
    RUNNER_ROUNDS,
    WORKLOAD_NAME,
    WORKLOAD_VERSION,
    RunnerScaleError,
    workload_digest,
)

REFERENCE_FILE = Path(__file__).with_name("runner_reference.json")
REFERENCE_STATISTIC = (
    f"median of the per-run minimums; each run is a fresh process timing the fastest of "
    f"{RUNNER_ROUNDS} rounds after one warm-up call"
)
RECORD_COMMAND = (
    "uv run python -m scripts.runner_reference --write <nightly log> "
    '--recorded-on "<runner>" --date <YYYY-MM-DD>'
)
JSON_INDENT = 2
PRINT_WIDTH = 100
RUNS_BLOCK = re.compile(r'"runs": \[\n([^\]]*)\n {2}\]')
VERSION_PARTS = 2


@dataclass(frozen=True)
class RunnerReference:
    """Holds the reference time, the runs it came from and where they were measured.

    Attributes:
        workload: Name of the timed workload.
        version: Version of the workload; changing the workload bumps it.
        digest: SHA-256 of the workload's source and constants when it was measured.
        seconds: The reference time: the median of runs, in seconds.
        runs: Each run's fastest round, in seconds.
        rounds: Timed rounds per run; must equal RUNNER_ROUNDS.
        statistic: How seconds is computed from the runs.
        recorded_on: The machine the runs were measured on.
        python: Python version of the runs.
        recorded: ISO date of the measurement.
        provisional: True until the runs come from the nightly's runner.
    """

    workload: str
    version: int
    digest: str
    seconds: float
    runs: tuple[float, ...]
    rounds: int
    statistic: str
    recorded_on: str
    python: str
    recorded: str
    provisional: bool


def _reference_fields(path: Path) -> dict[str, object]:
    try:
        fields: object = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RunnerScaleError(f"E: {path.name} is missing; re-record: {RECORD_COMMAND}") from error
    except json.JSONDecodeError as error:
        raise RunnerScaleError(f"E: {path.name} is not valid JSON: {error}") from error
    if not isinstance(fields, dict):
        raise RunnerScaleError(f"E: {path.name} must hold one JSON object")
    keys = {str(key) for key in fields}
    expected = set(RunnerReference.__dataclass_fields__)
    if keys != expected:
        raise RunnerScaleError(f"E: {path.name} keys differ from {sorted(expected)}")
    return {str(key): value for key, value in fields.items()}


def _text(fields: dict[str, object], key: str) -> str:
    value = fields[key]
    if not isinstance(value, str):
        raise RunnerScaleError(f"E: reference field {key} must be a string, got {value!r}")
    return value


def _count(fields: dict[str, object], key: str) -> int:
    value = fields[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise RunnerScaleError(f"E: reference field {key} must be an integer, got {value!r}")
    return value


def _flag(fields: dict[str, object], key: str) -> bool:
    value = fields[key]
    if not isinstance(value, bool):
        raise RunnerScaleError(f"E: reference field {key} must be true or false, got {value!r}")
    return value


def _positive(key: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0.0:
        raise RunnerScaleError(f"E: reference field {key} must be a positive time, got {value!r}")
    return float(value)


def _runs(fields: dict[str, object], key: str) -> tuple[float, ...]:
    value = fields[key]
    if not isinstance(value, list) or not value:
        raise RunnerScaleError(f"E: reference field {key} must be a non-empty list of times")
    return tuple(_positive(key, item) for item in value)


def _parse_reference(fields: dict[str, object]) -> RunnerReference:
    return RunnerReference(
        workload=_text(fields, "workload"),
        version=_count(fields, "version"),
        digest=_text(fields, "digest"),
        seconds=_positive("seconds", fields["seconds"]),
        runs=_runs(fields, "runs"),
        rounds=_count(fields, "rounds"),
        statistic=_text(fields, "statistic"),
        recorded_on=_text(fields, "recorded_on"),
        python=_text(fields, "python"),
        recorded=_text(fields, "recorded"),
        provisional=_flag(fields, "provisional"),
    )


def _check_workload(path: Path, reference: RunnerReference) -> None:
    if (reference.workload, reference.version) != (WORKLOAD_NAME, WORKLOAD_VERSION):
        raise RunnerScaleError(
            f"E: {path.name} was recorded for {reference.workload} v{reference.version}, the "
            f"workload is {WORKLOAD_NAME} v{WORKLOAD_VERSION}; re-record: {RECORD_COMMAND}"
        )
    if reference.digest != workload_digest():
        raise RunnerScaleError(
            f"E: the workload changed since {path.name} was recorded; bump WORKLOAD_VERSION, "
            f"then re-record: {RECORD_COMMAND}"
        )


def _check_statistic(path: Path, reference: RunnerReference) -> None:
    if (reference.rounds, reference.statistic) != (RUNNER_ROUNDS, REFERENCE_STATISTIC):
        raise RunnerScaleError(
            f"E: {path.name} was measured with {reference.rounds} rounds per run, the bench "
            f"times {RUNNER_ROUNDS}; re-record: {RECORD_COMMAND}"
        )
    if reference.seconds != statistics.median(reference.runs):
        raise RunnerScaleError(f"E: {path.name} seconds is not the median of its runs")


def load_reference(path: Path = REFERENCE_FILE) -> RunnerReference:
    """Reads the reference file and checks the current workload and round count can trust it.

    Args:
        path: The committed reference file.

    Returns:
        reference: The reference time, its runs and where they were measured.
    """
    reference = _parse_reference(_reference_fields(path))
    _check_workload(path, reference)
    _check_statistic(path, reference)
    return reference


def _minor(version: str) -> str:
    return ".".join(version.split(".")[:VERSION_PARTS])


def budgets_unscaled(reference: RunnerReference, *, on_ci: bool) -> bool:
    """Tells whether the gating budgets must stay unscaled for this reference.

    A provisional reference comes from a machine faster than the nightly runner, so on CI its
    factor would loosen every budget; there the budgets stay exactly as strict as unscaled.

    Args:
        reference: The loaded reference.
        on_ci: True on a GitHub Actions runner.

    Returns:
        unscaled: True for a provisional reference on CI.
    """
    return reference.provisional and on_ci


def reference_warnings(
    reference: RunnerReference, runner_python: str, *, on_ci: bool
) -> tuple[str, ...]:
    """Lists the W: lines a session logs for this reference on this runner.

    Args:
        reference: The loaded reference.
        runner_python: This runner's Python version, such as 3.14.8.
        on_ci: True on a GitHub Actions runner.

    Returns:
        warnings: One line while the reference is provisional, one more when that leaves CI
            budgets unscaled, and one when the Python minors differ.
    """
    warnings: list[str] = []
    if reference.provisional:
        warnings.append(f"W: reference is provisional (recorded on {reference.recorded_on})")
    if budgets_unscaled(reference, on_ci=on_ci):
        warnings.append("W: reference is provisional; budgets unscaled on CI")
    if _minor(runner_python) != _minor(reference.python):
        warnings.append(
            f"W: runner Python {runner_python} is not the reference's {_minor(reference.python)}; "
            "the factor includes the interpreter"
        )
    return tuple(warnings)


def reference_from_minimums(
    minimums: Sequence[float],
    python: str,
    recorded_on: str,
    recorded: date,
    *,
    provisional: bool,
) -> RunnerReference:
    """Builds a reference from the per-run minimums of the current workload.

    Args:
        minimums: Each run's fastest round, in seconds.
        python: Python version of the runs.
        recorded_on: The machine the runs were measured on.
        recorded: Date of the measurement.
        provisional: True unless the runs come from the nightly's runner.

    Returns:
        reference: The reference whose time is the median of the minimums.
    """
    if not minimums:
        raise RunnerScaleError("E: a reference needs at least one run")
    return RunnerReference(
        workload=WORKLOAD_NAME,
        version=WORKLOAD_VERSION,
        digest=workload_digest(),
        seconds=statistics.median(minimums),
        runs=tuple(minimums),
        rounds=RUNNER_ROUNDS,
        statistic=REFERENCE_STATISTIC,
        recorded_on=recorded_on,
        python=python,
        recorded=recorded.isoformat(),
        provisional=provisional,
    )


def _filled(items: list[str], indent: str) -> str:
    lines: list[str] = []
    current = ""
    for item in items:
        candidate = f"{current}, {item}" if current else item
        if current and len(f"{indent}{candidate},") > PRINT_WIDTH:
            lines.append(current)
            candidate = item
        current = candidate
    return ",\n".join(indent + line for line in [*lines, current])


def _runs_layout(match: re.Match[str]) -> str:
    items = [item.strip() for item in match[1].split(",\n")]
    inline = '"runs": [' + ", ".join(items) + "]"
    if len(f"{' ' * JSON_INDENT}{inline},") <= PRINT_WIDTH:
        return inline
    return f'"runs": [\n{_filled(items, " " * 2 * JSON_INDENT)}\n{" " * JSON_INDENT}]'


def reference_json(reference: RunnerReference) -> str:
    """Formats a reference as JSON the way Prettier prints it, so the file passes the lint gate.

    Args:
        reference: The reference to format.

    Returns:
        text: Two-space JSON; the runs list stays on one line when it fits in 100 columns,
            else its numbers fill lines of up to 100 columns.
    """
    text = json.dumps(asdict(reference), indent=JSON_INDENT)
    return RUNS_BLOCK.sub(_runs_layout, text) + "\n"


def write_reference(path: Path, reference: RunnerReference) -> None:
    """Writes a reference file."""
    path.write_text(reference_json(reference), encoding="utf-8")
