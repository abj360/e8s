#!/usr/bin/env python3

"""
runner_scale.py --- scales the gating wall-clock budgets of the benchmarks to the runner's speed

A gating benchmark row compares an absolute wall-clock time with a budget set on the reference
machine. A shared runner can be 1.2x to 1.9x slower on one night than on the next for the same
code, so each session times a fixed reference workload, divides by the time recorded once on the
reference machine, and multiplies every gating budget by that factor. The factor is never below
1.0, so a runner as fast as the reference keeps every budget exactly as strict; above MAX_FACTOR
the runner is treated as broken and the gating rows fail. The workload imports no e8s code, so a
change to the library cannot move it.

Contains:
    RunnerScaleError: the reference file or the runner cannot give a trusted factor
    RunnerReference: the reference workload time recorded on the reference machine
    ScaledRow: one gating row's raw time, base budget and scaled budget
    RunnerScale: the session's two workload times and the factor derived from them
    RunnerScale.factor: max(1.0, runner / reference); a scale over MAX_FACTOR cannot be built
    RunnerScale.scaled(): returns a base budget multiplied by the factor
    RunnerScale.row(): scales one row's budget and keeps its raw time beside it
    RunnerScale.line(): formats the factor as one log line
    RunnerBudget: the session's scale plus one log line per scaled row
    RunnerBudget.lines: the log so far, read-only
    RunnerBudget.budget(): scales one row's budget, logs it and returns the scaled budget
    reference_workload(): runs the fixed CPU-bound workload and returns its checksum
    workload_digest(): hashes the workload's source and constants
    time_rounds(): times a workload over several rounds with an injected clock
    runner_factor(): divides the runner time by the reference time, floored at 1.0 and capped
    load_reference(): reads and checks the committed reference file
    measure_runner_scale(): times the workload on this runner and returns its scale
    record_reference(): times the workload on this machine and writes the reference file
    main(): records the reference file from the command line
"""

import argparse
import hashlib
import inspect
import json
import platform
import statistics
import time
from collections.abc import Callable, MutableMapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

REFERENCE_FILE = Path(__file__).with_name("runner_reference.json")
WORKLOAD_NAME = "lcg-loop-and-sort"
WORKLOAD_VERSION = 1
MAX_FACTOR = 3.0
RUNNER_ROUNDS = 10
LOOP_ITERATIONS = 2_500_000
LCG_MULTIPLIER = 1_103_515_245
LCG_INCREMENT = 12_345
LCG_MODULUS = 2**31
ARRAY_SIZE = 400_000
MS_PER_S = 1_000.0
JSON_INDENT = 2
RECORD_COMMAND = 'uv run python tests/bench/runner_scale.py --record "<machine description>"'


class RunnerScaleError(Exception):
    """Reports that the reference file or the runner cannot give a trusted factor."""


@dataclass(frozen=True)
class RunnerReference:
    """Holds the reference workload time recorded on the reference machine.

    Attributes:
        workload: Name of the timed workload.
        version: Version of the workload; changing the workload bumps it.
        digest: SHA-256 of the workload's source and constants when it was recorded.
        seconds: Fastest of the recorded rounds, in seconds.
        rounds: Number of rounds timed.
        median_s: Median of the recorded rounds, in seconds.
        max_s: Slowest of the recorded rounds, in seconds.
        machine: Description of the reference machine.
        python: Python version that recorded it.
        method: How the time was measured.
        recorded: ISO date of the recording.
    """

    workload: str
    version: int
    digest: str
    seconds: float
    rounds: int
    median_s: float
    max_s: float
    machine: str
    python: str
    method: str
    recorded: str


@dataclass(frozen=True)
class ScaledRow:
    """Holds one gating row's raw time beside its base and scaled budgets.

    Attributes:
        name: Name of the gating row.
        raw_s: Measured time, with the same statistic the row always gated on.
        budget_s: Budget set on the reference machine.
        factor: Runner factor of the session, never below 1.0.
    """

    name: str
    raw_s: float
    budget_s: float
    factor: float

    @property
    def scaled_budget_s(self) -> float:
        """Returns the budget multiplied by the factor; never below budget_s."""
        return self.budget_s * self.factor

    def line(self) -> str:
        """Formats the row as one log line, times in milliseconds to four significant digits."""
        return (
            f"{self.name}: raw {self.raw_s * MS_PER_S:.4g} ms, budget "
            f"{self.budget_s * MS_PER_S:.4g} ms x {self.factor:.2f} = "
            f"{self.scaled_budget_s * MS_PER_S:.4g} ms"
        )

    def extra_info(self) -> dict[str, float]:
        """Returns the numbers a benchmark stores in its extra_info."""
        return {
            "factor": self.factor,
            "raw_s": self.raw_s,
            "budget_s": self.budget_s,
            "scaled_budget_s": self.scaled_budget_s,
        }


@dataclass(frozen=True)
class RunnerScale:
    """Holds the session's two workload times; the factor is derived from them.

    Attributes:
        runner_s: Fastest workload round on this runner, in seconds.
        reference_s: Recorded reference time, in seconds.
    """

    runner_s: float
    reference_s: float

    def __post_init__(self) -> None:
        runner_factor(self.runner_s, self.reference_s)

    @property
    def factor(self) -> float:
        """Returns max(1.0, runner_s / reference_s); construction already rejected the cap."""
        return runner_factor(self.runner_s, self.reference_s)

    def scaled(self, budget_s: float) -> float:
        """Returns a base budget multiplied by the factor."""
        return budget_s * self.factor

    def row(
        self,
        name: str,
        raw_s: float,
        budget_s: float,
        extra_info: MutableMapping[str, object] | None = None,
    ) -> ScaledRow:
        """Scales one row's budget and stores the numbers in a benchmark's extra_info.

        Args:
            name: Name of the gating row, for the log line.
            raw_s: Measured time, with the statistic the row gates on.
            budget_s: Budget set on the reference machine.
            extra_info: A benchmark's extra_info to update, if the row has one.

        Returns:
            scaled_row: The raw time beside the base and scaled budgets.
        """
        scaled_row = ScaledRow(name, raw_s, budget_s, self.factor)
        if extra_info is not None:
            extra_info.update(scaled_row.extra_info())
        return scaled_row

    def line(self) -> str:
        """Formats the factor as one log line, with W: when it loosens the budgets."""
        prefix = "W: runner" if self.factor > 1.0 else "Runner"
        return (
            f"{prefix} factor {self.factor:.2f}: workload {self.runner_s * MS_PER_S:.1f} ms, "
            f"reference {self.reference_s * MS_PER_S:.1f} ms"
        )


class RunnerBudget:
    """Scales the gating budgets of one session and keeps a log line per scaled row.

    Attributes:
        scale: The session's runner factor.
    """

    def __init__(self, scale: RunnerScale, notes: Sequence[str] = ()) -> None:
        self.scale = scale
        self._lines = [scale.line(), *notes]

    @property
    def lines(self) -> tuple[str, ...]:
        """Returns the factor's line, any notes, then one line per scaled row, in order."""
        return tuple(self._lines)

    def budget(
        self,
        name: str,
        raw_s: float,
        budget_s: float,
        extra_info: MutableMapping[str, object] | None = None,
    ) -> float:
        """Scales one row's budget, logs the row and returns the scaled budget.

        Args:
            name: Name of the gating row, for the log line.
            raw_s: Measured time, with the statistic the row gates on.
            budget_s: Budget set on the reference machine.
            extra_info: A benchmark's extra_info to update, if the row has one.

        Returns:
            scaled_budget_s: budget_s multiplied by the runner factor.
        """
        scaled_row = self.scale.row(name, raw_s, budget_s, extra_info)
        self._lines.append(scaled_row.line())
        return scaled_row.scaled_budget_s


def reference_workload() -> int:
    """Runs the fixed CPU-bound workload: a pure Python loop, then a numpy sine and sort.

    Returns:
        checksum: A value derived from every step, so no step can be skipped.
    """
    state = 0
    for n in range(LOOP_ITERATIONS):
        state = (state * LCG_MULTIPLIER + LCG_INCREMENT + n) % LCG_MODULUS
    ordered = np.sort(np.sin(np.arange(ARRAY_SIZE, dtype=np.float64) + state))
    return state ^ int(np.argmax(ordered >= 0.0))


def workload_digest() -> str:
    """Hashes the workload's source and constants, so any change to it is detected.

    Returns:
        digest: Hex SHA-256 of the source of reference_workload and its constants.
    """
    constants = (LOOP_ITERATIONS, LCG_MULTIPLIER, LCG_INCREMENT, LCG_MODULUS, ARRAY_SIZE)
    text = inspect.getsource(reference_workload) + repr(constants)
    return hashlib.sha256(text.encode()).hexdigest()


def time_rounds(
    work: Callable[[], object], rounds: int, clock: Callable[[], float] = time.perf_counter
) -> list[float]:
    """Times a workload over several rounds after one untimed warm-up call.

    Args:
        work: The workload to time.
        rounds: Number of timed rounds.
        clock: Monotonic clock in seconds.

    Returns:
        times_s: The time of each round, in seconds.
    """
    work()
    times_s: list[float] = []
    for _ in range(rounds):
        start = clock()
        work()
        times_s.append(clock() - start)
    return times_s


def runner_factor(runner_s: float, reference_s: float, cap: float = MAX_FACTOR) -> float:
    """Divides the runner time by the reference time, floored at 1.0 and capped.

    Args:
        runner_s: Fastest workload round on this runner, in seconds.
        reference_s: Recorded reference time, in seconds.
        cap: Largest factor accepted before the runner is treated as broken.

    Returns:
        factor: max(1.0, runner_s / reference_s).
    """
    if not (runner_s > 0.0 and reference_s > 0.0):
        raise RunnerScaleError(f"E: workload times must be positive: {runner_s}, {reference_s}")
    factor = max(1.0, runner_s / reference_s)
    if factor > cap:
        raise RunnerScaleError(
            f"E: runner is {factor:.2f}x slower than the reference (cap {cap:.1f})"
        )
    return factor


def _reference_fields(path: Path) -> dict[str, object]:
    try:
        fields: object = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RunnerScaleError(f"E: {path.name} is missing; run {RECORD_COMMAND}") from error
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


def _seconds(fields: dict[str, object], key: str) -> float:
    value = fields[key]
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0.0:
        raise RunnerScaleError(f"E: reference field {key} must be a positive time, got {value!r}")
    return float(value)


def _parse_reference(fields: dict[str, object]) -> RunnerReference:
    return RunnerReference(
        workload=_text(fields, "workload"),
        version=_count(fields, "version"),
        digest=_text(fields, "digest"),
        seconds=_seconds(fields, "seconds"),
        rounds=_count(fields, "rounds"),
        median_s=_seconds(fields, "median_s"),
        max_s=_seconds(fields, "max_s"),
        machine=_text(fields, "machine"),
        python=_text(fields, "python"),
        method=_text(fields, "method"),
        recorded=_text(fields, "recorded"),
    )


def load_reference(path: Path = REFERENCE_FILE) -> RunnerReference:
    """Reads the reference file and checks it was recorded with the current workload.

    Args:
        path: The committed reference file.

    Returns:
        reference: The recorded reference time and how it was measured.
    """
    reference = _parse_reference(_reference_fields(path))
    if (reference.workload, reference.version) != (WORKLOAD_NAME, WORKLOAD_VERSION):
        raise RunnerScaleError(
            f"E: {path.name} was recorded for {reference.workload} v{reference.version}, the "
            f"workload is {WORKLOAD_NAME} v{WORKLOAD_VERSION}; on the reference machine run "
            f"{RECORD_COMMAND}"
        )
    if reference.digest != workload_digest():
        raise RunnerScaleError(
            f"E: the workload changed since {path.name} was recorded; bump WORKLOAD_VERSION, "
            f"then on the reference machine run {RECORD_COMMAND}"
        )
    return reference


def measure_runner_scale(
    reference: RunnerReference,
    work: Callable[[], object] = reference_workload,
    clock: Callable[[], float] = time.perf_counter,
    rounds: int = RUNNER_ROUNDS,
) -> RunnerScale:
    """Times the workload on this runner and returns the factor against the reference.

    Args:
        reference: The recorded reference time.
        work: The workload to time; the reference workload unless a test injects one.
        clock: Monotonic clock in seconds.
        rounds: Number of timed rounds; the fastest one counts.

    Returns:
        scale: The runner time, the reference time and the factor between them.
    """
    runner_s = min(time_rounds(work, rounds, clock))
    return RunnerScale(runner_s, reference.seconds)


def record_reference(
    path: Path,
    machine: str,
    today: date,
    work: Callable[[], object] = reference_workload,
    clock: Callable[[], float] = time.perf_counter,
    rounds: int = RUNNER_ROUNDS,
) -> RunnerReference:
    """Times the workload on this machine and writes the reference file.

    Args:
        path: The reference file to write.
        machine: Description of this machine: model, chip, operating system.
        today: Date of the recording.
        work: The workload to time.
        clock: Monotonic clock in seconds.
        rounds: Number of timed rounds; the fastest one is the reference.

    Returns:
        reference: What was written.
    """
    times_s = time_rounds(work, rounds, clock)
    reference = RunnerReference(
        workload=WORKLOAD_NAME,
        version=WORKLOAD_VERSION,
        digest=workload_digest(),
        seconds=min(times_s),
        rounds=rounds,
        median_s=statistics.median(times_s),
        max_s=max(times_s),
        machine=machine,
        python=platform.python_version(),
        method=(
            f"fastest of {rounds} time.perf_counter rounds after one warm-up call, on a quiet "
            "machine; the factor uses the same statistic and number of rounds"
        ),
        recorded=today.isoformat(),
    )
    path.write_text(json.dumps(asdict(reference), indent=JSON_INDENT) + "\n", encoding="utf-8")
    return reference


def main(argv: Sequence[str] | None = None) -> None:
    """Records the reference file from the command line and prints the result."""
    parser = argparse.ArgumentParser(description="Records the runner reference time.")
    parser.add_argument("--record", required=True, metavar="MACHINE", help="machine description")
    args = parser.parse_args(argv)
    reference = record_reference(REFERENCE_FILE, args.record, datetime.now(UTC).date())
    fastest, median, slowest = (
        reference.seconds * MS_PER_S,
        reference.median_s * MS_PER_S,
        reference.max_s * MS_PER_S,
    )
    print(
        f"Recorded {reference.workload} v{reference.version}: {fastest:.1f} ms "
        f"(median {median:.1f} ms, max {slowest:.1f} ms)"
    )


if __name__ == "__main__":
    main()
