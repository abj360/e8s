#!/usr/bin/env python3

"""
runner_scale.py --- scales the gating wall-clock budgets of the benchmarks to the runner's speed

A gating benchmark row compares an absolute wall-clock time with a budget set for the reference
machine, the nightly's ubuntu-24.04 runner. A shared runner can be 1.2x to 1.9x slower on one
night than on the next for the same code, so each session times a fixed reference workload,
divides by the reference time (reference_file.py reads it), and multiplies every gating budget
by that factor. The factor is never below 1.0, so a runner as fast as the reference or faster,
such as a developer's Mac, keeps every budget exactly as strict; above MAX_FACTOR the runner is
treated as broken and the gating rows fail. The workload imports no e8s code, so a change to the
library cannot move it.

Contains:
    RunnerScaleError: the reference file or the runner cannot give a trusted factor
    ScaledRow: one gating row's raw time, base budget and scaled budget
    RunnerScale: the session's two workload times and the factor derived from them
    RunnerScale.factor: max(1.0, runner / reference); a scale over MAX_FACTOR cannot be built;
        1.0 when the scale leaves budgets unscaled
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
    measure_runner_scale(): times the workload on this runner and returns its scale
"""

import hashlib
import inspect
import time
from collections.abc import Callable, MutableMapping, Sequence
from dataclasses import dataclass, field

import numpy as np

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


class RunnerScaleError(Exception):
    """Reports that the reference file or the runner cannot give a trusted factor."""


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
        scales_budgets: False keeps every budget unscaled (factor 1.0) whatever the times say.
    """

    runner_s: float
    reference_s: float
    scales_budgets: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        if self.scales_budgets:
            runner_factor(self.runner_s, self.reference_s)
        elif not (self.runner_s > 0.0 and self.reference_s > 0.0):
            raise RunnerScaleError(
                f"E: workload times must be positive: {self.runner_s}, {self.reference_s}"
            )

    @property
    def factor(self) -> float:
        """Returns max(1.0, runner_s / reference_s), or 1.0 when budgets stay unscaled."""
        if not self.scales_budgets:
            return 1.0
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
        measured = self.runner_s / self.reference_s
        unscaled = "" if self.scales_budgets else f" (unscaled, measured {measured:.2f})"
        return (
            f"{prefix} factor {self.factor:.2f}{unscaled}: workload "
            f"{self.runner_s * MS_PER_S:.1f} ms, reference {self.reference_s * MS_PER_S:.1f} ms"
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


def measure_runner_scale(
    reference_s: float,
    work: Callable[[], object] = reference_workload,
    clock: Callable[[], float] = time.perf_counter,
    rounds: int = RUNNER_ROUNDS,
    *,
    scales_budgets: bool = True,
) -> RunnerScale:
    """Times the workload on this runner and returns the factor against the reference.

    Args:
        reference_s: The recorded reference time, in seconds.
        work: The workload to time; the reference workload unless a test injects one.
        clock: Monotonic clock in seconds.
        rounds: Number of timed rounds; the fastest one counts.
        scales_budgets: False keeps the factor at 1.0; the times are still measured and logged.

    Returns:
        scale: The runner time, the reference time and the factor between them.
    """
    runner_s = min(time_rounds(work, rounds, clock))
    return RunnerScale(runner_s, reference_s, scales_budgets=scales_budgets)
