#!/usr/bin/env python3

"""
runner_reference.py --- times the bench reference workload and prints one parseable line

Each run is a fresh process that times the workload the way a bench session does (the fastest
of RUNNER_ROUNDS rounds after one warm-up call) and prints:

    runner-reference: name=<w> version=<n> min=<s> median=<s> rounds=<n> python=<x.y.z>
        os=<platform> cpu=<model>

as one line. The nightly runs it five times before the bench step; `--summarize LOG` reads
those lines back and prints the median of the per-run minimums, the reference statistic, and
`--write LOG` turns the lines of nightly runs into tests/bench/runner_reference.json.

    uv run python -m scripts.runner_reference
    uv run python -m scripts.runner_reference --summarize runner-reference.log
    uv run python -m scripts.runner_reference --write runner-reference.log \
        --recorded-on "GitHub-hosted ubuntu-24.04 runner" --date 2026-11-30

Contains:
    RunLineError: a line is missing, malformed or disagrees with the other runs
    RunLine: one run's workload identity, times and machine
    RunLine.text(): formats the run as one parseable line
    parse_line(): reads one run line back
    read_run_lines(): reads every run line in a log from its marker on, ignoring other lines
    summarize(): checks the runs agree and formats the summary line
    reference_from_runs(): builds the non-provisional reference from the nightly's runs
    cpu_from_cpuinfo(): reads the CPU model from Linux /proc/cpuinfo text
    cpu_model(): returns this machine's CPU model, or "unknown"
    measure_run(): times the workload and returns this run's line
    main(): prints one run line, the summary of a log, or writes the reference file
"""

import argparse
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from tests.bench.reference_file import (
    REFERENCE_FILE,
    RunnerReference,
    reference_from_minimums,
    write_reference,
)
from tests.bench.runner_scale import (
    RUNNER_ROUNDS,
    WORKLOAD_NAME,
    WORKLOAD_VERSION,
    reference_workload,
    time_rounds,
)

LINE_PREFIX = "runner-reference:"
SUMMARY_PREFIX = "runner-reference-summary:"
FIELDS = ("name", "version", "min", "median", "rounds", "python", "os", "cpu")
CPUINFO = Path("/proc/cpuinfo")
CPUINFO_MODEL = "model name"
SYSCTL_CPU = ("sysctl", "-n", "machdep.cpu.brand_string")
UNKNOWN = "unknown"


class RunLineError(Exception):
    """Reports a run line that is missing, malformed or disagrees with the other runs."""


@dataclass(frozen=True)
class RunLine:
    """Holds one run's workload identity, times and machine.

    Attributes:
        name: Workload name.
        version: Workload version.
        min_s: Fastest round, in seconds; the run's contribution to the reference.
        median_s: Median round, in seconds.
        rounds: Number of timed rounds.
        python: Python version of the run.
        os: Platform string of the run.
        cpu: CPU model of the run.
    """

    name: str
    version: int
    min_s: float
    median_s: float
    rounds: int
    python: str
    os: str
    cpu: str

    def text(self) -> str:
        """Formats the run as one line of space-separated key=value fields."""
        values = (
            self.name,
            str(self.version),
            repr(self.min_s),
            repr(self.median_s),
            str(self.rounds),
            self.python,
            self.os,
            self.cpu,
        )
        fields = " ".join(
            f"{key}={_token(value)}" for key, value in zip(FIELDS, values, strict=True)
        )
        return f"{LINE_PREFIX} {fields}"


def _token(value: str) -> str:
    return "_".join(value.split()) or UNKNOWN


def parse_line(line: str) -> RunLine:
    """Reads one run line back.

    Args:
        line: A line printed by RunLine.text().

    Returns:
        run: The run it describes.
    """
    prefix, _, rest = line.strip().partition(" ")
    pairs = [field.partition("=") for field in rest.split()]
    keys = tuple(key for key, _, _ in pairs)
    if prefix != LINE_PREFIX or keys != FIELDS:
        raise RunLineError(f"E: not a run line: {line.strip()!r}")
    values = {key: value for key, _, value in pairs}
    try:
        return RunLine(
            name=values["name"],
            version=int(values["version"]),
            min_s=float(values["min"]),
            median_s=float(values["median"]),
            rounds=int(values["rounds"]),
            python=values["python"],
            os=values["os"],
            cpu=values["cpu"],
        )
    except ValueError as error:
        raise RunLineError(f"E: bad number in run line {line.strip()!r}: {error}") from error


def read_run_lines(log: Path) -> list[RunLine]:
    """Reads every run line in a log from its marker on, ignoring the other lines.

    A line copied from `gh run view --log` starts with the job, the step and a time stamp; the
    run is the text from the `runner-reference:` marker to the end of the line.

    Args:
        log: A file holding the output of several runs.

    Returns:
        runs: The runs, in log order; any malformed run line fails the whole log.
    """
    lines = log.read_text(encoding="utf-8").splitlines()
    marked = (line[line.find(LINE_PREFIX) :] for line in lines if LINE_PREFIX in line)
    runs = [parse_line(line) for line in marked]
    if not runs:
        raise RunLineError(f"E: {log} holds no {LINE_PREFIX} line")
    return runs


def _agreed(runs: Sequence[RunLine]) -> RunLine:
    identities = {(run.name, run.version, run.rounds, run.python) for run in runs}
    if len(identities) != 1:
        raise RunLineError(f"E: runs disagree on workload, rounds or Python: {sorted(identities)}")
    return runs[0]


def summarize(runs: Sequence[RunLine]) -> str:
    """Checks the runs share one workload, round count and Python, and formats the summary.

    Args:
        runs: The runs of one measurement.

    Returns:
        summary: One line with the median of the per-run minimums and their range.
    """
    first = _agreed(runs)
    minimums = [run.min_s for run in runs]
    return (
        f"{SUMMARY_PREFIX} name={first.name} version={first.version} runs={len(runs)} "
        f"median_of_min={statistics.median(minimums)!r} lowest={min(minimums)!r} "
        f"highest={max(minimums)!r} rounds={first.rounds} python={first.python}"
    )


def reference_from_runs(
    runs: Sequence[RunLine], recorded_on: str, recorded: date
) -> RunnerReference:
    """Builds the non-provisional reference from the nightly's runs of the current workload.

    Args:
        runs: The runs read from a nightly log.
        recorded_on: The runner the runs were measured on.
        recorded: Date of the nightly runs.

    Returns:
        reference: The median of the per-run minimums, with every run kept.
    """
    first = _agreed(runs)
    current = (WORKLOAD_NAME, WORKLOAD_VERSION, RUNNER_ROUNDS)
    if (first.name, first.version, first.rounds) != current:
        raise RunLineError(
            f"E: runs timed {first.name} v{first.version} with {first.rounds} rounds, the bench "
            f"times {WORKLOAD_NAME} v{WORKLOAD_VERSION} with {RUNNER_ROUNDS}"
        )
    minimums = [run.min_s for run in runs]
    return reference_from_minimums(minimums, first.python, recorded_on, recorded, provisional=False)


def cpu_from_cpuinfo(text: str) -> str | None:
    """Reads the CPU model from Linux /proc/cpuinfo text.

    Args:
        text: The contents of /proc/cpuinfo.

    Returns:
        model: The first "model name" value, or None when there is none.
    """
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == CPUINFO_MODEL and value.strip():
            return value.strip()
    return None


def cpu_model() -> str:
    """Returns this machine's CPU model, or "unknown" when the system does not say."""
    if CPUINFO.is_file():
        model = cpu_from_cpuinfo(CPUINFO.read_text(encoding="utf-8"))
        if model is not None:
            return model
    if sys.platform == "darwin":
        found = subprocess.run(SYSCTL_CPU, capture_output=True, text=True, check=False)
        if found.returncode == 0 and found.stdout.strip():
            return found.stdout.strip()
    return platform.processor() or UNKNOWN


def measure_run(
    work: Callable[[], object] = reference_workload,
    clock: Callable[[], float] = time.perf_counter,
    rounds: int = RUNNER_ROUNDS,
) -> RunLine:
    """Times the workload the way a bench session does and returns this run's line.

    Args:
        work: The workload to time; the reference workload unless a test injects one.
        clock: Monotonic clock in seconds.
        rounds: Number of timed rounds after one warm-up call.

    Returns:
        run: This run's times and machine.
    """
    times_s = time_rounds(work, rounds, clock)
    return RunLine(
        name=WORKLOAD_NAME,
        version=WORKLOAD_VERSION,
        min_s=min(times_s),
        median_s=statistics.median(times_s),
        rounds=rounds,
        python=platform.python_version(),
        os=platform.platform(),
        cpu=cpu_model(),
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Times the bench reference workload.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--summarize", type=Path, metavar="LOG", help="summarize a log of runs")
    mode.add_argument("--write", type=Path, metavar="LOG", help="write the reference from a log")
    parser.add_argument("--recorded-on", help="the runner the log's runs were measured on")
    parser.add_argument("--date", type=date.fromisoformat, help="date of the runs, YYYY-MM-DD")
    parser.add_argument("--out", type=Path, default=REFERENCE_FILE, help="reference file path")
    return parser


def _write(args: argparse.Namespace) -> str:
    if not (args.recorded_on and args.date):
        raise RunLineError("E: --write needs --recorded-on and --date")
    reference = reference_from_runs(read_run_lines(args.write), args.recorded_on, args.date)
    write_reference(args.out, reference)
    return f"Wrote {args.out}: {reference.seconds!r} s, median of {len(reference.runs)} runs"


def main(argv: Sequence[str] | None = None) -> int:
    """Prints one run line, the summary of a log, or writes the reference file from a log."""
    args = _parser().parse_args(argv)
    try:
        if args.write:
            text = _write(args)
        elif args.summarize:
            text = summarize(read_run_lines(args.summarize))
        else:
            text = measure_run().text()
    except RunLineError as error:
        print(error, file=sys.stderr)
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
