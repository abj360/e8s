#!/usr/bin/env python3

"""
test_runner_reference.py --- tests the script that measures the bench reference workload, offline

Contains:
    run(): builds a run line with some fields replaced
    test_run_line_format: one line of key=value fields with full-precision times
    test_run_line_round_trips: a printed line reads back unchanged
    test_run_line_joins_spaces_in_a_value: a CPU model with spaces stays one field
    test_parse_rejects_another_line: a wrong prefix, missing field or bad number fails
    test_read_run_lines_skips_other_output: only run lines count
    test_read_run_lines_fails_on_a_log_without_runs: an empty log never summarizes
    test_read_run_lines_reads_lines_copied_from_a_job_log: a job, step and time prefix is skipped
    test_read_run_lines_fails_on_a_garbled_run_line: one bad line among good ones fails closed
    test_summarize_takes_the_median_of_the_minimums: the reference statistic
    test_summarize_rejects_runs_that_disagree: mixed Pythons or rounds fail
    test_cpu_from_cpuinfo_reads_the_model_name: the first model name wins
    test_measure_run_times_the_bench_rounds: one warm-up, then RUNNER_ROUNDS timed rounds
    test_main_summarizes_a_log: --summarize prints the summary line
    test_main_fails_on_a_bad_log: an E: line on stderr and exit code 1
    test_reference_from_runs_is_not_provisional: nightly runs make the final reference
    test_reference_from_runs_rejects_another_round_count: runs of another statistic fail
    test_main_writes_a_reference_that_loads: --write output passes load_reference
    test_main_write_needs_the_runner_and_date: a reference without provenance is refused
"""

from collections.abc import Iterator
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from scripts.runner_reference import (
    RunLine,
    RunLineError,
    cpu_from_cpuinfo,
    main,
    measure_run,
    parse_line,
    read_run_lines,
    reference_from_runs,
    summarize,
)
from tests.bench.reference_file import load_reference
from tests.bench.runner_scale import RUNNER_ROUNDS, WORKLOAD_NAME, WORKLOAD_VERSION

LINE = (
    "runner-reference: name=lcg-loop-and-sort version=1 min=0.25 median=0.2625 rounds=10 "
    "python=3.14.0 os=Linux-6.8.0-x86_64 cpu=AMD_EPYC_7763"
)
MINIMUMS = (0.3, 0.1, 0.2, 0.9, 0.4)
SUMMARY = (
    "runner-reference-summary: name=lcg-loop-and-sort version=1 runs=5 median_of_min=0.3 "
    "lowest=0.1 highest=0.9 rounds=10 python=3.14.0"
)
CPUINFO = "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD EPYC 7763 64-Core\n"


def run(min_s: float = 0.25, python: str = "3.14.0", cpu: str = "AMD_EPYC_7763") -> RunLine:
    return RunLine(
        name=WORKLOAD_NAME,
        version=WORKLOAD_VERSION,
        min_s=min_s,
        median_s=0.2625,
        rounds=RUNNER_ROUNDS,
        python=python,
        os="Linux-6.8.0-x86_64",
        cpu=cpu,
    )


def _clock(readings: list[float]) -> Iterator[float]:
    return iter(readings)


def test_run_line_format() -> None:
    assert run().text() == LINE


def test_run_line_round_trips() -> None:
    assert parse_line(run(min_s=0.22870833298657089).text()) == run(min_s=0.22870833298657089)


def test_run_line_joins_spaces_in_a_value() -> None:
    line = run(cpu="AMD EPYC 7763 64-Core").text()
    assert line.endswith(" cpu=AMD_EPYC_7763_64-Core")
    assert parse_line(line).cpu == "AMD_EPYC_7763_64-Core"


@pytest.mark.parametrize(
    "line",
    [
        LINE.replace("runner-reference:", "runner-ref:"),
        LINE.replace(" rounds=10", ""),
        LINE.replace("min=0.25", "min=fast"),
    ],
)
def test_parse_rejects_another_line(line: str) -> None:
    with pytest.raises(RunLineError, match=r"^E: "):
        parse_line(line)


def test_read_run_lines_skips_other_output(tmp_path: Path) -> None:
    log = tmp_path / "runs.log"
    log.write_text(f"Resolved 40 packages\n{LINE}\n{run(min_s=0.3).text()}\n", encoding="utf-8")
    assert read_run_lines(log) == [run(), run(min_s=0.3)]


def test_read_run_lines_reads_lines_copied_from_a_job_log(tmp_path: Path) -> None:
    log = tmp_path / "runs.log"
    prefix = "tests, slow, fuzz and large benchmarks\tRun reference\t2026-11-29T12:30:17.9710434Z "
    log.write_text(f"{prefix}{LINE}\n{prefix}{run(min_s=0.3).text()}\n", encoding="utf-8")
    assert read_run_lines(log) == [run(), run(min_s=0.3)]


def test_read_run_lines_fails_on_a_garbled_run_line(tmp_path: Path) -> None:
    log = tmp_path / "runs.log"
    garbled = "runner-reference: name=lcg-loop-and-sort version=1 min=0.2"
    log.write_text(f"{LINE}\n{garbled}\n{run(min_s=0.3).text()}\n", encoding="utf-8")
    with pytest.raises(RunLineError, match=r"^E: not a run line"):
        read_run_lines(log)


def test_read_run_lines_fails_on_a_log_without_runs(tmp_path: Path) -> None:
    log = tmp_path / "runs.log"
    log.write_text("nothing here\n", encoding="utf-8")
    with pytest.raises(RunLineError, match="holds no runner-reference: line"):
        read_run_lines(log)


def test_summarize_takes_the_median_of_the_minimums() -> None:
    assert summarize([run(min_s=value) for value in MINIMUMS]) == SUMMARY


def test_summarize_rejects_runs_that_disagree() -> None:
    with pytest.raises(RunLineError, match="runs disagree"):
        summarize([run(), run(python="3.13.9")])


def test_cpu_from_cpuinfo_reads_the_model_name() -> None:
    assert cpu_from_cpuinfo(CPUINFO) == "AMD EPYC 7763 64-Core"
    assert cpu_from_cpuinfo("processor\t: 0\n") is None


def test_measure_run_times_the_bench_rounds() -> None:
    calls: list[int] = []
    readings = [float(n) * (1 + n % 3) for n in range(2 * RUNNER_ROUNDS)]
    ticks = _clock(sorted(readings))
    measured = measure_run(lambda: calls.append(1), lambda: next(ticks))
    assert len(calls) == RUNNER_ROUNDS + 1
    assert measured.rounds == RUNNER_ROUNDS
    assert (measured.name, measured.version) == (WORKLOAD_NAME, WORKLOAD_VERSION)
    pairs = sorted(readings)
    rounds = [pairs[2 * n + 1] - pairs[2 * n] for n in range(RUNNER_ROUNDS)]
    assert measured.min_s == min(rounds)


def test_main_summarizes_a_log(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "runs.log"
    log.write_text("".join(run(min_s=value).text() + "\n" for value in MINIMUMS), encoding="utf-8")
    assert main(["--summarize", str(log)]) == 0
    assert capsys.readouterr().out == SUMMARY + "\n"


def test_main_fails_on_a_bad_log(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "runs.log"
    log.write_text("nothing here\n", encoding="utf-8")
    assert main(["--summarize", str(log)]) == 1
    assert capsys.readouterr().err.startswith("E: ")


RUNNER = "GitHub-hosted ubuntu-24.04 runner"
RECORDED = date(2026, 11, 30)


def test_reference_from_runs_is_not_provisional() -> None:
    reference = reference_from_runs([run(min_s=value) for value in MINIMUMS], RUNNER, RECORDED)
    assert (reference.seconds, reference.runs) == (0.3, MINIMUMS)
    assert (reference.recorded_on, reference.recorded, reference.python) == (
        RUNNER,
        "2026-11-30",
        "3.14.0",
    )
    assert reference.provisional is False


def test_reference_from_runs_rejects_another_round_count() -> None:
    with pytest.raises(RunLineError, match=f"the bench times {WORKLOAD_NAME}"):
        reference_from_runs([replace(run(), rounds=RUNNER_ROUNDS + 1)], RUNNER, RECORDED)


def test_main_writes_a_reference_that_loads(tmp_path: Path) -> None:
    log, out = tmp_path / "runs.log", tmp_path / "reference.json"
    log.write_text("".join(run(min_s=value).text() + "\n" for value in MINIMUMS), encoding="utf-8")
    args = ["--write", str(log), "--recorded-on", RUNNER, "--date", "2026-11-30", "--out", str(out)]
    assert main(args) == 0
    assert load_reference(out) == reference_from_runs(
        [run(min_s=value) for value in MINIMUMS], RUNNER, RECORDED
    )


def test_main_write_needs_the_runner_and_date(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log, out = tmp_path / "runs.log", tmp_path / "reference.json"
    log.write_text(run().text() + "\n", encoding="utf-8")
    assert main(["--write", str(log), "--out", str(out)]) == 1
    assert capsys.readouterr().err == "E: --write needs --recorded-on and --date\n"
    assert not out.exists()
