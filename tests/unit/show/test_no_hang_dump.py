#!/usr/bin/env python3

"""
test_no_hang_dump.py --- tests that no_hang_dump stops pytest's hang dump for the race tests

Each sleeper runs in its own pytest process with a 1 s hang dump and sleeps past it, so the dump
is written to that process's stderr unless the test cancels it.

Contains:
    test_sleeper_without_the_fixture_dumps_its_stack: shows the inner session's dump is armed
    test_sleeper_with_the_fixture_writes_no_dump: cancels the dump for the test that requests it
    test_race_tests_request_no_hang_dump: both racing-thread tests cancel the hang dump
"""

import importlib
from datetime import timedelta
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

SHOW_CONFTEST = Path(__file__).with_name("conftest.py")
RACE_MODULE = "tests.unit.show.test_commit_writes"
RACE_TESTS = ("test_one_winner_without_hard_links", "test_one_winner_creating_in_place")
FIXTURE = "no_hang_dump"
TIMEOUT_S = 1
SLEEP_S = 2.5
SUBPROCESS_TIMEOUT_S = 60.0
DUMP_HEADER = f"Timeout ({timedelta(seconds=TIMEOUT_S)})"
SLEEPER = """
import time

import pytest


{marker}
def test_sleeps_past_the_timeout():
    time.sleep({sleep_s})
"""


def _run_sleeper(pytester: pytest.Pytester, marker: str) -> pytest.RunResult:
    """Runs one sleeping test in a pytest process whose hang dump fires after TIMEOUT_S.

    Args:
        pytester: Pytester holding the throwaway session.
        marker: Decorator line put above the sleeping test, or an empty string.

    Returns:
        result: The inner session's outcome and output.
    """
    pytester.makeini("[pytest]\n")
    pytester.makeconftest(SHOW_CONFTEST.read_text(encoding="utf-8"))
    pytester.makepyfile(SLEEPER.format(marker=marker, sleep_s=SLEEP_S))
    return pytester.runpytest_subprocess(
        "-p",
        "no:cacheprovider",
        "-o",
        f"faulthandler_timeout={TIMEOUT_S}",
        timeout=SUBPROCESS_TIMEOUT_S,
    )


@pytest.mark.slow
def test_sleeper_without_the_fixture_dumps_its_stack(pytester: pytest.Pytester) -> None:
    result = _run_sleeper(pytester, "")
    result.assert_outcomes(passed=1)
    assert DUMP_HEADER in result.stderr.str()


@pytest.mark.slow
def test_sleeper_with_the_fixture_writes_no_dump(pytester: pytest.Pytester) -> None:
    result = _run_sleeper(pytester, f'@pytest.mark.usefixtures("{FIXTURE}")')
    result.assert_outcomes(passed=1)
    assert DUMP_HEADER not in result.stderr.str()
    assert DUMP_HEADER not in result.stdout.str()


@pytest.mark.parametrize("name", RACE_TESTS)
def test_race_tests_request_no_hang_dump(name: str) -> None:
    test = getattr(importlib.import_module(RACE_MODULE), name)
    marks: list[pytest.Mark] = getattr(test, "pytestmark", [])
    assert any(FIXTURE in mark.args for mark in marks if mark.name == "usefixtures")
