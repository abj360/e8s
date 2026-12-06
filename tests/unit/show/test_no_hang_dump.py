#!/usr/bin/env python3

"""
test_no_hang_dump.py --- tests that the race tests trade pytest's hang dump for a safe timeout

Each inner test runs in its own pytest process with a 1 s hang dump. A sleeper shows the dump
fires unless no_hang_dump cancels it; a hung race shows the thread-method timeout the race tests
carry stops the process and names the test, with no dump.

Contains:
    test_sleeper_without_the_fixture_dumps_its_stack: shows the inner session's dump is armed
    test_sleeper_with_the_fixture_writes_no_dump: cancels the dump for the test that requests it
    test_hung_race_is_stopped_and_named: stops a hung race at its timeout, naming the test
    test_race_tests_request_no_hang_dump: both racing-thread tests cancel the hang dump
    test_race_tests_carry_a_thread_timeout: both racing-thread tests carry the thread timeout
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
TIMEOUT_MARK = "timeout"
TIMEOUT_METHOD = "thread"
TIMEOUT_S = 1
SLEEP_S = 2.5
HANG_TIMEOUT_S = 2
HANG_BOUND_S = 20.0
SUBPROCESS_TIMEOUT_S = 60.0
DUMP_HEADER = f"Timeout ({timedelta(seconds=TIMEOUT_S)})"
HANG_TITLE = "+ Timeout +"
HUNG_TEST = "test_racers_hang"
SLEEPER = """
import time

import pytest


{marker}
def test_sleeps_past_the_timeout():
    time.sleep({sleep_s})
"""
HUNG_RACE = """
import threading

import pytest


@pytest.mark.usefixtures("{fixture}")
{marker}
def {name}():
    never = threading.Event()
    racers = [threading.Thread(target=never.wait) for _ in range(2)]
    for racer in racers:
        racer.start()
    for racer in racers:
        racer.join()
"""


def _run_inner(pytester: pytest.Pytester, source: str) -> pytest.RunResult:
    """Runs one inner test file in a pytest process whose hang dump fires after TIMEOUT_S.

    Args:
        pytester: Pytester holding the throwaway session.
        source: Source of the inner test file.

    Returns:
        result: The inner session's outcome and output.
    """
    pytester.makeini("[pytest]\n")
    pytester.makeconftest(SHOW_CONFTEST.read_text(encoding="utf-8"))
    pytester.makepyfile(source)
    return pytester.runpytest_subprocess(
        "-p",
        "no:cacheprovider",
        "-o",
        f"faulthandler_timeout={TIMEOUT_S}",
        timeout=SUBPROCESS_TIMEOUT_S,
    )


def _sleeper(marker: str) -> str:
    return SLEEPER.format(marker=marker, sleep_s=SLEEP_S)


def _race_marks(name: str, mark_name: str) -> list[pytest.Mark]:
    test = getattr(importlib.import_module(RACE_MODULE), name)
    marks: list[pytest.Mark] = getattr(test, "pytestmark", [])
    return [mark for mark in marks if mark.name == mark_name]


@pytest.mark.slow
def test_sleeper_without_the_fixture_dumps_its_stack(pytester: pytest.Pytester) -> None:
    result = _run_inner(pytester, _sleeper(""))
    result.assert_outcomes(passed=1)
    assert DUMP_HEADER in result.stderr.str()


@pytest.mark.slow
def test_sleeper_with_the_fixture_writes_no_dump(pytester: pytest.Pytester) -> None:
    result = _run_inner(pytester, _sleeper(f'@pytest.mark.usefixtures("{FIXTURE}")'))
    result.assert_outcomes(passed=1)
    assert DUMP_HEADER not in result.stderr.str()
    assert DUMP_HEADER not in result.stdout.str()


@pytest.mark.slow
def test_hung_race_is_stopped_and_named(pytester: pytest.Pytester) -> None:
    marker = f'@pytest.mark.{TIMEOUT_MARK}({HANG_TIMEOUT_S}, method="{TIMEOUT_METHOD}")'
    source = HUNG_RACE.format(fixture=FIXTURE, marker=marker, name=HUNG_TEST)
    result = _run_inner(pytester, source)
    output = result.stdout.str() + result.stderr.str()
    assert result.ret != 0
    assert result.duration < HANG_BOUND_S
    assert HANG_TITLE in output
    assert f"in {HUNG_TEST}" in output
    assert DUMP_HEADER not in output


@pytest.mark.parametrize("name", RACE_TESTS)
def test_race_tests_request_no_hang_dump(name: str) -> None:
    assert any(FIXTURE in mark.args for mark in _race_marks(name, "usefixtures"))


@pytest.mark.parametrize("name", RACE_TESTS)
def test_race_tests_carry_a_thread_timeout(name: str) -> None:
    marks = _race_marks(name, TIMEOUT_MARK)
    assert len(marks) == 1
    assert marks[0].kwargs == {"method": TIMEOUT_METHOD}
    assert marks[0].args[0] > 0
