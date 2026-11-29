#!/usr/bin/env python3

"""
conftest.py --- measures the runner factor once per session and logs every scaled budget

Only gating rows that compare an absolute wall-clock time with a budget request runner_budget;
ratio rows and recorded targets never do, so a broken runner fails only the gating rows. Under
pytest-xdist each worker measures its own factor and prints its own summary, which the controller
does not show; the nightly bench runs without xdist, so its log holds every line.

Contains:
    runner_budget(): session fixture that times the reference workload once on this runner
    pytest_terminal_summary(): prints the runner factor and one line per scaled row
"""

import os
import platform

import pytest

from tests.bench.reference_file import budgets_unscaled, load_reference, reference_warnings
from tests.bench.runner_scale import RunnerBudget, RunnerScaleError, measure_runner_scale

BUDGET_KEY = pytest.StashKey[RunnerBudget]()
FAILURE_KEY = pytest.StashKey[str]()
SUMMARY_TITLE = "runner-scaled budgets"
CI_VARIABLE = "GITHUB_ACTIONS"
CI_VALUE = "true"


@pytest.fixture(scope="session")
def runner_budget(request: pytest.FixtureRequest) -> RunnerBudget:
    """Times the reference workload once and returns the session's budget scaler.

    Its log starts with the factor, then a W: line while the reference is provisional and one
    when this runner's Python minor differs from the reference's. On CI a provisional reference
    leaves every budget unscaled, with its own W: line, so it never loosens one.
    """
    on_ci = os.environ.get(CI_VARIABLE) == CI_VALUE
    try:
        reference = load_reference()
        unscaled = budgets_unscaled(reference, on_ci=on_ci)
        scale = measure_runner_scale(reference.seconds, scales_budgets=not unscaled)
    except RunnerScaleError as error:
        failure = str(error)
    else:
        warnings = reference_warnings(reference, platform.python_version(), on_ci=on_ci)
        budget = RunnerBudget(scale, warnings)
        request.config.stash[BUDGET_KEY] = budget
        return budget
    request.config.stash[FAILURE_KEY] = failure
    pytest.fail(failure, pytrace=False)


def _summary_lines(config: pytest.Config) -> tuple[str, ...]:
    budget = config.stash.get(BUDGET_KEY, None)
    if budget is not None:
        return budget.lines
    failure = config.stash.get(FAILURE_KEY, None)
    return () if failure is None else (failure,)


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter, config: pytest.Config
) -> None:
    """Prints the runner factor and one line per scaled row, so a slow night shows in the log.

    Under pytest-xdist this runs in each worker, whose terminal output is not shown; the nightly
    bench runs without xdist.
    """
    lines = _summary_lines(config)
    if not lines:
        return
    terminalreporter.section(SUMMARY_TITLE)
    for line in lines:
        terminalreporter.write_line(line)
