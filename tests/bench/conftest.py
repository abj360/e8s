#!/usr/bin/env python3

"""
conftest.py --- measures the runner factor once per session and logs every scaled budget

Only gating rows that compare an absolute wall-clock time with a budget request runner_budget;
ratio rows and recorded targets never do, so a broken runner fails only the gating rows.

Contains:
    runner_budget(): session fixture that times the reference workload once on this runner
    pytest_terminal_summary(): prints the runner factor and one line per scaled row
"""

import pytest

from tests.bench.runner_scale import (
    RunnerBudget,
    RunnerScaleError,
    load_reference,
    measure_runner_scale,
)

BUDGET_LOG = pytest.StashKey[list[str]]()
SUMMARY_TITLE = "runner-scaled budgets"


@pytest.fixture(scope="session")
def runner_budget(request: pytest.FixtureRequest) -> RunnerBudget:
    """Times the reference workload once and returns the session's budget scaler."""
    lines = request.config.stash.setdefault(BUDGET_LOG, [])
    try:
        scale = measure_runner_scale(load_reference())
    except RunnerScaleError as error:
        failure = str(error)
    else:
        lines.append(scale.line())
        return RunnerBudget(scale, lines)
    lines.append(failure)
    pytest.fail(failure, pytrace=False)


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter, config: pytest.Config
) -> None:
    """Prints the runner factor and one line per scaled row, so a slow night shows in the log."""
    lines = config.stash.get(BUDGET_LOG, [])
    if not lines:
        return
    terminalreporter.section(SUMMARY_TITLE)
    for line in lines:
        terminalreporter.write_line(line)
