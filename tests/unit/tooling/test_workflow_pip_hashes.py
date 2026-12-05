#!/usr/bin/env python3

"""
test_workflow_pip_hashes.py --- checks that every pip install in a workflow verifies hashes

Contains:
    unhashed_pip_installs(): lists the pip install commands of a workflow that skip
        --require-hashes
    test_regression_every_workflow_pip_install_requires_hashes: fails when a workflow installs
        a package that pip does not check against a pinned hash
    test_unhashed_pip_installs_sees_an_install_without_hashes: proves the check can fail
"""

import re

from tests.unit.tooling.test_noxfile import ROOT

WORKFLOWS = ROOT / ".github" / "workflows"
WHEELS_WORKFLOW_NAME = "wheels.yml"
PIP_INSTALL = re.compile(r"\bpip3? install\b")
SHELL_SEPARATOR = re.compile(r"&&|\|\||[;|]")
LINE_CONTINUATION = re.compile(r"[ \t]*\\\n\s*")
REQUIRE_HASHES = "--require-hashes"


def unhashed_pip_installs(workflow: str) -> list[str]:
    """Lists the pip install commands of a workflow that do not pass --require-hashes.

    Args:
        workflow: The text of a workflow; a line ending in a backslash continues on the next.

    Returns:
        commands: Each pip install command, joined onto one line, that lacks the flag.
    """
    commands = (
        command.strip()
        for line in LINE_CONTINUATION.sub(" ", workflow).splitlines()
        for command in SHELL_SEPARATOR.split(line)
    )
    return [
        command
        for command in commands
        if PIP_INSTALL.search(command) and REQUIRE_HASHES not in command.split()
    ]


def test_regression_every_workflow_pip_install_requires_hashes() -> None:
    """Scorecard flagged the wheels workflow's constrained, unhashed installs (2026-12-04)."""
    workflows = sorted(WORKFLOWS.glob("*.yml"))
    assert PIP_INSTALL.search((WORKFLOWS / WHEELS_WORKFLOW_NAME).read_text(encoding="utf-8"))
    unhashed = {
        path.name: found
        for path in workflows
        if (found := unhashed_pip_installs(path.read_text(encoding="utf-8")))
    }
    assert unhashed == {}


def test_unhashed_pip_installs_sees_an_install_without_hashes() -> None:
    workflow = (
        "        run: |\n"
        "          venv/bin/python -m pip install --quiet --constraint constraints.txt \\\n"
        '            "$wheel[all]" $WHEEL_TEST_TOOLS\n'
        "          pip3 install --require-hashes -r a.txt && pip install b\n"
        "          uv pip install --no-deps dist/e8s.whl\n"
        "          python -m pip install --require-hashes \\\n"
        "            --requirement wheel-test.txt\n"
        "          pip-audit --require-hashes -r a.txt; pipx install nox\n"
    )
    constrained = (
        "venv/bin/python -m pip install --quiet --constraint constraints.txt "
        '"$wheel[all]" $WHEEL_TEST_TOOLS'
    )
    assert unhashed_pip_installs(workflow) == [
        constrained,
        "pip install b",
        "uv pip install --no-deps dist/e8s.whl",
    ]
