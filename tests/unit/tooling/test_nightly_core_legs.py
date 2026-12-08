#!/usr/bin/env python3

"""
test_nightly_core_legs.py --- checks the legs of the nightly core run, their merge and its result

Contains:
    matrix_legs(): reads the `include` entries of a job's matrix, comments dropped
    test_matrix_legs_reads_each_entry: proves the matrix reader can fail
    test_nightly_core_runs_one_leg_per_fuzz_python_and_rust_shard: fuzz, python and rust-0 to
        rust-15 in that order, none cancelled by another's failure, each under its own timeout
        below the 180 minutes the single job had
    test_nightly_core_shards_cover_every_index_once: the shards are 0/N to N-1/N, each once,
        and the merge expects the same N
    test_every_mutation_leg_runs_its_tool_and_its_shard: the step's shell line, run for each
        leg in bash, hands the script `--only` and the leg's shard, which it accepts; skipped on
        Windows, where a bare `bash` may be WSL's
    test_nightly_core_gates_each_step_to_its_legs: fuzzing for 600 s and the crash inputs only
        in the fuzz leg, the mutation run and its partial summary only in the others, every
        step after the fuzzing even when an earlier one failed
    test_nightly_core_caches_each_cargo_tool_under_its_own_key: a leg's tools cache is keyed by
        the one tool its session installs, so a racing save never stores another leg's tools
    test_summary_job_merges_every_leg: after the legs, even when one failed; reads only the
        legs' artifacts and uploads the merged summary
    expression_result(): evaluates a `needs` result expression of the report's `with` block
    test_report_result_is_success_only_when_the_legs_and_the_merge_succeed: every pair of
        results; otherwise a non-success result, the legs' first
    test_expression_result_reads_and_or_and_equality: proves the evaluator can fail
"""

import ast
import fnmatch
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping

import pytest

import scripts.run_mutants as run_mutants
from scripts.run_mutants import main
from tests.unit.tooling.test_nightly_core import (
    FUZZ_STEP,
    MUTANTS_STEP,
    NIGHTLY_JOB,
    NIGHTLY_WORKFLOW,
    NOT_CANCELLED,
    REPORT_JOB,
    UPLOAD_STEP,
)
from tests.unit.tooling.test_noxfile import (
    NOXFILE,
    STEP_INDENT,
    WITH_INDENT,
    ci_job,
    job_condition,
    job_steps,
    job_value,
    module_constant,
    step_value,
)

SUMMARY_JOB = "summary"
JOB_INDENT = 4
MATRIX_ITEM = re.compile(r"^ {10}- ", re.MULTILINE)
SHARDS = 16
LEGS = ["fuzz", "python", *(f"rust-{index}" for index in range(SHARDS))]
OLD_TIMEOUT_MINUTES = 180
TIMEOUTS = {"fuzz": 120, "python": 90, **{f"rust-{index}": 120 for index in range(SHARDS)}}
MATRIX_TIMEOUT = "${{ matrix.timeout }}"
FUZZ_LEG = "${{ matrix.leg == 'fuzz' }}"
FUZZ_LEG_AFTER_ANY = "${{ !cancelled() && matrix.leg == 'fuzz' }}"
MUTATION_LEGS = "${{ !cancelled() && matrix.leg != 'fuzz' }}"
STEP_ENV = {"TOOL": "${{ matrix.tool }}", "SHARD": "${{ matrix.shard }}"}
RUN_PREFIX = "uv run --locked nox -s mutants -- "
LEG_ARTIFACT = "mutants-leg-${{ matrix.leg }}"
LEG_ARTIFACTS = "mutants-leg-*"
MERGED_ARTIFACT = "mutants-summary"
LEG_FILES = ("mutants-summary.json", "mutants.out/")
CRASH_ARTIFACT = "fuzz-artifacts"
CACHE_KEY_TOOL = "-${{ matrix.cargo-tool }}"
DOWNLOAD_STEP = re.compile(r"uses: actions/download-artifact@[0-9a-f]{40} # v\d+")
MERGE_RUN = re.compile(
    r"^python3 scripts/run_mutants\.py --merge (\S+) --shards (\d+) --out mutants-summary\.json$"
)
RESULTS = ("success", "failure", "cancelled", "skipped")
NEEDS_RESULT = re.compile(r"^needs\.([\w-]+)\.result$")


def matrix_legs(job: str) -> list[dict[str, str]]:
    """Reads the `include` entries of one job's matrix, with trailing comments dropped.

    Args:
        job: The text of one job.

    Returns:
        legs: One mapping of keys to values per entry, in file order.
    """
    if "\n        include:\n" not in job:
        return []
    block = job.split("\n        include:\n", 1)[1].split("\n    steps:\n", 1)[0]
    legs = []
    for item in MATRIX_ITEM.split(block)[1:]:
        pairs = (line.split("#", 1)[0].strip().partition(": ") for line in item.splitlines())
        legs.append({key: value for key, _, value in pairs})
    return legs


def _workflow() -> str:
    return NIGHTLY_WORKFLOW.read_text(encoding="utf-8")


def _legs() -> list[dict[str, str]]:
    return matrix_legs(ci_job(_workflow(), NIGHTLY_JOB))


def test_matrix_legs_reads_each_entry() -> None:
    job = (
        "  core:\n    strategy:\n      matrix:\n        include:\n"
        "          - leg: a\n            timeout: 9 # nine\n          - leg: b\n"
        "    steps:\n      - run: x\n"
    )
    assert matrix_legs(job) == [{"leg": "a", "timeout": "9"}, {"leg": "b"}]
    assert matrix_legs("  core:\n    steps:\n") == []


def test_nightly_core_runs_one_leg_per_fuzz_python_and_rust_shard() -> None:
    job = ci_job(_workflow(), NIGHTLY_JOB)
    legs = _legs()
    assert [leg["leg"] for leg in legs] == LEGS
    assert job_value(job, "fail-fast", JOB_INDENT + 2) == "false"
    assert job_value(job, "timeout-minutes", JOB_INDENT) == MATRIX_TIMEOUT
    assert {leg["leg"]: int(leg["timeout"]) for leg in legs} == TIMEOUTS
    assert max(TIMEOUTS.values()) < OLD_TIMEOUT_MINUTES
    assert [leg.get("tool") for leg in legs] == [None, "python", *["rust"] * SHARDS]


def _merge_shards() -> int:
    steps = job_steps(ci_job(_workflow(), SUMMARY_JOB))
    runs = [step_value(step, "run") for step in steps if "scripts/run_mutants.py" in step]
    assert len(runs) == 1
    found = MERGE_RUN.match(runs[0])
    assert found is not None, runs[0]
    return int(found[2])


def test_nightly_core_shards_cover_every_index_once() -> None:
    shards = [run_mutants.parse_shard(leg["shard"]) for leg in _legs() if "shard" in leg]
    assert [leg["leg"] for leg in _legs() if "shard" in leg] == LEGS[2:]
    assert {count for _, count in shards} == {SHARDS} == {_merge_shards()}
    assert sorted(index for index, _ in shards) == list(range(SHARDS))


def _mutation_step() -> str:
    steps = job_steps(ci_job(_workflow(), NIGHTLY_JOB))
    found = [step for step in steps if MUTANTS_STEP in step]
    assert len(found) == 1
    return found[0]


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="the step's shell line runs in the Linux runner's bash",
)
def test_every_mutation_leg_runs_its_tool_and_its_shard(monkeypatch: pytest.MonkeyPatch) -> None:
    step = _mutation_step()
    assert {key: job_value(step, key, STEP_INDENT + 2) for key in STEP_ENV} == STEP_ENV
    run = step_value(step, "run")
    assert run.startswith(RUN_PREFIX)
    calls: list[tuple[tuple[str, ...], str | None]] = []

    def record(_cargo_mutants: list[str], *, tools: tuple[str, ...], shard: str | None) -> int:
        calls.append((tools, shard))
        return 0

    monkeypatch.setattr(run_mutants, "record_scores", record)
    echo = "printf '%s\\n' " + run.removeprefix(RUN_PREFIX)
    for leg in _legs()[1:]:
        env = {"TOOL": leg["tool"], "SHARD": leg.get("shard", ""), "PATH": "/usr/bin:/bin"}
        argv = subprocess.run(
            [str(shutil.which("bash")), "-c", echo],
            env=env,
            capture_output=True,
            encoding="utf-8",
            check=True,
        ).stdout.splitlines()
        assert main(["--cargo-mutants", "cm", *argv]) == 0
    assert calls == [(("python",), None), *[(("rust",), f"{k}/{SHARDS}") for k in range(SHARDS)]]


def test_nightly_core_gates_each_step_to_its_legs() -> None:
    steps = job_steps(ci_job(_workflow(), NIGHTLY_JOB))
    fuzz = [step for step in steps if FUZZ_STEP in step]
    assert len(fuzz) == 1
    assert step_value(fuzz[0], "if") == FUZZ_LEG
    after = steps[steps.index(fuzz[0]) + 1 :]
    assert all(
        step_value(step, "if").startswith(("${{ !cancelled()", "!cancelled()")) for step in after
    )
    assert step_value(_mutation_step(), "if") == MUTATION_LEGS
    uploads = [step for step in steps if UPLOAD_STEP in step]
    assert [step_value(step, "if") for step in uploads] == [FUZZ_LEG_AFTER_ANY, MUTATION_LEGS]
    names = [step_value(step, "name", WITH_INDENT) for step in uploads]
    assert names == [CRASH_ARTIFACT, LEG_ARTIFACT]
    assert all(path in uploads[1] for path in LEG_FILES)


def test_nightly_core_caches_each_cargo_tool_under_its_own_key() -> None:
    steps = job_steps(ci_job(_workflow(), NIGHTLY_JOB))
    restore = next(step for step in steps if step_value(step, "id") == "restore-cargo-tools")
    assert step_value(restore, "key", WITH_INDENT).endswith(CACHE_KEY_TOOL)
    noxfile = NOXFILE.read_text(encoding="utf-8")
    fuzz_tool = module_constant(noxfile, "CARGO_FUZZ")
    mutants_tool = module_constant(noxfile, "CARGO_MUTANTS")
    tools = [leg["cargo-tool"] for leg in _legs()]
    assert tools == [fuzz_tool, *[mutants_tool] * (len(LEGS) - 1)]


def test_summary_job_merges_every_leg() -> None:
    workflow = _workflow()
    job = ci_job(workflow, SUMMARY_JOB)
    assert job_value(job, "needs", JOB_INDENT) == f"[{NIGHTLY_JOB}]"
    assert job_condition(job) == NOT_CANCELLED
    assert int(job_value(job, "timeout-minutes", JOB_INDENT) or "0") > 0
    steps = job_steps(job)
    download = [step for step in steps if DOWNLOAD_STEP.search(step)]
    assert len(download) == 1
    pattern = step_value(download[0], "pattern", WITH_INDENT)
    assert pattern == LEG_ARTIFACTS
    folder = step_value(download[0], "path", WITH_INDENT)
    merge = next(step for step in steps if "scripts/run_mutants.py" in step)
    assert step_value(merge, "if") == NOT_CANCELLED
    found = MERGE_RUN.match(step_value(merge, "run"))
    assert found is not None
    assert found[1] == folder
    for leg in _legs()[1:]:
        assert fnmatch.fnmatchcase(LEG_ARTIFACT.replace("${{ matrix.leg }}", leg["leg"]), pattern)
    assert not fnmatch.fnmatchcase(MERGED_ARTIFACT, pattern)
    (upload,) = [step for step in steps if UPLOAD_STEP in step]
    assert step_value(upload, "if") == NOT_CANCELLED
    assert step_value(upload, "name", WITH_INDENT) == MERGED_ARTIFACT
    assert step_value(upload, "path", WITH_INDENT) == LEG_FILES[0]


def _evaluate(node: ast.expr, results: Mapping[str, str]) -> str | bool:
    if isinstance(node, ast.BoolOp):
        value = _evaluate(node.values[0], results)
        for operand in node.values[1:]:
            if bool(value) != isinstance(node.op, ast.And):
                return value
            value = _evaluate(operand, results)
        return value
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
        return _evaluate(node.left, results) == _evaluate(node.comparators[0], results)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    found = NEEDS_RESULT.match(ast.unparse(node))
    if found is None:
        raise ValueError(f"cannot evaluate {ast.unparse(node)}")
    return results[found[1]]


def expression_result(expression: str, results: Mapping[str, str]) -> str | bool:
    """Evaluates a `${{ }}` expression of `needs.<job>.result`, `==`, `&&` and `||`.

    `&&` and `||` return an operand, as in GitHub's expressions: the first falsy or truthy one,
    else the last; a non-empty string is truthy.

    Args:
        expression: The expression, with its `${{ }}`.
        results: Each job's result.

    Returns:
        value: The expression's value.
    """
    body = expression.removeprefix("${{ ").removesuffix(" }}")
    tree = ast.parse(body.replace("&&", " and ").replace("||", " or "), mode="eval")
    return _evaluate(tree.body, results)


def _report_result() -> str:
    report = ci_job(_workflow(), REPORT_JOB)
    result = job_value(report, "result", 6)
    assert result is not None
    return result


def test_report_result_is_success_only_when_the_legs_and_the_merge_succeed() -> None:
    expression = _report_result()
    for core in RESULTS:
        for summary in RESULTS:
            results = {NIGHTLY_JOB: core, SUMMARY_JOB: summary}
            value = expression_result(expression, results)
            if core == summary == "success":
                assert value == "success"
            else:
                assert value in {core, summary} - {"success"}, (core, summary, value)
                assert value == (core if core != "success" else summary)


def test_expression_result_reads_and_or_and_equality() -> None:
    results = {"a": "success", "b": "failure"}
    assert expression_result("${{ needs.a.result }}", results) == "success"
    assert expression_result("${{ needs.a.result == 'success' }}", results) is True
    assert expression_result("${{ needs.b.result == 'success' && 'x' || 'y' }}", results) == "y"
    assert expression_result("${{ needs.a.result == 'success' && 'x' || 'y' }}", results) == "x"
    with pytest.raises(ValueError, match="cannot evaluate"):
        expression_result("${{ github.ref }}", results)
