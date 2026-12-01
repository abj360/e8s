#!/usr/bin/env python3

"""
test_run_mutants_shards.py --- tests one nightly leg's run: a single tool, or one Rust shard

Contains:
    test_regression_run_rust_passes_the_shard_to_cargo_mutants: `--shard K/N --sharding
        round-robin` reaches cargo-mutants only for a sharded run, after the runner settings
    test_record_scores_runs_only_the_chosen_tool: a Rust leg starts no mutmut and a Python leg
        no cargo-mutants, and each partial holds its tool's record, with the shard id for Rust
    test_partials_of_every_shard_merge_into_one_scored_summary: eight fake shard runs and a
        Python run merge into the summed counts, offline
    test_main_reads_the_tool_and_the_shard: `--only` and `--shard` reach record_scores
    test_main_refuses_a_shard_of_anything_but_the_rust_tool: usage errors exit 2
    test_cargo_mutants_shards_partition_the_mutants: the real `--list` of every shard, dealt
        round-robin, holds each mutant of the unsharded list exactly once (cargo_tools: needs
        the pinned cargo-mutants under .cargo-tools)
"""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

import scripts.run_mutants as run_mutants
from scripts.run_capped import CI_VARIABLE
from scripts.run_mutants import (
    CORE_PACKAGE,
    NO_KEPT_MODULES,
    ROOT,
    SCORED,
    SHARDING,
    SUMMARY,
    main,
    merge_scores,
    record_scores,
    run_rust,
    rust_score,
)
from tests.unit.tooling.test_run_mutants import fake_rustc

SHARDS = 8
COUNTS = {"caught": 4, "missed": 1, "timeout": 1, "unviable": 2, "total_mutants": 8}
RECORD_ARGV = """
import json, pathlib, sys
out = pathlib.Path("mutants.out")
out.mkdir()
(out / "outcomes.json").write_text(json.dumps({counts!r}), encoding="utf-8")
pathlib.Path("argv.json").write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
sys.exit(2)
"""
MARK_RUN = """
import pathlib
pathlib.Path({marker!r}).write_text("ran", encoding="utf-8")
"""
CARGO_MUTANTS_TOOL = ROOT / ".cargo-tools" / "bin" / "cargo-mutants"


@pytest.fixture(autouse=True)
def _outside_ci(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs each test as a local run: under CI the launcher refuses where it cannot cap memory."""
    monkeypatch.delenv(CI_VARIABLE, raising=False)


def _fake_cargo_mutants(folder: Path) -> list[str]:
    script = folder / "fake_cargo_mutants.py"
    script.write_text(RECORD_ARGV.format(counts=COUNTS), encoding="utf-8")
    return [sys.executable, str(script)]


def _marking_tool(folder: Path, name: str) -> tuple[list[str], Path]:
    marker = folder / f"{name}.ran"
    script = folder / f"{name}.py"
    script.write_text(MARK_RUN.format(marker=str(marker)), encoding="utf-8")
    return [sys.executable, str(script)], marker


def test_regression_run_rust_passes_the_shard_to_cargo_mutants(tmp_path: Path) -> None:
    tool = _fake_cargo_mutants(tmp_path)
    assert run_rust(tool, tmp_path, rustc=fake_rustc(tmp_path), shard="3/8")["status"] == SCORED
    argv = json.loads((tmp_path / "argv.json").read_text(encoding="utf-8"))
    assert argv[:3] == ["mutants", "--package", CORE_PACKAGE]
    assert argv[-4:] == ["--shard", "3/8", *SHARDING]
    assert SHARDING == ("--sharding", "round-robin")
    (tmp_path / "mutants.out" / "outcomes.json").unlink()
    (tmp_path / "mutants.out").rmdir()
    assert run_rust(tool, tmp_path, rustc=fake_rustc(tmp_path))["status"] == SCORED
    unsharded = json.loads((tmp_path / "argv.json").read_text(encoding="utf-8"))
    assert unsharded == argv[:-4]


def test_record_scores_runs_only_the_chosen_tool(tmp_path: Path) -> None:
    (tmp_path / "ported").mkdir()
    mutmut, mutmut_ran = _marking_tool(tmp_path, "mutmut")
    exit_code = record_scores(
        _fake_cargo_mutants(tmp_path),
        tmp_path,
        tools=("rust",),
        shard="5/8",
        mutmut=mutmut,
        ported_root=tmp_path / "ported",
        rustc=fake_rustc(tmp_path),
    )
    assert exit_code == 0
    partial = json.loads((tmp_path / SUMMARY).read_text(encoding="utf-8"))
    assert partial == {"shard": "5/8", "rust": rust_score(COUNTS)}
    assert not mutmut_ran.exists()
    cargo_mutants, cargo_mutants_ran = _marking_tool(tmp_path, "cargo_mutants")
    rustc, rustc_ran = _marking_tool(tmp_path, "rustc")
    exit_code = record_scores(
        cargo_mutants, tmp_path, tools=("python",), ported_root=tmp_path / "ported", rustc=rustc
    )
    assert exit_code == 0
    partial = json.loads((tmp_path / SUMMARY).read_text(encoding="utf-8"))
    assert partial == {"python": {"status": NO_KEPT_MODULES}}
    assert not cargo_mutants_ran.exists()
    assert not rustc_ran.exists()


def test_partials_of_every_shard_merge_into_one_scored_summary(tmp_path: Path) -> None:
    (tmp_path / "ported").mkdir()
    legs = tmp_path / "legs"
    for index in range(SHARDS):
        leg = legs / f"mutants-leg-rust-{index}"
        leg.mkdir(parents=True)
        tool = _fake_cargo_mutants(leg)
        shard = f"{index}/{SHARDS}"
        assert record_scores(tool, leg, tools=("rust",), shard=shard, rustc=fake_rustc(leg)) == 0
    python = legs / "mutants-leg-python"
    python.mkdir()
    assert record_scores([], python, tools=("python",), ported_root=tmp_path / "ported") == 0
    out = tmp_path / "merged.json"
    assert merge_scores(legs, SHARDS, out, expected_total=SHARDS * COUNTS["total_mutants"]) == 0
    merged = json.loads(out.read_text(encoding="utf-8"))
    summed = {key: SHARDS * value for key, value in COUNTS.items()}
    assert merged["rust"] == {**rust_score(summed), "per_shard": merged["rust"]["per_shard"]}
    assert merged["python"] == {"status": NO_KEPT_MODULES}


def test_main_reads_the_tool_and_the_shard(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], tuple[str, ...], str | None]] = []

    def record(cargo_mutants: list[str], *, tools: tuple[str, ...], shard: str | None) -> int:
        calls.append((cargo_mutants, tools, shard))
        return 0

    monkeypatch.setattr(run_mutants, "record_scores", record)
    assert main(["--cargo-mutants", "cm"]) == 0
    assert main(["--cargo-mutants", "cm", "--only", "rust", "--shard", "7/8"]) == 0
    assert main(["--only", "python"]) == 0
    assert main(["--cargo-mutants", "cm", "--only", "python"]) == 0
    assert calls == [
        (["cm"], ("rust", "python"), None),
        (["cm"], ("rust",), "7/8"),
        ([], ("python",), None),
        (["cm"], ("python",), None),
    ]


@pytest.mark.parametrize(
    "argv",
    [
        ["--cargo-mutants", "cm", "--shard", "0/8"],
        ["--cargo-mutants", "cm", "--only", "python", "--shard", "0/8"],
        ["--cargo-mutants", "cm", "--only", "rust", "--shard", "8/8"],
        ["--cargo-mutants", "cm", "--only", "rust", "--shard", "0-8"],
        ["--cargo-mutants", "cm", "--only", "cargo"],
        ["--only", "rust"],
        ["--merge", "legs", "--shards", "8", "--out", "m.json", "--only", "rust"],
        ["--merge", "legs", "--shards", "8", "--out", "m.json", "--shard", "0/8"],
    ],
)
def test_main_refuses_a_shard_of_anything_but_the_rust_tool(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(argv)
    assert raised.value.code == 2


def _listed(*shard: str) -> list[str]:
    command = [str(CARGO_MUTANTS_TOOL), "mutants", "--package", CORE_PACKAGE, "--list"]
    listed = subprocess.run(
        [*command, *shard], cwd=ROOT, capture_output=True, encoding="utf-8", check=True
    )
    return listed.stdout.splitlines()


@pytest.mark.cargo_tools
def test_cargo_mutants_shards_partition_the_mutants() -> None:
    if not CARGO_MUTANTS_TOOL.is_file():
        pytest.skip(f"no {CARGO_MUTANTS_TOOL.relative_to(ROOT)}; nox -s mutants installs it")
    every = _listed()
    shards = [_listed("--shard", f"{index}/{SHARDS}", *SHARDING) for index in range(SHARDS)]
    assert len(every) > SHARDS
    assert Counter(mutant for shard in shards for mutant in shard) == Counter(every)
    assert max(map(len, shards)) - min(map(len, shards)) <= 1
