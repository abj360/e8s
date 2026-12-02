#!/usr/bin/env python3

"""
test_run_mutants_merge.py --- tests the merge of the nightly's per-leg mutation summaries

Contains:
    test_parse_shard_reads_a_zero_based_shard_of_n: `K/N` with 0 <= K < N, else a ValueError
    test_merge_sums_every_shard_and_rescores_the_sum: a hand-computed score over eight shards,
        equal to rust_score on the summed counts and never the mean of the shard scores
    test_merge_takes_the_python_record_as_it_is: a scored or no-module record passes through
    shard_record(): returns one shard's scored record with the count of the unsharded list
    test_regression_merge_fails_closed: a missing, duplicate, cannot-run, out-of-range or
        foreign shard, shards that list different totals or lack one, a missing or repeated
        python summary and an unreadable partial each make a cannot-run record and exit 1
    test_regression_merge_fails_closed_when_the_shards_miss_listed_mutants: shard counts that
        sum to less than the unsharded list they all name
    test_merge_cli_writes_the_merged_summary: `--merge DIR --shards N --out FILE`
"""

import json
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from scripts.run_mutants import (
    CANNOT_RUN,
    NO_KEPT_MODULES,
    RUST_COUNTS,
    SCORED,
    SUMMARY,
    main,
    merge_scores,
    parse_shard,
    rust_score,
)

SHARDS = 8
PYTHON_RECORD = {
    "status": SCORED,
    "killed": 3,
    "survived": 1,
    "timeout": 0,
    "no_tests": 0,
    "suspicious": 0,
    "segfault": 0,
    "skipped": 0,
    "total": 4,
    "score": 0.75,
}
# Shard k: 10k caught, k missed, k % 2 timed out, 2 unviable. Over the eight shards: 280 caught,
# 28 missed, 4 timed out and 16 unviable, 328 in all; (280 + 4) / (280 + 4 + 28) = 0.9103.
SUMMED = {"caught": 280, "missed": 28, "timeout": 4, "unviable": 16, "total_mutants": 328}
SUMMED_SCORE = 0.9103
LISTED = 328
NO_PYTHON = "no python summary"
HOLDS = "mutants-leg-rust-0/mutants-summary.json holds"
BROKEN = "cannot read mutants-leg-rust-4/mutants-summary.json: "
BOTH = "mutants-leg-local/mutants-summary.json holds"


def shard_counts(index: int) -> dict[str, int]:
    """Returns the hand-picked outcome counts of one shard."""
    counts = {"caught": 10 * index, "missed": index, "timeout": index % 2, "unviable": 2}
    return {**counts, "total_mutants": sum(counts.values())}


def shard_record(index: int, listed: int | None = LISTED) -> dict[str, object]:
    """Returns one shard's scored record and the count of the unsharded list it was cut from."""
    record: dict[str, object] = {**rust_score(shard_counts(index))}
    return record if listed is None else {**record, "list_total": listed}


def _write(folder: Path, leg: str, partial: object) -> None:
    (folder / f"mutants-leg-{leg}").mkdir(parents=True, exist_ok=True)
    text = partial if isinstance(partial, str) else json.dumps(partial)
    (folder / f"mutants-leg-{leg}" / SUMMARY.name).write_text(text, encoding="utf-8")


def _legs(folder: Path) -> Path:
    for index in range(SHARDS):
        record = shard_record(index)
        _write(folder, f"rust-{index}", {"shard": f"{index}/{SHARDS}", "rust": record})
    _write(folder, "python", {"python": PYTHON_RECORD})
    return folder


def _merge(folder: Path, out: Path) -> dict[str, object]:
    exit_code = merge_scores(folder, SHARDS, out)
    merged = json.loads(out.read_text(encoding="utf-8"))
    assert isinstance(merged, dict)
    assert exit_code == (
        1 if CANNOT_RUN in (merged["rust"]["status"], merged["python"]["status"]) else 0
    )
    return merged


def _record(merged: Mapping[str, object], tool: str) -> dict[str, object]:
    """Returns one tool's record of a merged summary."""
    record = merged[tool]
    assert isinstance(record, dict)
    return record


@pytest.mark.parametrize(
    ("text", "shard"), [("0/8", (0, 8)), ("7/8", (7, 8)), ("0/1", (0, 1)), ("12/13", (12, 13))]
)
def test_parse_shard_reads_a_zero_based_shard_of_n(text: str, shard: tuple[int, int]) -> None:
    assert parse_shard(text) == shard


@pytest.mark.parametrize("text", ["8/8", "1/0", "0/0", "-1/8", "1", "1/8/2", "a/8", " 1/8", "٣/8"])
def test_parse_shard_refuses_anything_else(text: str) -> None:
    with pytest.raises(ValueError, match="is not K/N with 0 <= K < N"):
        parse_shard(text)


def test_merge_sums_every_shard_and_rescores_the_sum(tmp_path: Path) -> None:
    merged = _merge(_legs(tmp_path / "legs"), tmp_path / "merged.json")
    rust = merged["rust"]
    assert isinstance(rust, dict)
    assert {key: rust[key] for key in RUST_COUNTS} == SUMMED
    assert rust["status"] == SCORED
    assert rust["score"] == SUMMED_SCORE == rust_score(SUMMED)["score"]
    scores = [rust_score(shard_counts(index))["score"] for index in range(SHARDS)]
    shard_scores = [score for score in scores if isinstance(score, float)]
    assert len(shard_scores) == SHARDS - 1
    assert round(sum(shard_scores) / len(shard_scores), 4) != SUMMED_SCORE
    assert [entry["shard"] for entry in rust["per_shard"]] == [f"{k}/8" for k in range(SHARDS)]
    assert rust["per_shard"][3] == {"shard": "3/8", **shard_record(3)}
    assert merged["shards"] == SHARDS
    assert list(merged) == ["shards", "rust", "python"]


def test_merge_takes_the_python_record_as_it_is(tmp_path: Path) -> None:
    folder = _legs(tmp_path / "legs")
    assert _merge(folder, tmp_path / "scored.json")["python"] == PYTHON_RECORD
    _write(folder, "python", {"python": {"status": NO_KEPT_MODULES}})
    assert _merge(folder, tmp_path / "none.json")["python"] == {"status": NO_KEPT_MODULES}


def _drop_shard(folder: Path) -> None:
    (folder / "mutants-leg-rust-5" / SUMMARY.name).unlink()


def _repeat_shard(folder: Path) -> None:
    _write(folder, "rust-3-again", {"shard": "3/8", "rust": shard_record(3)})


def _shard_cannot_run(folder: Path) -> None:
    record = {"status": CANNOT_RUN, "detail": "cargo-mutants exited 4"}
    _write(folder, "rust-2", {"shard": "2/8", "rust": record})


def _shard_of_nine(folder: Path) -> None:
    _write(folder, "rust-0", {"shard": "0/9", "rust": shard_record(0)})


def _bad_shard_id(folder: Path) -> None:
    _write(folder, "rust-0", {"shard": "8/8", "rust": shard_record(0)})


def _unsharded_rust(folder: Path) -> None:
    _write(folder, "rust-0", {"rust": shard_record(0)})


def _unreadable_counts(folder: Path) -> None:
    record = {**shard_record(1), "missed": "many"}
    _write(folder, "rust-1", {"shard": "1/8", "rust": record})


def _list_disagrees(folder: Path) -> None:
    _write(folder, "rust-4", {"shard": "4/8", "rust": shard_record(4, LISTED + 1)})


def _list_missing(folder: Path) -> None:
    _write(folder, "rust-6", {"shard": "6/8", "rust": shard_record(6, None)})


def _drop_python(folder: Path) -> None:
    (folder / "mutants-leg-python" / SUMMARY.name).unlink()


def _repeat_python(folder: Path) -> None:
    _write(folder, "python-again", {"python": PYTHON_RECORD})


def _python_cannot_run(folder: Path) -> None:
    _write(folder, "python", {"python": {"status": CANNOT_RUN, "detail": "mutmut run exited 1"}})


def _broken_partial(folder: Path) -> None:
    _write(folder, "rust-4", "{")


def _both_tools(folder: Path) -> None:
    _write(folder, "local", {"rust": rust_score(shard_counts(0)), "python": PYTHON_RECORD})


FAILURES: dict[str, tuple[Callable[[Path], None], str | None, str | None]] = {
    "missing shard": (_drop_shard, "missing shards 5/8", None),
    "duplicate shard": (_repeat_shard, "shard 3/8 appears 2 times", None),
    "cannot-run shard": (_shard_cannot_run, "shard 2/8 cannot run: cargo-mutants exited 4", None),
    "wrong shard count": (_shard_of_nine, "shard 0/9 is not one of 8 shards", None),
    "bad shard id": (_bad_shard_id, "shard id '8/8' is not K/N with 0 <= K < N", None),
    "unsharded rust": (_unsharded_rust, HOLDS, HOLDS),
    "unreadable counts": (_unreadable_counts, "shard 1/8 has unreadable counts: ", None),
    "shards list different totals": (_list_disagrees, "the shards list 328, 329 mutants", None),
    "shard without its list total": (_list_missing, "shard 6/8 has unreadable counts: ", None),
    "missing python": (_drop_python, None, NO_PYTHON),
    "repeated python": (_repeat_python, None, "2 python summaries"),
    "python cannot run": (_python_cannot_run, None, "mutmut run exited 1"),
    "broken partial": (_broken_partial, BROKEN, BROKEN),
    "both tools in one partial": (_both_tools, BOTH, BOTH),
}


@pytest.mark.parametrize(
    ("damage", "rust_detail", "python_detail"), FAILURES.values(), ids=FAILURES
)
def test_regression_merge_fails_closed(
    tmp_path: Path,
    damage: Callable[[Path], None],
    rust_detail: str | None,
    python_detail: str | None,
) -> None:
    folder = _legs(tmp_path / "legs")
    damage(folder)
    out = tmp_path / "merged.json"
    assert merge_scores(folder, SHARDS, out) == 1
    merged = json.loads(out.read_text(encoding="utf-8"))
    assert merged["shards"] == SHARDS
    for tool, detail in (("rust", rust_detail), ("python", python_detail)):
        if detail is None:
            assert merged[tool]["status"] != CANNOT_RUN, tool
        else:
            assert merged[tool]["status"] == CANNOT_RUN, tool
            assert detail in merged[tool]["detail"], tool
            assert set(merged[tool]) <= {"status", "detail", "per_shard"}, tool


def test_regression_merge_fails_closed_when_the_shards_miss_listed_mutants(
    tmp_path: Path,
) -> None:
    folder = _legs(tmp_path / "legs")
    assert _record(_merge(folder, tmp_path / "exact.json"), "rust")["status"] == SCORED
    for index in range(SHARDS):
        record = shard_record(index, LISTED + 1)
        _write(folder, f"rust-{index}", {"shard": f"{index}/{SHARDS}", "rust": record})
    rust = _record(_merge(folder, tmp_path / "short.json"), "rust")
    per_shard = rust["per_shard"]
    assert isinstance(per_shard, list)
    assert len(per_shard) == SHARDS
    assert rust == {
        "status": CANNOT_RUN,
        "detail": "the shards hold 328 mutants, not the 329 listed",
        "per_shard": per_shard,
    }


def test_regression_merge_fails_closed_on_an_empty_or_missing_folder(tmp_path: Path) -> None:
    for folder in (tmp_path / "missing", tmp_path):
        merged = _merge(folder, tmp_path / "merged.json")
        assert _record(merged, "rust")["detail"] == "missing shards " + ", ".join(
            f"{k}/8" for k in range(SHARDS)
        )
        assert merged["python"] == {"status": CANNOT_RUN, "detail": NO_PYTHON}


def test_merge_cli_writes_the_merged_summary(tmp_path: Path) -> None:
    folder = _legs(tmp_path / "legs")
    out = tmp_path / "merged.json"
    argv = ["--merge", str(folder), "--shards", "8", "--out", str(out)]
    assert main(argv) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["rust"]["score"] == SUMMED_SCORE
    assert main([*argv[:3], "7", *argv[4:]]) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["--merge", "legs", "--out", "merged.json"],
        ["--merge", "legs", "--shards", "8"],
        ["--merge", "legs", "--shards", "0", "--out", "merged.json"],
        ["--merge", "legs", "--shards", "8", "--out", "m.json", "--cargo-mutants", "tool"],
        ["--cargo-mutants", "tool", "--shards", "8"],
        [],
    ],
)
def test_merge_cli_refuses_an_incomplete_or_mixed_request(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(argv)
    assert raised.value.code == 2
