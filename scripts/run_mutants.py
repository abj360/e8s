#!/usr/bin/env python3

"""
run_mutants.py --- records Rust and Python mutation scores without gating on them

cargo-mutants mutates e8s-core and runs its tests in a copy of the tree. mutmut mutates only the
library modules that ported packages keep in Python: the `stays` lists of
tests/unit/rules/ported/*.toml. mutmut reads its settings from the pyproject.toml of the folder it
runs in, so it runs in a staging folder holding copies of the library and the tests and a
pyproject.toml whose `[tool.mutmut]` table also names those modules in `only_mutate`; no other
module is mutated. With no kept module, mutmut does not run. Every test process both tools start
runs under scripts/run_capped.py with a memory cap, so a mutant that allocates without bound fails
its tests and counts as detected instead of exhausting the machine: cargo runs each test binary
through the launcher as the runner of the host triple and of every other target, set on the command
line so no runner from the environment or a config file wins; cargo-mutants and the builds stay
uncapped, and mutmut runs under it whole, so its forked workers inherit the cap. Both records go to
mutants-summary.json. A score never fails the run; a tool that cannot run does, and so does output
that cannot be scored, which is recorded with its reason beside the other tool's record.

The nightly splits the run into legs that run in parallel: `--only rust` or `--only python` runs
one tool, and `--shard K/N` (with `--only rust`) runs shard K, counted from 0, of N, with the
mutants dealt to the shards in turn so each shard mixes every module's mutants. A shard first
lists every mutant of the unsharded run and records their count beside its own. A leg's
mutants-summary.json is partial: its tool's record, and the shard id for a Rust shard.
`--merge DIR --shards N --out FILE` merges the partial summaries the nightly's legs leave in the
subfolders of DIR: N Rust shard records, whose counts it sums and scores again with rust_score's
rule, and one Python record, taken as it is. The merge fails closed: a missing, repeated,
out-of-range or cannot-run shard, shards that name different unsharded counts or whose counts do not
sum to the one they name, a missing or repeated Python record and a partial it cannot read each make
the record they touch cannot-run, and the merge exits 1, so a leg that could not run still fails the
nightly.

Contains:
    SCORED: the status of a tool that ran and was scored
    CANNOT_RUN: the status of a tool that could not run
    NO_KEPT_MODULES: the Python status while no ported package keeps a module
    UNREADABLE: the errors that mark a tool output as one that cannot be scored
    LAUNCHER: the script that runs a command under a memory cap
    MEMORY_CAP_BYTES: the private writable memory each test process may hold
    RUSTC: the command that prints rustc's version details, the host triple among them
    TOOLS: the tools a run starts unless `--only` names one
    SHARDING: the cargo-mutants arguments that deal the mutants to the shards in turn
    capped(): prefixes a command with the launcher and the cap
    host_triple(): reads the host triple from rustc's version details
    kept_modules(): lists the library files that ported packages keep in Python
    stage_mutmut(): fills the staging folder mutmut runs in, limited to the kept modules
    rust_score(): reads cargo-mutants' outcome counts into a score record
    python_score(): reads mutmut's CI stats into a score record
    list_total(): counts the e8s-core mutants of an unsharded run
    run_rust(): runs cargo-mutants on e8s-core, or one shard of its mutants, and returns its record
    run_python(): runs mutmut over the kept modules and returns its record
    record_scores(): runs both tools, or one, writes the summary and returns the exit code
    parse_shard(): reads a zero-based `K/N` shard id
    merge_summaries(): merges the legs' partial summaries into one summary
    merge_scores(): writes the merged summary and returns the exit code
    main(): parses a run or a merge request and returns its exit code
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORTED_ROOT = Path("tests/unit/rules/ported")
LIBRARY = "e8s"
TESTS = "tests"
PYPROJECT = "pyproject.toml"
SUMMARY = Path("mutants-summary.json")
STAGE = Path(".mutmut")
CORE_PACKAGE = "e8s-core"
# The two core areas that live in e8s/choreo; every other area is its own package.
AREA_PACKAGES = {"engine": "choreo", "forms": "choreo"}
COPY_SKIP = ("__pycache__", ".results", ".hypothesis")
MUTMUT_TABLE = "[tool.mutmut]\n"
MUTMUT = (sys.executable, "-m", "mutmut")
MUTMUT_STATS = Path("mutants/mutmut-cicd-stats.json")
CARGO_MUTANTS_OUTCOMES = Path("mutants.out/outcomes.json")
# cargo-mutants exits 0 when every mutant was caught, 2 when some were missed and 3 when some
# timed out; every other code means it could not run, such as 4 for failing baseline tests.
CARGO_MUTANTS_SCORED_EXITS = frozenset({0, 2, 3})
SCORED = "scored"
CANNOT_RUN = "cannot run"
NO_KEPT_MODULES = "no ported Python modules yet"
RUST_COUNTS = ("caught", "missed", "timeout", "unviable", "total_mutants")
PYTHON_COUNTS = (
    "killed",
    "survived",
    "timeout",
    "no_tests",
    "suspicious",
    "segfault",
    "skipped",
    "total",
)
SCORE_DIGITS = 4
# What a missing, unreadable, malformed or incomplete tool output raises while it is scored.
UNREADABLE = (OSError, ValueError, KeyError, TypeError)
LAUNCHER = ROOT / "scripts" / "run_capped.py"
# About 4 times the 0.52 GB peak RSS of the pytest selection mutmut runs (the Rust unit tests
# peak at 4 MB), and small enough that the nightly runner's 4 mutmut workers at the cap, with
# their parent, stay under its 11 GB of free memory. Uncapped, core mutants that loop while
# pushing to a vector, or lift an allocation bound, passed 2 GB within seconds and took the
# nightly runner down.
MEMORY_CAP_BYTES = 2 * 1024**3
RUSTC = ("rustc", "-vV")
HOST_PREFIX = "host: "
# The cfg every target matches; a host triple's own runner key wins over it.
ALL_TARGETS = "'cfg(all())'"

RUST = "rust"
PYTHON = "python"
SHARD = "shard"
TOOLS = (RUST, PYTHON)
SHARDING = ("--sharding", "round-robin")
LIST_TOTAL = "list_total"
LIST_MUTANTS = ("mutants", "--package", CORE_PACKAGE, "--list", "--json")
SHARD_ID = re.compile(r"(\d+)/(\d+)", re.ASCII)
NO_PYTHON = "no python summary"

type Record = dict[str, str | int | float | None]
type Summary = dict[str, object]


def kept_modules(ported_root: Path) -> list[str]:
    """Lists the library files that ported packages keep in Python.

    Args:
        ported_root: The folder of `<area>.toml` disposition files.

    Returns:
        modules: Repository-relative posix paths of the `stays` modules, sorted, each once.
    """
    modules: set[str] = set()
    for path in sorted(ported_root.glob("*.toml")):
        table = tomllib.loads(path.read_text(encoding="utf-8"))
        package = AREA_PACKAGES.get(path.stem, path.stem)
        modules.update(f"{LIBRARY}/{package}/{name}.py" for name in table["stays"])
    return sorted(modules)


def stage_mutmut(root: Path, stage: Path, modules: Sequence[str]) -> None:
    """Fills the staging folder mutmut runs in: the library, the tests and a limited pyproject.

    Args:
        root: The repository root.
        stage: The staging folder; any earlier content is removed.
        modules: The library files mutmut may mutate.

    Raises:
        ValueError: When the repository's pyproject.toml has no `[tool.mutmut]` table.
    """
    settings = (root / PYPROJECT).read_text(encoding="utf-8")
    if MUTMUT_TABLE not in settings:
        raise ValueError(f"{PYPROJECT} has no {MUTMUT_TABLE.strip()} table")
    only_mutate = f"only_mutate = {json.dumps(list(modules))}\n"
    shutil.rmtree(stage, ignore_errors=True)
    for folder in (LIBRARY, TESTS):
        shutil.copytree(root / folder, stage / folder, ignore=shutil.ignore_patterns(*COPY_SKIP))
    (stage / PYPROJECT).write_text(
        settings.replace(MUTMUT_TABLE, MUTMUT_TABLE + only_mutate, 1), encoding="utf-8"
    )


def capped(command: Sequence[str]) -> list[str]:
    """Prefixes a command with the launcher that runs it under MEMORY_CAP_BYTES."""
    return [sys.executable, str(LAUNCHER), "--bytes", str(MEMORY_CAP_BYTES), "--", *command]


def host_triple(rustc_details: str) -> str:
    """Reads the host triple from the output of `rustc -vV`.

    Raises:
        ValueError: When the output has no host line.
    """
    for line in rustc_details.splitlines():
        if line.startswith(HOST_PREFIX):
            return line.removeprefix(HOST_PREFIX).strip()
    raise ValueError(f"rustc -vV printed no {HOST_PREFIX.strip()} line")


def _runner_arguments(host: str) -> list[str]:
    runner = json.dumps(capped([]))
    keys = (json.dumps(host), ALL_TARGETS)
    return [f"--cargo-arg=--config=target.{key}.runner={runner}" for key in keys]


def _score(detected: int, tested: int) -> float | None:
    return round(detected / tested, SCORE_DIGITS) if tested else None


def rust_score(outcomes: Mapping[str, object]) -> Record:
    """Reads cargo-mutants' outcome counts into a score record.

    The score counts a timed-out mutant as detected and leaves unviable ones out.

    Args:
        outcomes: The parsed mutants.out/outcomes.json.

    Returns:
        record: The status, the counts and the score, or a None score with no viable mutant.
    """
    counts = {key: int(str(outcomes[key])) for key in RUST_COUNTS}
    detected = counts["caught"] + counts["timeout"]
    return {
        "status": SCORED,
        **counts,
        "score": _score(detected, detected + counts["missed"]),
    }


def python_score(stats: Mapping[str, object]) -> Record:
    """Reads mutmut's CI stats into a score record, scored the way mutmut scores them.

    Args:
        stats: The parsed mutants/mutmut-cicd-stats.json.

    Returns:
        record: The status, the counts and the score: killed and timed-out mutants over all
            but the skipped ones, or None when none was tested.
    """
    counts = {key: int(str(stats[key])) for key in PYTHON_COUNTS}
    return {
        "status": SCORED,
        **counts,
        "score": _score(counts["killed"] + counts["timeout"], counts["total"] - counts["skipped"]),
    }


def _cannot_run(detail: str) -> Record:
    print(f"E: {detail}", file=sys.stderr)
    return {"status": CANNOT_RUN, "detail": detail}


def _read_record(
    folder: Path, output: Path, score: Callable[[Mapping[str, object]], Record]
) -> Record:
    """Scores one tool's JSON output, or returns a cannot-run record naming why it could not.

    Args:
        folder: The folder the tool ran in.
        output: The output file, relative to that folder.
        score: The function that turns the parsed output into a score record.

    Returns:
        record: The score record, or a cannot-run record when the output is missing,
            unreadable, not JSON, not an object or lacks a whole-number count.
    """
    try:
        return score(json.loads((folder / output).read_text(encoding="utf-8")))
    except UNREADABLE as error:
        return _cannot_run(f"cannot score {output.as_posix()}: {error!r}")


def list_total(cargo_mutants: Sequence[str], root: Path) -> int:
    """Counts the e8s-core mutants of an unsharded run with cargo-mutants' `--list --json`.

    Raises:
        OSError: When cargo-mutants cannot start.
        subprocess.CalledProcessError: When it fails.
        ValueError: When it prints no JSON.
        TypeError: When its JSON is not a list.
    """
    listed = subprocess.run(
        [*cargo_mutants, *LIST_MUTANTS], cwd=root, capture_output=True, encoding="utf-8", check=True
    ).stdout
    mutants = json.loads(listed)
    if not isinstance(mutants, list):
        raise TypeError(f"cargo-mutants listed a {type(mutants).__name__}, not a list")
    return len(mutants)


def run_rust(
    cargo_mutants: Sequence[str],
    root: Path,
    *,
    rustc: Sequence[str] = RUSTC,
    shard: str | None = None,
) -> Record:
    """Runs cargo-mutants on e8s-core, with a locked Cargo.lock, and returns its record.

    Cargo runs each test binary under the memory cap, through the launcher as the runner of the
    host triple and of every other target. Set with `--config`, the host triple's key wins over
    a runner from CARGO_TARGET_<TRIPLE>_RUNNER or a config file. cargo-mutants and the builds run
    uncapped, since linking needs far more memory than a test. rustdoc runs doctests without a
    runner, so a doctest would run uncapped; e8s-core has none.

    Args:
        cargo_mutants: The command that starts cargo-mutants.
        root: The repository root, where mutants.out is written.
        rustc: The command that prints rustc's version details, run in the root.
        shard: The `K/N` shard to run, dealt with SHARDING; every mutant when None. A shard's
            scored record adds `list_total`, the count of the unsharded run's mutants.

    Returns:
        record: The score record, or a cannot-run record when the host triple cannot be read,
            when a shard cannot list the mutants, for any other exit code, or for an outcomes
            file that cannot be scored.
    """
    try:
        details = subprocess.run(
            rustc, cwd=root, capture_output=True, encoding="utf-8", check=True
        ).stdout
        host = host_triple(details)
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        return _cannot_run(f"cannot read the host triple: {error!r}")
    listed = None
    if shard is not None:
        try:
            listed = list_total(cargo_mutants, root)
        except (OSError, subprocess.CalledProcessError, ValueError, TypeError) as error:
            return _cannot_run(f"cannot list the mutants: {error!r}")
    command = [
        *cargo_mutants,
        "mutants",
        "--package",
        CORE_PACKAGE,
        "--cargo-arg=--locked",
        *_runner_arguments(host),
        *(("--shard", shard, *SHARDING) if shard is not None else ()),
    ]
    exit_code = subprocess.run(command, cwd=root, check=False).returncode
    if exit_code not in CARGO_MUTANTS_SCORED_EXITS:
        return _cannot_run(f"cargo-mutants exited {exit_code}")
    record = _read_record(root, CARGO_MUTANTS_OUTCOMES, rust_score)
    if listed is None or record["status"] != SCORED:
        return record
    return {**record, LIST_TOTAL: listed}


def run_python(mutmut: Sequence[str], root: Path, ported_root: Path, stage: Path) -> Record:
    """Runs mutmut under the memory cap over the modules ported packages keep; returns its record.

    Args:
        mutmut: The command that starts mutmut.
        root: The repository root.
        ported_root: The folder of disposition files.
        stage: The staging folder mutmut runs in.

    Returns:
        record: The score record; a no-module record when no package keeps a module; a
            cannot-run record when the disposition files cannot be read, the stage cannot be
            filled, a mutmut command fails or its stats cannot be scored.
    """
    try:
        modules = kept_modules(ported_root)
    except UNREADABLE as error:
        return _cannot_run(f"cannot read the disposition files: {error!r}")
    if not modules:
        print(f"Skipping mutmut: {NO_KEPT_MODULES}")
        return {"status": NO_KEPT_MODULES}
    try:
        stage_mutmut(root, stage, modules)
    except (OSError, ValueError) as error:
        return _cannot_run(f"cannot stage mutmut: {error!r}")
    for action in ("run", "export-cicd-stats"):
        exit_code = subprocess.run(capped([*mutmut, action]), cwd=stage, check=False).returncode
        if exit_code != 0:
            return _cannot_run(f"mutmut {action} exited {exit_code}")
    return _read_record(stage, MUTMUT_STATS, python_score)


def record_scores(
    cargo_mutants: Sequence[str],
    root: Path = ROOT,
    *,
    tools: Sequence[str] = TOOLS,
    shard: str | None = None,
    mutmut: Sequence[str] = MUTMUT,
    ported_root: Path | None = None,
    rustc: Sequence[str] = RUSTC,
) -> int:
    """Runs cargo-mutants, then mutmut, or only one of them, and writes their records.

    Args:
        cargo_mutants: The command that starts cargo-mutants.
        root: The repository root; the summary and the staging folder go under it.
        tools: The tools to run, out of TOOLS.
        shard: The `K/N` shard of the Rust mutants to run, also written to the summary.
        mutmut: The command that starts mutmut.
        ported_root: The folder of disposition files; PORTED_ROOT under root by default.
        rustc: The command that prints rustc's version details, run in the root so the
            repository's toolchain pin applies.

    Returns:
        exit_code: 1 when a tool could not run, else 0, whatever the scores.
    """
    records: dict[str, Record] = {}
    if RUST in tools:
        records[RUST] = run_rust(cargo_mutants, root, rustc=rustc, shard=shard)
    if PYTHON in tools:
        stage = root / STAGE
        records[PYTHON] = run_python(mutmut, root, ported_root or root / PORTED_ROOT, stage)
    summary: Summary = {SHARD: shard, **records} if shard is not None else {**records}
    (root / SUMMARY).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {SUMMARY.as_posix()}")
    return 1 if any(record["status"] == CANNOT_RUN for record in records.values()) else 0


def parse_shard(text: str) -> tuple[int, int]:
    """Reads a `K/N` shard id: shard K, counted from 0, of N shards.

    Raises:
        ValueError: When the text is not two whole numbers with 0 <= K < N.
    """
    found = SHARD_ID.fullmatch(text)
    if found is None or int(found[1]) >= int(found[2]):
        raise ValueError(f"shard id {text!r} is not K/N with 0 <= K < N")
    return int(found[1]), int(found[2])


def _read_partials(folder: Path) -> tuple[list[tuple[str, Record]], list[Record], list[str]]:
    """Reads the partial summary in each subfolder of a folder, in path order.

    Returns:
        shards: Each Rust partial's shard id and record.
        python: Each Python partial's record.
        unreadable: One line per partial that cannot be read or holds anything else.
    """
    shards: list[tuple[str, Record]] = []
    python: list[Record] = []
    unreadable: list[str] = []
    for path in sorted(folder.glob(f"*/{SUMMARY.name}")):
        name = path.relative_to(folder).as_posix()
        try:
            partial = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(partial, dict):
                raise TypeError(f"{name} is not an object")
            if set(partial) == {SHARD, RUST} and isinstance(partial[RUST], dict):
                shards.append((str(partial[SHARD]), partial[RUST]))
            elif set(partial) == {PYTHON} and isinstance(partial[PYTHON], dict):
                python.append(partial[PYTHON])
            else:
                raise ValueError(f"{name} holds neither one shard's rust record nor a python one")
        except UNREADABLE as error:
            unreadable.append(f"cannot read {name}: {error!r}")
    return shards, python, unreadable


def _shard_problems(shards: Sequence[tuple[str, Record]], count: int) -> list[str]:
    """Lists the shard ids that are malformed, out of range, repeated or missing."""
    problems: list[str] = []
    seen: dict[int, int] = {}
    for shard, _ in shards:
        try:
            index, of = parse_shard(shard)
        except ValueError as error:
            problems.append(str(error))
            continue
        if of != count:
            problems.append(f"shard {shard} is not one of {count} shards")
            continue
        seen[index] = seen.get(index, 0) + 1
    problems += [f"shard {k}/{count} appears {n} times" for k, n in sorted(seen.items()) if n > 1]
    missing = [f"{k}/{count}" for k in range(count) if k not in seen]
    if missing:
        problems.append(f"missing shards {', '.join(missing)}")
    return problems


def _listed_problems(total: int, listed: set[int]) -> list[str]:
    """Names a disagreement between the shards' unsharded counts, or with their own sum."""
    if len(listed) > 1:
        return [f"the shards list {', '.join(map(str, sorted(listed)))} mutants"]
    if listed and total not in listed:
        return [f"the shards hold {total} mutants, not the {min(listed)} listed"]
    return []


def _merge_rust(shards: Sequence[tuple[str, Record]], count: int) -> Summary:
    """Sums the shard records' counts and scores the sum, or names why it cannot.

    Every shard must name the same unsharded count, and the shard counts must sum to it.

    Returns:
        record: The scored record of the summed counts, or a cannot-run record; either way with
            the shard records it read under `per_shard`.
    """
    problems = _shard_problems(shards, count)
    summed: dict[str, int] = dict.fromkeys(RUST_COUNTS, 0)
    listed: set[int] = set()
    for shard, record in shards:
        if record.get("status") != SCORED:
            problems.append(f"shard {shard} cannot run: {record.get('detail')}")
            continue
        try:
            for key in RUST_COUNTS:
                summed[key] += int(str(record[key]))
            listed.add(int(str(record[LIST_TOTAL])))
        except UNREADABLE as error:
            problems.append(f"shard {shard} has unreadable counts: {error!r}")
    if not problems:
        problems = _listed_problems(summed["total_mutants"], listed)
    merged: Summary = {**(_cannot_run("; ".join(problems)) if problems else rust_score(summed))}
    return {**merged, "per_shard": [{SHARD: shard, **record} for shard, record in shards]}


def _merge_python(records: Sequence[Record]) -> Record:
    if not records:
        return _cannot_run(NO_PYTHON)
    if len(records) > 1:
        return _cannot_run(f"{len(records)} python summaries")
    return records[0]


def merge_summaries(folder: Path, shards: int) -> Summary:
    """Merges the partial summaries the nightly's legs leave in the subfolders of a folder.

    Args:
        folder: The folder whose subfolders each hold one leg's mutants-summary.json.
        shards: The number of Rust shards the run was split into.

    Returns:
        summary: The shard count, the merged Rust record and the Python record; a partial that
            cannot be read makes both records cannot-run.
    """
    rust_shards, python, unreadable = _read_partials(folder)
    rust = _merge_rust(rust_shards, shards)
    python_record: Summary = {**_merge_python(python)}
    if unreadable:
        detail = "; ".join(unreadable)
        rust = {**_cannot_run(detail), "per_shard": rust["per_shard"]}
        python_record = {**_cannot_run(detail)}
    return {"shards": shards, RUST: rust, PYTHON: python_record}


def merge_scores(folder: Path, shards: int, out: Path) -> int:
    """Merges the legs' partial summaries into one file and returns the exit code.

    Args:
        folder: The folder whose subfolders each hold one leg's mutants-summary.json.
        shards: The number of Rust shards the run was split into.
        out: The merged summary file to write.

    Returns:
        exit_code: 1 when either merged record is cannot-run, else 0, whatever the scores.
    """
    summary = merge_summaries(folder, shards)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out.as_posix()}")
    records = (summary[RUST], summary[PYTHON])
    return 1 if any(isinstance(r, dict) and r["status"] == CANNOT_RUN for r in records) else 0


def _shard(text: str) -> str:
    try:
        parse_shard(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return text


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive whole number")
    return value


def main(argv: list[str] | None = None) -> int:
    """Parses a run of both tools, one tool or one Rust shard, or a merge; returns its exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1] if __doc__ else None)
    parser.add_argument("--cargo-mutants", help="the cargo-mutants executable")
    parser.add_argument("--only", choices=TOOLS, help="run only this tool")
    parser.add_argument("--shard", type=_shard, help="run only Rust shard K/N, with --only rust")
    parser.add_argument("--merge", type=Path, help="merge the partial summaries in this folder")
    parser.add_argument("--shards", type=_positive, help="the number of Rust shards to merge")
    parser.add_argument("--out", type=Path, help="the merged summary to write")
    args = parser.parse_args(argv)
    if args.merge is not None:
        runs_a_tool = (args.cargo_mutants, args.only, args.shard) != (None, None, None)
        if args.shards is None or args.out is None or runs_a_tool:
            parser.error("--merge needs --shards and --out, and runs no tool")
        return merge_scores(args.merge, args.shards, args.out)
    if args.shards is not None or args.out is not None:
        parser.error("--shards and --out belong to --merge")
    if args.shard is not None and args.only != RUST:
        parser.error("--shard needs --only rust")
    tools = (args.only,) if args.only else TOOLS
    if RUST in tools and args.cargo_mutants is None:
        parser.error("--cargo-mutants is required to run cargo-mutants")
    cargo_mutants = [args.cargo_mutants] if args.cargo_mutants else []
    return record_scores(cargo_mutants, tools=tools, shard=args.shard)


if __name__ == "__main__":
    sys.exit(main())
