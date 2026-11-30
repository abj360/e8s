#!/usr/bin/env python3

"""
test_storage_budgets.py --- the storage budgets of layout 2: saves, history reads, validation

Each row times one storage exit criterion on both backends (files: FileRepository under the
pytest temp folder; memory: InMemoryRepository) at 300 spots x 60 sets and at the caps, 300 x
1,000 and 5,000 x 60. Rows record their budget, size, backend and the load average before and
after in extra_info. The budgets are targets, not gates: a row over budget records its number
and passes.

The rows run only when E8S_STORAGE_BUDGETS=1. Their sizes are fixed, not tiered, and the cap
shows take minutes, so `nox -s bench` skips them and its >20% rule at tier M is unchanged. Run
one size at a time, for example
`E8S_STORAGE_BUDGETS=1 uv run pytest -m bench tests/bench/test_storage_budgets.py -k 300x60`.
test_storage_helpers_at_a_tiny_size is not a benchmark: the default suite runs every helper
once at a tiny size, so the module cannot rot.

Shows come from show_cache.cached_show, which builds each seeded show once and caches it
on disk.

Save rows come in two kinds. `session` loads and saves through the repository object that
wrote the history, as every save after the first in one process does; its decode cache is
warm. `reopened` (files only) loads and saves through a new FileRepository on the same root, as
the first save after opening a repository does; that save decodes the whole new tree to check
its digests, so at 300 x 60 a files save meets 50 ms only from the second save in a process
(about 20 ms), not on the first (about 230 ms). A memory repository cannot be reopened, so
memory rows are `session` only.

Contains:
    fresh_repo(): creates an empty repository of one backend
    reopen(): returns a repository on the same storage with cold caches
    commit_history(): saves a show, then one-spot edits of it, one revision each
    edit_setup(): returns a setup that loads the head and edits one spot, for timing a save
    load_edit_save(): loads the head, edits one spot and saves it
    cold_workspace(): opens a workspace on a reopened repository
    primed_workspace(): opens a cold workspace that has already decoded a base revision
    test_storage_helpers_at_a_tiny_size(): runs every helper once at a tiny size
    test_cached_show_fails_closed(): refuses a cache file with a bad key, digest, body or bytes
    test_head(): times head() at 1,000 revisions, warm and on a reopened repository
    test_events_since_200_revisions(): times events_since over 200 revisions at 300 x 60
    test_events_since_two_revisions(): times events_since over 2 revisions at 300 x 1,000
    test_events_since_from_the_root(): times events_since from the root over 3 revisions at
        300 x 1,000
    test_one_spot_save(): times save_show alone after a one-spot edit
    test_load_edit_save(): times loading the head, a one-spot edit and its save together
    test_load_show(): times load_show at 1 and at 1,000 revisions
    test_validate_show(): times whole-show validation
    test_revalidate(): times incremental validation of a one-spot edit
"""

import gzip
import hashlib
import itertools
import json
import os
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from pytest_benchmark.fixture import BenchmarkFixture

from e8s.core.validation import ValidationReport
from e8s.show.events import events_since
from e8s.show.file_repository import FileRepository
from e8s.show.history_models import Revision
from e8s.show.memory_backend import InMemoryRepository
from e8s.show.models import Show
from e8s.show.revalidate import revalidate
from e8s.show.show_io import load_show, save_show
from e8s.show.storage import ROOT_REVISION, Repository
from e8s.show.validate import validate_show
from e8s.show.workspace import Workspace, open_workspace
from tests.bench.show_cache import Size, StaleCacheError, cache_dir, cache_path, cached_show
from tests.bench.test_budgets import (
    AT,
    BENCH_SEED,
    BUDGET_S,
    SHOW_ID,
    STEP,
    _one_spot_edit,
    _pedantic,
)

OPT_IN_ENV = "E8S_STORAGE_BUDGETS"
MEMORY, FILES = "memory", "files"
BACKENDS = (MEMORY, FILES)
HEAD_REVISIONS = 1000
HISTORY_REVISIONS = 200
HISTORY_ROUNDS = 5
CAP_EDITS = 2
SAVE_ROUNDS = 10
CAP_ROUNDS = 3
HEAD_ROUNDS = 200
VALIDATE_ROUNDS = 3
CAP_BUDGET_S = 0.1
REVALIDATE_BUDGET_S = 0.05
LOAD_SPREAD = 0.1
EDIT_X = -1.0
TIMED_X = -10.0
TIMED_AT = AT + timedelta(days=1)

Setup = Callable[[], tuple[tuple[object, ...], dict[str, object]]]
SMALL = Size(300, 60)
LONG = Size(300, 1000)
WIDE = Size(5000, 60)
TINY = Size(8, 3)
SIZES = (SMALL, LONG, WIDE)

storage_bench = pytest.mark.skipif(
    os.environ.get(OPT_IN_ENV) != "1", reason=f"set {OPT_IN_ENV}=1 to run the storage budgets"
)


def fresh_repo(backend: str, root: Path) -> Repository:
    """Creates an empty repository of one backend; a file repository lives under `root`."""
    return FileRepository(root) if backend == FILES else InMemoryRepository()


def reopen(repo: Repository) -> Repository:
    """Returns a repository on the same storage with cold caches; memory keeps its one object."""
    return FileRepository(repo.root) if isinstance(repo, FileRepository) else repo


def commit_history(repo: Repository, show: Show, edits: int) -> str:
    """Saves a show, then `edits` one-spot edits of it, one revision each.

    Args:
        repo: Empty repository to save into.
        show: Show to save first.
        edits: One-spot edits saved after it.

    Returns:
        base: Revision ID of the first save.
    """
    ws = open_workspace(repo, SHOW_ID)
    base = save_show(ws, show, AT).id
    current = show._copied(update={"revision": base})
    for n in range(edits):
        edited = _one_spot_edit(current, EDIT_X - n % 2)
        current = edited._copied(update={"revision": save_show(ws, edited, AT + STEP * (n + 1)).id})
    assert len(repo.revisions(SHOW_ID)) == edits + 1
    return base


def edit_setup(repo: Repository, *, is_reopened: bool) -> Setup:
    """Returns a setup that loads the head and edits one spot, for timing the save alone.

    Each call moves the spot to a new place, so every timed save writes one changed set.

    Args:
        repo: Repository holding the show.
        is_reopened: Whether each call loads through a reopened repository, as the first save
            of a new session does, instead of through `repo` itself.

    Returns:
        setup: A pytest-benchmark setup returning save_show's arguments.
    """
    rounds = itertools.count(1)

    def setup() -> tuple[tuple[object, ...], dict[str, object]]:
        n = next(rounds)
        ws = open_workspace(reopen(repo) if is_reopened else repo, SHOW_ID)
        edited = _one_spot_edit(load_show(ws), TIMED_X - n)
        return (ws, edited, TIMED_AT + STEP * n), {}

    return setup


def load_edit_save(repo: Repository, n: int, *, is_reopened: bool) -> Revision:
    """Loads the head, moves one spot to a new place and saves it.

    Args:
        repo: Repository holding the show.
        n: Round number; each round moves the spot to another place.
        is_reopened: Whether to go through a reopened repository instead of `repo` itself.

    Returns:
        revision: The saved revision.
    """
    ws = open_workspace(reopen(repo) if is_reopened else repo, SHOW_ID)
    return save_show(ws, _one_spot_edit(load_show(ws), TIMED_X - n), TIMED_AT + STEP * n)


def _head(repo: Repository) -> str:
    return repo.head(SHOW_ID)


def cold_workspace(repo: Repository) -> Workspace:
    """Opens a workspace on a reopened repository, so no revision is decoded yet."""
    return open_workspace(reopen(repo), SHOW_ID)


def primed_workspace(repo: Repository, base: str) -> Workspace:
    """Opens a cold workspace and decodes the show at `base`, the cost events_since starts with."""
    ws = cold_workspace(repo)
    ws.show_at(base)
    return ws


def _measure(
    benchmark: BenchmarkFixture,
    target: Callable[..., object],
    rounds: int,
    setup: Setup | None = None,
    **info: object,
) -> object:
    benchmark.extra_info.update(info)
    benchmark.extra_info["load_before"] = os.getloadavg()
    result: object = _pedantic(benchmark)(target, setup=setup, rounds=rounds, iterations=1)
    benchmark.extra_info["load_after"] = os.getloadavg()
    return result


def _rounds(size: Size) -> int:
    return SAVE_ROUNDS if size == SMALL else CAP_ROUNDS


def _budget(size: Size, small_budget: float) -> float:
    return small_budget if size == SMALL else CAP_BUDGET_S


@pytest.fixture(scope="module", params=SIZES, ids=[s.label for s in SIZES])
def sized(request: pytest.FixtureRequest) -> tuple[Size, Show]:
    """Returns one exit size and its cached seeded show."""
    size: Size = request.param
    return size, cached_show(BENCH_SEED, size, cache_dir())


@pytest.fixture(scope="module")
def small() -> Show:
    """Returns the cached seeded 300 x 60 show."""
    return cached_show(BENCH_SEED, SMALL, cache_dir())


@pytest.fixture(scope="module", params=BACKENDS)
def backend(request: pytest.FixtureRequest) -> str:
    """Returns one backend name: memory or files."""
    name: str = request.param
    return name


@pytest.fixture(scope="module")
def long_history(backend: str, small: Show, tmp_path_factory: pytest.TempPathFactory) -> Repository:
    """Returns a 300 x 60 repository holding 1,000 one-spot edits after its first save."""
    repo = fresh_repo(backend, tmp_path_factory.mktemp(f"{backend}-1000"))
    commit_history(repo, small, HEAD_REVISIONS)
    return repo


@pytest.fixture(scope="module")
def full_reports() -> dict[Size, ValidationReport]:
    """Returns the whole-show reports test_validate_show computed, keyed by size."""
    return {}


def _report(reports: dict[Size, ValidationReport], size: Size, show: Show) -> ValidationReport:
    if size not in reports:
        reports[size] = validate_show(show)
    return reports[size]


def test_storage_helpers_at_a_tiny_size(tmp_path: Path) -> None:
    """Runs every helper the rows use once at 8 spots x 3 sets, on both backends."""
    show = cached_show(BENCH_SEED, TINY, tmp_path / "cache")
    assert cached_show(BENCH_SEED, TINY, tmp_path / "cache") == show
    for backend in BACKENDS:
        repo = fresh_repo(backend, tmp_path / backend)
        base = commit_history(repo, show, CAP_EDITS)
        cold = events_since(cold_workspace(repo), base)
        assert events_since(primed_workspace(repo, base), base) == cold
        assert len({e.revision for e in cold}) == CAP_EDITS
        assert events_since(cold_workspace(repo), ROOT_REVISION) == cold
        assert reopen(repo).head(SHOW_ID) == repo.head(SHOW_ID)
        for is_reopened in (False, True):
            ws, edited, at = edit_setup(repo, is_reopened=is_reopened)()[0]
            assert isinstance(ws, Workspace)
            assert isinstance(edited, Show)
            assert isinstance(at, datetime)
            saved = save_show(ws, edited, at)
        session = load_edit_save(repo, CAP_EDITS, is_reopened=False)
        assert session.parent == saved.id
        assert load_edit_save(repo, CAP_EDITS + 1, is_reopened=True).parent == session.id
        assert load_show(cold_workspace(repo)).revision == repo.head(SHOW_ID)
    after = _one_spot_edit(show, EDIT_X)
    assert revalidate(_report({}, TINY, show), show, after) == validate_show(after)


def _tampered(header: dict[str, str], body: bytes) -> bytes:
    return gzip.compress(json.dumps(header).encode() + b"\n" + body)


@pytest.mark.parametrize("tamper", ["key", "digest", "body", "truncated"])
def test_cached_show_fails_closed(tmp_path: Path, tamper: str) -> None:
    """Refuses a cache file whose key, digest, body or bytes do not match, never rebuilding."""
    cached_show(BENCH_SEED, TINY, tmp_path)
    path = cache_path(BENCH_SEED, TINY, tmp_path)
    raw = path.read_bytes()
    header_line, _, body = gzip.decompress(raw).partition(b"\n")
    header: dict[str, str] = json.loads(header_line)
    empty = b"{}"
    files = {
        "key": _tampered({**header, "key": "0" * len(header["key"])}, body),
        "digest": _tampered({**header, "sha256": "0" * len(header["sha256"])}, body),
        "body": _tampered({**header, "sha256": hashlib.sha256(empty).hexdigest()}, empty),
        "truncated": raw[: len(raw) // 2],
    }
    reasons = {"key": "key", "digest": "digest", "body": "decode", "truncated": "read"}
    path.write_bytes(files[tamper])
    with pytest.raises(StaleCacheError, match=reasons[tamper]):
        cached_show(BENCH_SEED, TINY, tmp_path)
    assert path.read_bytes() == files[tamper]


@pytest.mark.bench
@storage_bench
@pytest.mark.parametrize("size", [SMALL], ids=[SMALL.label])
@pytest.mark.parametrize("is_reopened", [False, True], ids=["warm", "reopened"])
def test_head(
    benchmark: BenchmarkFixture,
    backend: str,
    size: Size,
    is_reopened: bool,
    long_history: Repository,
) -> None:
    """Times head() at 1,000 revisions; `reopened` calls it on a new FileRepository each round."""
    if is_reopened and backend == MEMORY:
        pytest.skip("a memory repository cannot be reopened")
    head = _measure(
        benchmark,
        _head,
        HEAD_ROUNDS,
        setup=lambda: ((reopen(long_history) if is_reopened else long_history,), {}),
        backend=backend,
        reopened=is_reopened,
        size=size.label,
        revisions=len(long_history.revisions(SHOW_ID)),
        budget_s=BUDGET_S["head"],
    )
    assert head == long_history.revisions(SHOW_ID)[-1].id


@pytest.mark.bench
@storage_bench
@pytest.mark.parametrize("size", [SMALL], ids=[SMALL.label])
def test_events_since_200_revisions(
    benchmark: BenchmarkFixture, backend: str, size: Size, small: Show, tmp_path: Path
) -> None:
    """Times events_since after the first save over 200 one-spot edits, on a new workspace."""
    repo = fresh_repo(backend, tmp_path)
    base = commit_history(repo, small, HISTORY_REVISIONS)
    events = _measure(
        benchmark,
        events_since,
        HISTORY_ROUNDS,
        setup=lambda: ((cold_workspace(repo), base), {}),
        backend=backend,
        size=size.label,
        revisions=HISTORY_REVISIONS,
        budget_s=BUDGET_S["events_since"],
    )
    assert isinstance(events, list)
    assert len(events) >= HISTORY_REVISIONS


@pytest.mark.bench
@storage_bench
@pytest.mark.parametrize("size", [LONG], ids=[LONG.label])
@pytest.mark.parametrize("is_primed", [False, True], ids=["cold", "primed"])
def test_events_since_two_revisions(
    benchmark: BenchmarkFixture, backend: str, size: Size, is_primed: bool, tmp_path: Path
) -> None:
    """Times events_since over 2 revisions at 300 x 1,000, apart from decoding the base."""
    repo = fresh_repo(backend, tmp_path)
    base = commit_history(repo, cached_show(BENCH_SEED, size, cache_dir()), CAP_EDITS)

    def setup() -> tuple[tuple[object, ...], dict[str, object]]:
        ws = primed_workspace(repo, base) if is_primed else cold_workspace(repo)
        return (ws, base), {}

    events = _measure(
        benchmark,
        events_since,
        CAP_ROUNDS,
        setup=setup,
        backend=backend,
        size=size.label,
        revisions=CAP_EDITS,
        primed=is_primed,
        budget_s=CAP_BUDGET_S,
    )
    assert isinstance(events, list)
    assert len(events) >= CAP_EDITS


@pytest.mark.bench
@storage_bench
@pytest.mark.parametrize("size", [LONG], ids=[LONG.label])
def test_events_since_from_the_root(
    benchmark: BenchmarkFixture, backend: str, size: Size, tmp_path: Path
) -> None:
    """Times events_since from the root at 300 x 1,000: the first save and 2 one-spot edits."""
    repo = fresh_repo(backend, tmp_path)
    commit_history(repo, cached_show(BENCH_SEED, size, cache_dir()), CAP_EDITS)
    events = _measure(
        benchmark,
        events_since,
        CAP_ROUNDS,
        setup=lambda: ((cold_workspace(repo), ROOT_REVISION), {}),
        backend=backend,
        size=size.label,
        revisions=CAP_EDITS + 1,
        budget_s=CAP_BUDGET_S,
    )
    assert isinstance(events, list)
    assert len(events) >= CAP_EDITS


def _repo_at(
    revisions: int, backend: str, show: Show, root: Path, request: pytest.FixtureRequest
) -> Repository:
    if revisions == HEAD_REVISIONS:
        history: Repository = request.getfixturevalue("long_history")
        return history
    repo = fresh_repo(backend, root)
    commit_history(repo, show, 0)
    return repo


@pytest.mark.bench
@storage_bench
@pytest.mark.parametrize("revisions", [1, HEAD_REVISIONS])
@pytest.mark.parametrize("is_reopened", [False, True], ids=["session", "reopened"])
def test_one_spot_save(
    benchmark: BenchmarkFixture,
    backend: str,
    sized: tuple[Size, Show],
    revisions: int,
    is_reopened: bool,
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """Times save_show alone; loading the head and the edit happen in the untimed setup."""
    size, show = sized
    if revisions == HEAD_REVISIONS and size != SMALL:
        pytest.skip("history depth is measured at 300 x 60 only")
    if is_reopened and backend == MEMORY:
        pytest.skip("a memory repository cannot be reopened")
    repo = _repo_at(revisions, backend, show, tmp_path, request)
    stored = len(repo.revisions(SHOW_ID))
    saved = _measure(
        benchmark,
        save_show,
        _rounds(size),
        setup=edit_setup(repo, is_reopened=is_reopened),
        reopened=is_reopened,
        backend=backend,
        size=size.label,
        revisions=stored,
        budget_s=_budget(size, BUDGET_S["one_spot_save"]),
    )
    assert isinstance(saved, Revision)
    assert len(repo.revisions(SHOW_ID)) == stored + _rounds(size)


@pytest.mark.bench
@storage_bench
@pytest.mark.parametrize("is_reopened", [False, True], ids=["session", "reopened"])
def test_load_edit_save(
    benchmark: BenchmarkFixture,
    backend: str,
    sized: tuple[Size, Show],
    is_reopened: bool,
    tmp_path: Path,
) -> None:
    """Times the whole path an editor takes: load the head, move one spot, save."""
    size, show = sized
    if is_reopened and backend == MEMORY:
        pytest.skip("a memory repository cannot be reopened")
    repo = fresh_repo(backend, tmp_path)
    commit_history(repo, show, 0)
    rounds = itertools.count(1)
    saved = _measure(
        benchmark,
        load_edit_save,
        _rounds(size),
        setup=lambda: ((repo, next(rounds)), {"is_reopened": is_reopened}),
        backend=backend,
        reopened=is_reopened,
        size=size.label,
        revisions=1,
    )
    assert isinstance(saved, Revision)
    assert len(repo.revisions(SHOW_ID)) == 1 + _rounds(size)


@pytest.mark.bench
@storage_bench
@pytest.mark.parametrize("size", [SMALL], ids=[SMALL.label])
@pytest.mark.parametrize("revisions", [1, HEAD_REVISIONS])
def test_load_show(
    benchmark: BenchmarkFixture,
    backend: str,
    size: Size,
    small: Show,
    revisions: int,
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """Times load_show on a cold workspace; 1,000 revisions should cost within 10% of one."""
    repo = _repo_at(revisions, backend, small, tmp_path, request)
    loaded = _measure(
        benchmark,
        load_show,
        SAVE_ROUNDS,
        setup=lambda: ((cold_workspace(repo),), {}),
        backend=backend,
        size=size.label,
        revisions=len(repo.revisions(SHOW_ID)),
        budget_spread=LOAD_SPREAD,
    )
    assert isinstance(loaded, Show)
    assert loaded.revision == repo.head(SHOW_ID)


@pytest.mark.bench
@storage_bench
def test_validate_show(
    benchmark: BenchmarkFixture,
    sized: tuple[Size, Show],
    full_reports: dict[Size, ValidationReport],
) -> None:
    """Records whole-show validation, which the storage work leaves unchanged."""
    size, show = sized
    report = _measure(
        benchmark,
        validate_show,
        VALIDATE_ROUNDS if size == SMALL else 1,
        setup=lambda: ((show,), {}),
        size=size.label,
        budget_s=BUDGET_S["validate_show"],
    )
    assert isinstance(report, ValidationReport)
    assert report.ok
    full_reports[size] = report


@pytest.mark.bench
@storage_bench
def test_revalidate(
    benchmark: BenchmarkFixture,
    sized: tuple[Size, Show],
    full_reports: dict[Size, ValidationReport],
) -> None:
    """Times revalidate() of a one-spot edit against the whole report of the show before it."""
    size, show = sized
    previous = _report(full_reports, size, show)
    after = _one_spot_edit(show, EDIT_X)
    report = _measure(
        benchmark,
        revalidate,
        SAVE_ROUNDS,
        setup=lambda: ((previous, show, after), {}),
        size=size.label,
        budget_s=_budget(size, REVALIDATE_BUDGET_S),
    )
    assert isinstance(report, ValidationReport)
