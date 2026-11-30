#!/usr/bin/env python3

"""
test_events_reads.py --- tests that events_since reads only the documents later revisions changed

Contains:
    test_regression_events_since_reads_no_whole_base_show: derives the events of two one-spot
        edits on a cold workspace from a bounded number of blob reads, without show_at
    test_events_since_refuses_a_damaged_base_document_it_compares: fails closed when a base
        document the first later revision changed no longer matches its digest
    test_regression_events_since_from_the_root_reads_no_whole_first_show: derives the events
        from the root on a cold workspace from a bounded number of blob reads at two show sizes,
        without show_at
    test_events_since_from_the_root_refuses_a_damaged_first_document_it_compares: fails closed
        when a first-revision document the next revision changed no longer matches its digest
    test_events_since_from_the_root_reads_no_first_document_it_does_not_compare: gives the clean
        events when a first-revision document no later revision changed is damaged
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from e8s.core.error_codes import ErrorCode
from e8s.core.errors import StorageError
from e8s.core.ids import SetId
from e8s.show.backend import RepositoryBackend
from e8s.show.changes import apply_change
from e8s.show.collab_models import PlacementOp
from e8s.show.document_repository import DocumentRepository
from e8s.show.events import events_since
from e8s.show.file_backend import OBJECT_DIR, FileBackend
from e8s.show.file_repository import FileRepository
from e8s.show.integrity import LazyBlobs
from e8s.show.memory_backend import InMemoryRepository, _MemoryBackend
from e8s.show.models import Show
from e8s.show.show_io import load_show, save_show
from e8s.show.storage import ROOT_REVISION
from e8s.show.workspace import Workspace, open_workspace
from tests.fixtures.fsck_repos import show_path
from tests.fixtures.generators import seeded_show

AT = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
STEP = timedelta(minutes=1)
SHOW_ID = "events_reads"
SEED = 11
SPOTS = 8
SETS = 120
SIZES = (30, SETS)
EDITED_SETS = ("2", "20")
EDITED_DOC = f"/sets/{EDITED_SETS[0]}/drill.json"
UNEDITED_DOC = "/sets/3/drill.json"
# Per later revision: show.json (once per digest), and the edited set's set.json and unchanged
# role documents, which the base and the revision share.
READS_PER_REVISION = 4

type Backend = type[_MemoryBackend] | type[FileBackend]
type RepositoryMaker = Callable[[Path], DocumentRepository]

REPOSITORIES: dict[str, tuple[Backend, RepositoryMaker]] = {
    "memory": (_MemoryBackend, lambda _: InMemoryRepository()),
    "files": (FileBackend, FileRepository),
}


@pytest.fixture(scope="module")
def large_show() -> Show:
    return seeded_show(SEED, SPOTS, SETS)


@pytest.fixture(scope="module", params=SIZES, ids=[f"{SPOTS}x{sets}" for sets in SIZES])
def sized_show(request: pytest.FixtureRequest, large_show: Show) -> Show:
    """Returns the seeded show at each of SIZES sets."""
    sets: int = request.param
    return large_show if sets == SETS else seeded_show(SEED, SPOTS, sets)


def _one_spot_history(repo: DocumentRepository, show: Show) -> str:
    """Saves `show`, then one one-spot edit per set in EDITED_SETS; returns the base revision."""
    ws = open_workspace(repo, SHOW_ID)
    base = save_show(ws, show, AT).id
    spot = show.cast.ids()[0]
    for n, set_id in enumerate(EDITED_SETS, start=1):
        stored = next(p for p in show.set(set_id).placements if p.entity == spot)
        moved = PlacementOp(set_id=SetId(set_id), placement=stored.replace(x=-50.0 - n))
        save_show(ws, apply_change(load_show(ws), [moved], force=True), AT + n * STEP)
    return base


def _count_blobs[B: RepositoryBackend](
    patched: pytest.MonkeyPatch, backend: type[B], digests: list[str]
) -> None:
    """Records each blob digest a backend class reads."""
    blob = backend.blob

    def counting_blob(self: B, show_id: str, digest: str) -> bytes:
        digests.append(digest)
        return blob(self, show_id, digest)

    patched.setattr(backend, "blob", counting_blob)


@contextmanager
def _counted(
    monkeypatch: pytest.MonkeyPatch, backend: Backend
) -> Iterator[tuple[list[str], list[str]]]:
    """Records each blob digest the backend reads and each revision show_at is asked for."""
    digests: list[str] = []
    revisions: list[str] = []
    show_at = Workspace.show_at

    def counting_show_at(self: Workspace, revision: str) -> Show | None:
        revisions.append(revision)
        return show_at(self, revision)

    with monkeypatch.context() as patched:
        _count_blobs(patched, backend, digests)
        patched.setattr(Workspace, "show_at", counting_show_at)
        yield digests, revisions


@pytest.mark.parametrize("kind", sorted(REPOSITORIES))
def test_regression_events_since_reads_no_whole_base_show(
    kind: str, large_show: Show, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, make = REPOSITORIES[kind]
    repo = make(tmp_path)
    base = _one_spot_history(repo, large_show)
    later = repo.revisions(SHOW_ID)[1:]
    changed = [path for r in later for path in r.changed]
    with _counted(monkeypatch, backend) as (blobs, shows):
        events = events_since(open_workspace(repo, SHOW_ID), base)
    assert [(e.kind, e.revision) for e in events] == [("move", r.id) for r in later]
    assert changed == [f"/sets/{set_id}/drill.json" for set_id in EDITED_SETS]
    assert shows == []
    assert len(blobs) <= 2 * len(changed) + READS_PER_REVISION * len(later)


def _damaged(repo: FileRepository, revision: str, path: str) -> None:
    """Overwrites the blob a revision stores for `path`, so its digest no longer matches."""
    stored = repo.documents(SHOW_ID, revision)
    assert isinstance(stored, LazyBlobs)
    damaged = show_path(repo.root, SHOW_ID) / OBJECT_DIR / stored.digests[path]
    damaged.chmod(0o600)
    damaged.write_bytes(b"{}")


def test_events_since_refuses_a_damaged_base_document_it_compares(
    large_show: Show, tmp_path: Path
) -> None:
    repo = FileRepository(tmp_path)
    base = _one_spot_history(repo, large_show)
    _damaged(repo, base, EDITED_DOC)
    with pytest.raises(StorageError) as caught:
        events_since(open_workspace(repo, SHOW_ID), base)
    assert caught.value.code == ErrorCode.CORRUPT


@pytest.mark.parametrize("kind", sorted(REPOSITORIES))
def test_regression_events_since_from_the_root_reads_no_whole_first_show(
    kind: str, sized_show: Show, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, make = REPOSITORIES[kind]
    repo = make(tmp_path)
    _one_spot_history(repo, sized_show)
    later = repo.revisions(SHOW_ID)[1:]
    changed = [path for r in later for path in r.changed]
    with _counted(monkeypatch, backend) as (blobs, shows):
        events = events_since(open_workspace(repo, SHOW_ID), ROOT_REVISION)
    assert [(e.kind, e.revision) for e in events] == [("move", r.id) for r in later]
    assert changed == [f"/sets/{set_id}/drill.json" for set_id in EDITED_SETS]
    assert shows == []
    assert len(blobs) <= 2 * len(changed) + READS_PER_REVISION * len(later)


def test_events_since_from_the_root_refuses_a_damaged_first_document_it_compares(
    large_show: Show, tmp_path: Path
) -> None:
    repo = FileRepository(tmp_path)
    first = _one_spot_history(repo, large_show)
    _damaged(repo, first, EDITED_DOC)
    with pytest.raises(StorageError) as caught:
        events_since(open_workspace(repo, SHOW_ID), ROOT_REVISION)
    assert caught.value.code == ErrorCode.CORRUPT


def test_events_since_from_the_root_reads_no_first_document_it_does_not_compare(
    large_show: Show, tmp_path: Path
) -> None:
    repo = FileRepository(tmp_path)
    first = _one_spot_history(repo, large_show)
    clean = events_since(open_workspace(repo, SHOW_ID), ROOT_REVISION)
    _damaged(repo, first, UNEDITED_DOC)
    with pytest.raises(StorageError):
        open_workspace(repo, SHOW_ID).show_at(first)
    assert events_since(open_workspace(repo, SHOW_ID), ROOT_REVISION) == clean
