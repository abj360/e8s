#!/usr/bin/env python3

"""
test_reopened_save.py --- tests that the first save after reopening a repository decodes only
what it changed, and refuses what a cold commit check refuses

Contains:
    test_regression_first_save_after_reopening_decodes_only_changed_documents(): counts the
        documents the commit check decodes and the blobs it reads on a new FileRepository after
        load_show and a one-spot edit, at two show sizes
    test_seeded_commit_check_refuses_what_a_cold_one_refuses(): checks that a commit writing an
        invalid or misplaced document fails with the same error seeded by load_show, with the
        default byte budget or one too small for any document, as cold
    test_seeded_commit_check_refuses_a_missing_blob_as_a_cold_one_does(): checks that a tree
        naming a blob neither sent nor stored fails the same way, seeded or cold
    test_seeded_commit_refuses_a_misnamed_blob_as_a_cold_one_does(): checks that bytes sent
        under a digest they do not hash to fail the same way, seeded or cold
    test_load_after_reopening_refuses_a_damaged_unchanged_document(): checks that damage stored
        before load_show stops the load
    test_commit_without_a_load_still_reads_unchanged_documents(): checks that a commit on a cold
        repository still reads every show document and refuses a damaged one
    test_save_after_load_does_not_read_unchanged_documents_again(): checks that damage arriving
        between load_show and save_show is left to fsck and the next load
"""

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from e8s.core.error_codes import ErrorCode
from e8s.core.errors import E8sError, StorageError
from e8s.core.ids import SetId
from e8s.show import backend, document_repository
from e8s.show.changes import apply_change
from e8s.show.collab_models import PlacementOp
from e8s.show.decode_cache import DECODE_CACHE_BYTES, DecodeCache
from e8s.show.file_backend import OBJECT_DIR, FileBackend
from e8s.show.file_repository import FileRepository
from e8s.show.files import show_changes
from e8s.show.fsck import fsck
from e8s.show.integrity import LazyBlobs, blob_digest
from e8s.show.models import Show
from e8s.show.show_io import load_show, save_show
from e8s.show.tree_parts import TreeParts
from e8s.show.workspace import open_workspace
from tests.fixtures.fsck_repos import show_path
from tests.fixtures.generators import seeded_show

AT = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
STEP = timedelta(minutes=1)
SHOW_ID = "reopened_save"
SEED = 11
SPOTS = 6
SIZES = (20, 80)
SETS = SIZES[0]
EDITED_SET = "7"
EDITED_DOC = f"/sets/{EDITED_SET}/drill.json"
SET_DOC = f"/sets/{EDITED_SET}/set.json"
UNCHANGED_DOC = "/sets/8/drill.json"
SHEET_DOC = "/show/sheet.json"
CAST_DOC = "/cast/cast.json"
TIMELINE_DOC = "/time/timeline.json"
# Besides the changed documents: the format check of show.json, which the repository keeps
# under its own key.
EXTRA_DECODES = 1
# show.json for the format check, and the edited set's set.json and its unchanged role
# documents, which the set's cache entry reads with the changed one. Changed documents are sent
# with the commit, never read.
EXTRA_READS = 4
MISSING_DIGEST = "f" * 64
# Holds none of the documents a commit check decodes itself; seeded ones stay while their show
# is alive.
TINY_BUDGET = 1024
UNCAST_SPOT = "Z9"

type Change = Callable[[dict[str, bytes]], dict[str, bytes]]


def _one_spot_edit(show: Show) -> Show:
    """Moves the first spot of EDITED_SET to a place it never held."""
    spot = show.cast.ids()[0]
    stored = next(p for p in show.set(EDITED_SET).placements if p.entity == spot)
    moved = PlacementOp(set_id=SetId(EDITED_SET), placement=stored.replace(x=-42.0))
    return apply_change(show, [moved], force=True)


@contextmanager
def _blob_reads(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Records each blob digest a FileBackend reads."""
    digests: list[str] = []
    blob = FileBackend.blob

    def counting_blob(self: FileBackend, show_id: str, digest: str) -> bytes:
        digests.append(digest)
        return blob(self, show_id, digest)

    with monkeypatch.context() as patched:
        patched.setattr(FileBackend, "blob", counting_blob)
        yield digests


def _stored(root: Path, sets: int = SETS) -> str:
    """Saves the seeded show into a file repository at `root` and returns the head."""
    ws = open_workspace(FileRepository(root), SHOW_ID)
    return save_show(ws, seeded_show(SEED, SPOTS, sets), AT).id


def _seeded(root: Path, budget: int = DECODE_CACHE_BYTES) -> tuple[FileRepository, Show]:
    """Opens a new repository on `root` and loads the head through it, seeding its caches.

    The seeded documents stay while the loaded show is alive, whatever the byte budget, so the
    caller keeps the returned show while it commits.
    """
    repo = FileRepository(root)
    repo._decode_cache = DecodeCache(max_bytes=budget)
    loaded = load_show(open_workspace(repo, SHOW_ID))
    assert len(repo._decode_cache) > SETS
    return repo, loaded


def _digests(repo: FileRepository, revision: str) -> dict[str, str]:
    stored = repo.documents(SHOW_ID, revision)
    assert isinstance(stored, LazyBlobs)
    return dict(stored.digests)


def _changes(show: Show, repo: FileRepository, revision: str) -> dict[str, bytes]:
    """Encodes the writes storing `show` over a revision; the edits here delete nothing."""
    stored = repo.documents(SHOW_ID, revision)
    changes = show_changes(show, stored, base=TreeParts(stored))
    return {path: raw for path, raw in changes.items() if raw is not None}


def _refusal(attempt: Callable[[], object]) -> tuple[object, ...]:
    """Runs an attempt that must fail and returns what its error says."""
    with pytest.raises(E8sError) as caught:
        attempt()
    error = caught.value
    return type(error), error.code, error.message, error.hint, error.context


def _edited_json(path: str, edit: Callable[[dict[str, object]], None]) -> Change:
    def change(docs: dict[str, bytes]) -> dict[str, bytes]:
        loaded = json.loads(docs[path])
        edit(loaded)
        return {path: json.dumps(loaded).encode()}

    return change


def _drop_last_spot(cast: dict[str, object]) -> None:
    spots = cast["spots"]
    assert isinstance(spots, list)
    spots.pop()


def _place_uncast_spot(drill: dict[str, object]) -> None:
    drill[UNCAST_SPOT] = drill[next(iter(drill))]


def _list_unstored_set(meta: dict[str, object]) -> None:
    order = meta["sets"]
    assert isinstance(order, list)
    order.append("99")


def _set_counts_text(set_doc: dict[str, object]) -> None:
    set_doc["counts"] = "many"


BAD_CHANGES: dict[str, Change] = {
    "garbled": lambda _: {EDITED_DOC: b"{not json"},
    "schema": _edited_json(SET_DOC, _set_counts_text),
    "wrong_kind": lambda docs: {SET_DOC: docs["/show/sheet.json"]},
    "cast_at_sheet": lambda docs: {SHEET_DOC: docs[CAST_DOC]},
    "sheet_at_cast": lambda docs: {CAST_DOC: docs[SHEET_DOC]},
    "timeline_at_sheet": lambda docs: {SHEET_DOC: docs[TIMELINE_DOC]},
    "set_at_forms": lambda docs: {f"/sets/{EDITED_SET}/forms.json": docs[SET_DOC]},
    "forms_of_another_set": lambda docs: {
        f"/sets/{EDITED_SET}/forms.json": docs["/sets/8/forms.json"]
    },
    "spot_not_in_cast": _edited_json(EDITED_DOC, _place_uncast_spot),
    "cast_drops_a_placed_spot": _edited_json(CAST_DOC, _drop_last_spot),
    "set_listed_without_folder": _edited_json("/show/show.json", _list_unstored_set),
}


@pytest.mark.parametrize("sets", SIZES)
def test_regression_first_save_after_reopening_decodes_only_changed_documents(
    sets: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored(tmp_path, sets)
    reopened = FileRepository(tmp_path)
    ws = open_workspace(reopened, SHOW_ID)
    edited = _one_spot_edit(load_show(ws))
    before = reopened._decode_cache.misses
    with _blob_reads(monkeypatch) as reads:
        saved = save_show(ws, edited, AT + STEP)
    assert saved.changed == (EDITED_DOC,)
    assert reopened._decode_cache.misses - before <= len(saved.changed) + EXTRA_DECODES
    assert len(set(reads)) <= EXTRA_READS


@pytest.mark.parametrize("budget", [DECODE_CACHE_BYTES, TINY_BUDGET], ids=["default", "tiny"])
@pytest.mark.parametrize("case", sorted(BAD_CHANGES))
def test_seeded_commit_check_refuses_what_a_cold_one_refuses(
    case: str, budget: int, tmp_path: Path
) -> None:
    head = _stored(tmp_path)
    cold = FileRepository(tmp_path)
    changes = BAD_CHANGES[case](dict(cold.documents(SHOW_ID, head)))

    def attempt(repo: FileRepository) -> Callable[[], object]:
        return lambda: repo.transaction(SHOW_ID, changes, expected_revision=head, at=AT + STEP)

    seeded, _loaded = _seeded(tmp_path, budget)
    assert _refusal(attempt(seeded)) == _refusal(attempt(cold))
    assert cold.head(SHOW_ID) == head


def test_seeded_commit_check_refuses_a_missing_blob_as_a_cold_one_does(tmp_path: Path) -> None:
    head = _stored(tmp_path)
    cold = FileRepository(tmp_path)
    old = _digests(cold, head)
    new = old | {EDITED_DOC: MISSING_DIGEST}

    def attempt(repo: FileRepository) -> Callable[[], object]:
        return lambda: repo._require_valid_tree(SHOW_ID, old, new, {})

    seeded, _loaded = _seeded(tmp_path)
    refusal = _refusal(attempt(seeded))
    assert refusal == _refusal(attempt(cold))
    assert refusal[:2] == (StorageError, ErrorCode.CORRUPT)


def test_seeded_commit_refuses_a_misnamed_blob_as_a_cold_one_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head = _stored(tmp_path)
    cold = FileRepository(tmp_path)
    moved = _one_spot_edit(cold.get_show(SHOW_ID, head))
    raw = _changes(moved, cold, head)
    misnamed = blob_digest(b"another document")
    digest = backend.digest
    monkeypatch.setattr(
        document_repository, "digest", lambda d: misnamed if d == raw[EDITED_DOC] else digest(d)
    )

    def attempt(repo: FileRepository) -> Callable[[], object]:
        changes = {EDITED_DOC: raw[EDITED_DOC]}
        return lambda: repo.transaction(SHOW_ID, changes, expected_revision=head, at=AT + STEP)

    seeded, _loaded = _seeded(tmp_path)
    refusal = _refusal(attempt(seeded))
    assert refusal == _refusal(attempt(cold))
    assert refusal[:2] == (StorageError, ErrorCode.CORRUPT)


def _damage(root: Path, repo: FileRepository, revision: str, path: str) -> None:
    """Overwrites the stored blob of one document with bytes that do not hash to its digest."""
    damaged = show_path(root, SHOW_ID) / OBJECT_DIR / _digests(repo, revision)[path]
    damaged.chmod(0o600)
    damaged.write_bytes(b"{}")


def test_load_after_reopening_refuses_a_damaged_unchanged_document(tmp_path: Path) -> None:
    head = _stored(tmp_path)
    _damage(tmp_path, FileRepository(tmp_path), head, UNCHANGED_DOC)
    with pytest.raises(StorageError) as caught:
        load_show(open_workspace(FileRepository(tmp_path), SHOW_ID))
    assert caught.value.code == ErrorCode.CORRUPT


def test_commit_without_a_load_still_reads_unchanged_documents(tmp_path: Path) -> None:
    head = _stored(tmp_path)
    repo = FileRepository(tmp_path)
    edited = _changes(_one_spot_edit(repo.get_show(SHOW_ID, head)), repo, head)
    _damage(tmp_path, repo, head, UNCHANGED_DOC)
    with pytest.raises(StorageError) as caught:
        FileRepository(tmp_path).transaction(SHOW_ID, edited, expected_revision=head, at=AT + STEP)
    assert caught.value.code == ErrorCode.CORRUPT


def test_save_after_load_does_not_read_unchanged_documents_again(tmp_path: Path) -> None:
    head = _stored(tmp_path)
    repo = FileRepository(tmp_path)
    ws = open_workspace(repo, SHOW_ID)
    edited = _one_spot_edit(load_show(ws))
    _damage(tmp_path, repo, head, UNCHANGED_DOC)
    saved = save_show(ws, edited, AT + STEP)
    assert saved.changed == (EDITED_DOC,)
    assert not fsck(tmp_path, at=AT + 2 * STEP).ok
    with pytest.raises(StorageError) as caught:
        load_show(open_workspace(FileRepository(tmp_path), SHOW_ID))
    assert caught.value.code == ErrorCode.CORRUPT
