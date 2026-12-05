#!/usr/bin/env python3

"""
test_new_workspace_save.py --- tests that a save through a workspace other than the loading one
reads the documents the load decoded, and stores and refuses what the loading workspace would

Contains:
    test_regression_new_workspace_save_decodes_only_changed_documents(): counts the documents a
        save through a new workspace decodes on a reopened FileRepository, after the loading
        workspace is dropped, at three show sizes
    test_new_workspace_save_stores_and_refuses_as_the_loading_workspace(): checks that a save
        through a new workspace stores the same revisions and bytes, or fails with the same
        error, as one through the loading workspace, on canonical, non-canonical, layout-1 and
        older-format bases, current or stale
    test_regression_new_workspace_save_after_every_show_is_dropped_decodes_cold(): checks that
        a save with no live loaded show decodes the base itself, stores the same bytes and
        leaves no seeded document behind
    test_new_workspace_save_after_load_does_not_read_unchanged_documents_again(): checks that
        damage arriving between load_show and a new workspace's save_show is left to fsck and
        the next load, as it is for the loading workspace
    test_a_miss_takes_only_live_seeds_of_the_shared_cache(): checks that a cache reading through
        a shared one takes its live seeded documents, decodes the rest and writes nothing there
"""

import gc
import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from e8s.core.error_codes import ErrorCode
from e8s.core.errors import E8sError, StorageError
from e8s.core.ids import SetId
from e8s.show.changes import apply_change
from e8s.show.collab_models import PlacementOp
from e8s.show.decode_cache import DecodeCache
from e8s.show.documents import encode_show
from e8s.show.file_backend import OBJECT_DIR, FileBackend
from e8s.show.file_repository import FileRepository
from e8s.show.fsck import fsck
from e8s.show.integrity import LazyBlobs
from e8s.show.models import Show
from e8s.show.show_io import load_show, save_show
from e8s.show.workspace import open_workspace
from tests.fixtures.fsck_repos import show_path
from tests.fixtures.generators import seeded_show
from tests.fixtures.layout1 import layout1_documents, upgraded_copy
from tests.fixtures.legacy_v020 import V020_FIXTURE, v020_expected

AT = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
STEP = timedelta(minutes=1)
SHOW_ID = "new_workspace_save"
SEED = 11
SPOTS = 6
SETS = 8
# A whole-tree decode of the larger sizes reads about 40 and 250 documents.
SIZES = [(SPOTS, SETS), (40, 12), (SPOTS, 80)]
EDITED_SET = "7"
EDITED_DOC = f"/sets/{EDITED_SET}/drill.json"
UNCHANGED_DOC = "/sets/8/drill.json"
SHEET_DOC = "/show/sheet.json"
# Each changed document decodes twice: its base version, freed with the loaded show, for the
# canonical check of the base, and its new version for the commit check.
DECODES_PER_CHANGED = 2
# Besides the changed documents: the format check of show.json, which the repository keeps
# under its own key.
EXTRA_DECODES = 1
# show.json for the format check, and the edited set's set.json and its unchanged role
# documents, which the set's cache entry reads with the changed one; besides them, the base
# version of each changed document.
EXTRA_READS = 4
MOVED_BY_M = 1.5
COMPETING_TITLE = "Competing"
BASES = ("canonical", "noncanonical", "layout1", "older")
MODES = ("same", "new")
SAVED = "saved"
REFUSED = "refused"

type Outcome = tuple[object, ...]


def _one_spot_edit(show: Show) -> Show:
    """Moves the first placement of the last set to a place it never held."""
    edited_set = show.sets[-1]
    stored = edited_set.placements[0]
    moved = PlacementOp(
        set_id=SetId(edited_set.id), placement=stored.replace(x=stored.x + MOVED_BY_M)
    )
    return apply_change(show, [moved], force=True)


def _edited_set_seven(show: Show) -> Show:
    """Moves the first spot of EDITED_SET, so the save changes EDITED_DOC alone."""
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


def _store_seeded(root: Path, spots: int = SPOTS, sets: int = SETS) -> str:
    ws = open_workspace(FileRepository(root), SHOW_ID)
    return save_show(ws, seeded_show(SEED, spots, sets), AT).id


def _store_documents(root: Path, docs: Mapping[str, bytes]) -> str:
    repo = FileRepository(root)
    return repo.transaction(SHOW_ID, dict(docs), expected_revision="", at=AT).id


def _noncanonical_documents() -> dict[str, bytes]:
    docs = encode_show(seeded_show(SEED, SPOTS, SETS))
    docs[SHEET_DOC] = json.dumps(json.loads(docs[SHEET_DOC]), indent=4).encode()
    return docs


def _stored_base(kind: str, root: Path) -> tuple[Path, str]:
    """Writes a base of one kind under `root` and returns the repository root and show ID."""
    if kind == "older":
        return upgraded_copy(V020_FIXTURE / "repo", root), str(v020_expected()["show_id"])
    repo_root = root / "repo"
    if kind == "canonical":
        _store_seeded(repo_root)
    elif kind == "noncanonical":
        _store_documents(repo_root, _noncanonical_documents())
    else:
        _store_documents(repo_root, layout1_documents(seeded_show(SEED, SPOTS, SETS)))
    return repo_root, SHOW_ID


def _compete(repo: FileRepository, show_id: str) -> None:
    """Lands a save of another writer at the head."""
    ws = open_workspace(repo, show_id)
    save_show(ws, load_show(ws).replace(title=COMPETING_TITLE), AT + STEP)


def _refusal(error: E8sError) -> Outcome:
    return type(error), error.code, error.message, error.hint, error.context


def _stored_outcome(repo: FileRepository, show_id: str) -> Outcome:
    """Returns every revision's ID and changed paths, and the head's stored bytes."""
    log = tuple((r.id, r.parent, r.changed) for r in repo.revisions(show_id))
    head = repo.documents(show_id, repo.head(show_id))
    return log, tuple(sorted(head.items()))


def _save_outcome(kind: str, root: Path, *, mode: str, is_stale: bool) -> Outcome:
    """Loads a base, edits one spot and saves through the loading or a new workspace."""
    repo_root, show_id = _stored_base(kind, root)
    repo = FileRepository(repo_root)
    loading = open_workspace(repo, show_id)
    loaded = load_show(loading)
    edited = _one_spot_edit(loaded)
    if is_stale:
        _compete(repo, show_id)
    saving = loading
    if mode == "new":
        del loaded, loading, saving
        gc.collect()
        saving = open_workspace(repo, show_id)
    try:
        save_show(saving, edited, AT + 2 * STEP)
    except E8sError as error:
        return REFUSED, _refusal(error), _stored_outcome(repo, show_id)
    return SAVED, _stored_outcome(repo, show_id)


@pytest.mark.parametrize(("spots", "sets"), SIZES)
def test_regression_new_workspace_save_decodes_only_changed_documents(
    spots: int, sets: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _store_seeded(tmp_path, spots, sets)
    reopened = FileRepository(tmp_path)
    loading = open_workspace(reopened, SHOW_ID)
    loaded = load_show(loading)
    edited = _edited_set_seven(loaded)
    del loaded, loading
    gc.collect()
    saving = open_workspace(reopened, SHOW_ID)
    before = reopened._decode_cache.misses
    with _blob_reads(monkeypatch) as reads:
        saved = save_show(saving, edited, AT + STEP)
    decoded = reopened._decode_cache.misses - before + saving._decode_cache.misses
    assert saved.changed == (EDITED_DOC,)
    assert decoded <= DECODES_PER_CHANGED * len(saved.changed) + EXTRA_DECODES
    assert len(set(reads)) <= len(saved.changed) + EXTRA_READS


@pytest.mark.parametrize("is_stale", [False, True], ids=["current", "stale"])
@pytest.mark.parametrize("kind", BASES)
def test_new_workspace_save_stores_and_refuses_as_the_loading_workspace(
    kind: str, is_stale: bool, tmp_path: Path
) -> None:
    same, new = (
        _save_outcome(kind, tmp_path / mode, mode=mode, is_stale=is_stale) for mode in MODES
    )
    assert new == same
    assert same[0] == (REFUSED if is_stale else SAVED)


def test_regression_new_workspace_save_after_every_show_is_dropped_decodes_cold(
    tmp_path: Path,
) -> None:
    reference_root, _ = _stored_base("canonical", tmp_path / "reference")
    reference = open_workspace(FileRepository(reference_root), SHOW_ID)
    save_show(reference, _one_spot_edit(load_show(reference)), AT + STEP)
    repo_root, _ = _stored_base("canonical", tmp_path / "dropped")
    repo = FileRepository(repo_root)
    cache = repo._decode_cache
    loading = open_workspace(repo, SHOW_ID)
    loaded = load_show(loading)
    rebuilt = Show.from_json(_one_spot_edit(loaded).to_json())
    del loaded, loading
    gc.collect()
    assert cache.seeded_nbytes == 0
    saving = open_workspace(repo, SHOW_ID)
    saved = save_show(saving, rebuilt, AT + STEP)
    assert saving._decode_cache.misses > DECODES_PER_CHANGED * len(saved.changed) + EXTRA_DECODES
    assert _stored_outcome(repo, SHOW_ID) == _stored_outcome(
        FileRepository(reference_root), SHOW_ID
    )
    del saving, rebuilt
    gc.collect()
    assert cache.seeded_nbytes == 0


def _damage(root: Path, repo: FileRepository, revision: str, path: str) -> None:
    """Overwrites the stored blob of one document with bytes that do not hash to its digest."""
    stored = repo.documents(SHOW_ID, revision)
    assert isinstance(stored, LazyBlobs)
    damaged = show_path(root, SHOW_ID) / OBJECT_DIR / stored.digests[path]
    damaged.chmod(0o600)
    damaged.write_bytes(b"{}")


def test_new_workspace_save_after_load_does_not_read_unchanged_documents_again(
    tmp_path: Path,
) -> None:
    head = _store_seeded(tmp_path)
    repo = FileRepository(tmp_path)
    loading = open_workspace(repo, SHOW_ID)
    edited = _edited_set_seven(load_show(loading))
    del loading
    gc.collect()
    _damage(tmp_path, repo, head, UNCHANGED_DOC)
    saved = save_show(open_workspace(repo, SHOW_ID), edited, AT + STEP)
    assert saved.changed == (EDITED_DOC,)
    assert not fsck(tmp_path, at=AT + 2 * STEP).ok
    with pytest.raises(StorageError) as caught:
        load_show(open_workspace(FileRepository(tmp_path), SHOW_ID))
    assert caught.value.code == ErrorCode.CORRUPT


class _Document:
    """Stands for a decoded model: an object weak references can hold."""


def test_a_miss_takes_only_live_seeds_of_the_shared_cache() -> None:
    shared = DecodeCache()
    seeded, freed = _Document(), _Document()
    shared.seed([("/seeded", "d1", seeded, 300), ("/freed", "d2", freed, 300)])
    own = shared.get_or_decode("/own", "d3", _Document)
    del freed
    gc.collect()
    reader = DecodeCache(max_bytes=None, shared=shared)
    assert reader.get_or_decode("/seeded", "d1", _Document) is seeded
    assert reader.weight_of("/seeded", "d1") == 300
    assert reader.misses == 0
    assert reader.get_or_decode("/own", "d3", _Document) is not own
    assert reader.get_or_decode("/freed", "d2", _Document) is not None
    assert reader.misses == 2
    assert reader.get_or_decode("/new", "d4", _Document) is not None
    assert shared.seeded("/new", "d4") is None
    assert shared.weight_of("/new", "d4") is None
    assert (shared.misses, len(shared)) == (1, 2)
