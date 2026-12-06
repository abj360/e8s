#!/usr/bin/env python3

"""
test_workspace.py --- tests a workspace's reads, writes and normalizing rewrite over stored trees

Contains:
    test_tree_at_reads_a_revision_once: lists a revision's documents once while two revisions are
        read in turn
    test_workspace_total_bytes_cap: keeps cached blob bytes under the cap, never storing a blob
        larger than it
    test_regression_write_with_an_older_expected_revision_normalizes_that_revision: stages a write
        on the show at the expected revision, not the one the workspace was opened at
    test_get_script_on_a_v1_head_migrates_once: assembles a v1 tree's migrated show
        once across reads and a write
    test_layout1_tree_decodes_once_across_reads: assembles a layout-1 tree's show once across reads
    test_regression_malformed_canvas_file_does_not_stop_a_v1_show_loading: loads the show of a v1
        tree whose canvas selection file is not JSON
    test_regression_v1_workspace_reads_a_file_at_a_renamed_set_folder: reads `/sets/con_/set.py`
        of a v1 tree whose stored folder is `/sets/con/`
    test_canonical_revisions_are_bounded: remembers at most the cap of canonical revisions
    test_regression_unlisted_layout1_set_document_does_not_keep_needs_rewrite_true: leaves
        no rewrite pending after one write, and keeps the unlisted set.json as it was
    test_regression_new_workspace_save_after_mismatched_counts_adds_no_normalizing_revision:
        saves a show whose paths carry other counts than their destination set, then a one-spot
        edit through a new workspace, which lands as one revision
    test_regression_save_after_reload_of_mismatched_counts_lists_only_its_edit: saves such a
        show, reloads it in the same workspace and checks the next save lists only its edit
"""

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest

from e8s.choreo.path_models import PathRow
from e8s.core.ids import SpotId
from e8s.core.util import content_hash
from e8s.examples import two_set_show, with_rows
from e8s.show import document_reading
from e8s.show import workspace as workspace_module
from e8s.show.document_paths import set_doc
from e8s.show.documents import SHOW_DOC, dump_json, needs_rewrite
from e8s.show.history_models import Revision
from e8s.show.integrity import blob_digest
from e8s.show.manage import add_set
from e8s.show.memory_backend import InMemoryRepository
from e8s.show.migrate import without_header
from e8s.show.models import Show
from e8s.show.show_io import load_show, save_show
from e8s.show.workspace import open_workspace
from tests.fixtures.layout1 import layout1_documents

SHOW_ID = "show_1"
AT = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)
STRAY_KEY = "9"
STEP = timedelta(seconds=1)
LEGACY_SET = "con"
MIGRATED_SET = "con_"
LEGACY_SCRIPT = b"# legacy\n"
SMALL_BLOB_CAP = 1_000
MISMATCHED_COUNTS = 12.0
MOVED_BY_M = 1.5
BLOB_SIZE = 600


def _stored_repo(docs: dict[str, bytes]) -> InMemoryRepository:
    """Stores documents as an older release did, through the backend, so no commit check runs."""
    repo = InMemoryRepository()
    tree = {path: blob_digest(raw) for path, raw in docs.items()}
    revision = Revision(id=content_hash(tree), parent="", at=AT, changed=tuple(sorted(docs)))
    repo.backend.commit(SHOW_ID, revision, tree, {blob_digest(raw): raw for raw in docs.values()})
    return repo


def test_regression_unlisted_layout1_set_document_does_not_keep_needs_rewrite_true() -> None:
    docs = layout1_documents(two_set_show())
    docs[set_doc(STRAY_KEY)] = docs[set_doc("1")]
    repo = _stored_repo(docs)
    assert needs_rewrite(repo.documents(SHOW_ID))
    open_workspace(repo, SHOW_ID).write("/sets/1/set.py", "# edit\n", at=AT)
    head = repo.documents(SHOW_ID)
    assert not needs_rewrite(head)
    assert head[set_doc(STRAY_KEY)] == docs[set_doc(STRAY_KEY)]


def _v1_docs() -> dict[str, bytes]:
    """Stores the example show as v0.2 did, its first set in the reserved-name folder `con`."""
    docs = layout1_documents(two_set_show())
    meta = without_header(json.loads(docs[SHOW_DOC]))
    meta["sets"] = [LEGACY_SET, "2"]
    docs[SHOW_DOC] = dump_json(meta)
    body = json.loads(docs.pop(set_doc("1")))
    docs[set_doc(LEGACY_SET)] = dump_json({**body, "id": LEGACY_SET})
    docs[f"/sets/{LEGACY_SET}/set.py"] = LEGACY_SCRIPT
    return docs


def _history(count: int) -> InMemoryRepository:
    repo = InMemoryRepository()
    save_show(open_workspace(repo, SHOW_ID), two_set_show(), AT)
    for n in range(1, count):
        ws = open_workspace(repo, SHOW_ID)
        ws.write("/sets/1/set.py", f"# {n}\n", at=AT + STEP * n)
    return repo


def _counting(monkeypatch: pytest.MonkeyPatch, target: object, name: str) -> Callable[[], int]:
    calls: list[tuple[object, ...]] = []
    original = getattr(target, name)

    def counted(*args: object, **kwargs: object) -> object:
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(target, name, counted)
    return lambda: len(calls)


def test_tree_at_reads_a_revision_once(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _history(3)
    first, second, _ = (r.id for r in repo.revisions(SHOW_ID))
    reads = _counting(monkeypatch, repo, "documents")
    ws = open_workspace(repo, SHOW_ID)
    before = reads()
    for revision in (first, second, first, second, first):
        ws.tree_at(revision)
    assert reads() - before == 2


def test_workspace_total_bytes_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(workspace_module, "WORKSPACE_BLOB_BYTES", SMALL_BLOB_CAP)
    repo = InMemoryRepository()
    files = {f"/renders/{name}.bin": name.encode() * BLOB_SIZE for name in "ab"}
    files["/renders/huge.bin"] = b"h" * (SMALL_BLOB_CAP + 1)
    repo.transaction(SHOW_ID, files, expected_revision="", at=AT)
    reads = _counting(monkeypatch, repo.backend, "blob")
    ws = open_workspace(repo, SHOW_ID)
    ws.read("/renders/a.bin")
    ws.read("/renders/a.bin")
    assert reads() == 1
    ws.read("/renders/b.bin")
    ws.read("/renders/a.bin")
    assert reads() == 3
    ws.read("/renders/huge.bin")
    ws.read("/renders/huge.bin")
    assert reads() == 5
    ws.read("/renders/a.bin")
    assert reads() == 5


def test_regression_write_with_an_older_expected_revision_normalizes_that_revision() -> None:
    repo = _stored_repo(_v1_docs())
    stale = open_workspace(repo, SHOW_ID)
    other = open_workspace(repo, SHOW_ID)
    grown = add_set(load_show(other), "3", 4.0)
    head = save_show(other, grown, AT + STEP).id
    stale.write("/sets/3/set.py", "# third\n", expected_revision=head, at=AT + 2 * STEP)
    tree = repo.documents(SHOW_ID)
    assert tree["/sets/3/set.py"] == b"# third\n"
    assert not needs_rewrite(tree)


def test_get_script_on_a_v1_head_migrates_once(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _stored_repo(_v1_docs())
    migrations = _counting(monkeypatch, document_reading, "_migrated_show")
    ws = open_workspace(repo, SHOW_ID)
    for _ in range(3):
        assert ws.read(f"/sets/{MIGRATED_SET}/set.py") == LEGACY_SCRIPT.decode()
    ws.write(f"/sets/{MIGRATED_SET}/set.py", "# edited\n", at=AT)
    assert migrations() == 1


def test_layout1_tree_decodes_once_across_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _stored_repo(layout1_documents(two_set_show()))
    assemblies = _counting(monkeypatch, document_reading, "_assemble")
    ws = open_workspace(repo, SHOW_ID)
    for _ in range(3):
        ws.read("/sets/1/placements.csv")
        ws.ls("/sets/")
    assert assemblies() == 1


def test_regression_malformed_canvas_file_does_not_stop_a_v1_show_loading() -> None:
    docs = _v1_docs() | {"/canvas/selection.json": b"{not json"}
    ws = open_workspace(_stored_repo(docs), SHOW_ID)
    show = load_show(ws)
    assert show.set_ids() == [MIGRATED_SET, "2"]
    assert ws.show_at(ws.revision) is not None


def test_regression_v1_workspace_reads_a_file_at_a_renamed_set_folder() -> None:
    ws = open_workspace(_stored_repo(_v1_docs()), SHOW_ID)
    assert f"{MIGRATED_SET}/" in ws.ls("/sets/")
    assert ws.read(f"/sets/{MIGRATED_SET}/set.py") == LEGACY_SCRIPT.decode()
    assert ws.ls(f"/sets/{MIGRATED_SET}/").count("set.py") == 1


def test_canonical_revisions_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    cap = 2
    monkeypatch.setattr(workspace_module, "WORKSPACE_CANONICAL_REVISIONS", cap)
    repo = _history(1)
    ws = open_workspace(repo, SHOW_ID)
    for n in range(cap + 3):
        ws.write("/sets/1/set.py", f"# {n}\n", at=AT + STEP * (n + 1))
    assert len(ws._canonical_revisions) <= cap


def _mismatched_counts_show() -> Show:
    """Returns a show whose stored paths into set 2 carry other counts than set 2 has."""
    show = with_rows({"T1": PathRow(entity=SpotId("T1"), start=2.0)})
    second = show.set("2").replace(counts=MISMATCHED_COUNTS)
    return show.replace(sets=(show.sets[0], second))


def _one_spot_moved(show: Show) -> Show:
    first = show.sets[0]
    moved = first.placements[0].replace(x=first.placements[0].x + MOVED_BY_M)
    return show.replace(
        sets=(first.replace(placements=(moved, *first.placements[1:])), *show.sets[1:])
    )


def test_regression_new_workspace_save_after_mismatched_counts_adds_no_normalizing_revision() -> (
    None
):
    repo = InMemoryRepository()
    saved = save_show(open_workspace(repo, SHOW_ID), _mismatched_counts_show(), AT)
    assert [r.id for r in repo.revisions(SHOW_ID)] == [saved.id]
    other = open_workspace(repo, SHOW_ID)
    edited = save_show(other, _one_spot_moved(load_show(other)), AT + STEP)
    assert edited.parent == saved.id
    assert len(repo.revisions(SHOW_ID)) == 2


def test_regression_save_after_reload_of_mismatched_counts_lists_only_its_edit() -> None:
    repo = InMemoryRepository()
    ws = open_workspace(repo, SHOW_ID)
    saved = save_show(ws, _mismatched_counts_show(), AT)
    edited = save_show(ws, _one_spot_moved(load_show(ws)), AT + STEP)
    assert edited.parent == saved.id
    assert edited.changed
    assert [path for path in edited.changed if not path.startswith("/sets/1/")] == []
