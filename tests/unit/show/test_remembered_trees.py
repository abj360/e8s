#!/usr/bin/env python3

"""
test_remembered_trees.py --- tests that a file commit reuses the parent tree its backend just read

A commit checks that every blob its tree does not send is stored: blobs of the parent's tree
are reachable already, any other one is read and verified. The parent's digests come from the
tree the backend last read or landed for the show, and its record is read only otherwise.

Contains:
    test_regression_commit_after_reading_its_parent_reads_no_record: a commit right after the
        backend read the head and its tree reads no record; one that read only the head reads one
    test_commit_after_landing_its_parent_reads_the_record: a landing is not remembered, so a
        backend that read no tree reads the parent's record at its next commit
    test_blob_of_another_show_is_refused_after_reading_that_show: digests remembered for one
        show never let another show's commit name a blob it does not store
    test_blob_stored_by_no_revision_is_refused_after_a_tree_read: a tree naming a blob neither
        sent nor stored is refused after the parent tree was read
    test_remembered_trees_keep_the_shows_seen_last: the bound drops the show seen first
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from e8s.core.errors import StorageError
from e8s.show.backend import digest
from e8s.show.backend_checks import Record
from e8s.show.blob_checks import RememberedTrees
from e8s.show.document_repository import revision_id
from e8s.show.file_backend import FileBackend
from e8s.show.history_models import Revision

AT = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
STEP = timedelta(seconds=1)
SHOW_A = "show_a"
SHOW_B = "show_b"
FIRST = "/renders/first.txt"
SECOND = "/renders/second.txt"
MISSING = "0" * 64
SHOWS_KEPT = 2


def _landed(backend: FileBackend, show_id: str, data: bytes) -> Revision:
    """Lands a first revision storing one blob of `data` at FIRST."""
    tree = {FIRST: digest(data)}
    revision = Revision(id=revision_id("", AT, tree), parent="", at=AT, changed=(FIRST,))
    backend.commit(show_id, revision, tree, {digest(data): data})
    return revision


def _child(parent: Revision, tree: dict[str, str]) -> Revision:
    changed = tuple(sorted(tree))
    return Revision(
        id=revision_id(parent.id, AT + STEP, tree), parent=parent.id, at=AT + STEP, changed=changed
    )


def test_regression_commit_after_reading_its_parent_reads_no_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = {True: tmp_path / "read", False: tmp_path / "unread"}
    firsts = {
        is_read: _landed(FileBackend(root), SHOW_A, b"one") for is_read, root in roots.items()
    }
    record = FileBackend._record
    reads: list[str] = []

    def counted(backend: FileBackend, show_id: str, revision: str) -> Record:
        reads.append(revision)
        return record(backend, show_id, revision)

    monkeypatch.setattr(FileBackend, "_record", counted)
    for has_read_parent in (True, False):
        backend, first = FileBackend(roots[has_read_parent]), firsts[has_read_parent]
        assert backend.head(SHOW_A) == first.id
        tree = backend.tree(SHOW_A, first.id) if has_read_parent else {FIRST: digest(b"one")}
        reads.clear()
        data = f"two {has_read_parent}".encode()
        new_tree = {**tree, SECOND: digest(data)}
        revision = _child(first, new_tree)
        backend.commit(SHOW_A, revision, new_tree, {digest(data): data})
        assert reads.count(first.id) == (0 if has_read_parent else 1)
        assert backend.tree(SHOW_A, revision.id) == new_tree


def test_commit_after_landing_its_parent_reads_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FileBackend(tmp_path)
    first = _landed(backend, SHOW_A, b"one")
    record = FileBackend._record
    reads: list[str] = []

    def counted(backend: FileBackend, show_id: str, revision: str) -> Record:
        reads.append(revision)
        return record(backend, show_id, revision)

    monkeypatch.setattr(FileBackend, "_record", counted)
    tree = {FIRST: digest(b"one"), SECOND: digest(b"two")}
    backend.commit(SHOW_A, _child(first, tree), tree, {digest(b"two"): b"two"})
    assert reads.count(first.id) == 1


def test_blob_of_another_show_is_refused_after_reading_that_show(tmp_path: Path) -> None:
    backend = FileBackend(tmp_path)
    first_a = _landed(backend, SHOW_A, b"only in a")
    first_b = _landed(backend, SHOW_B, b"only in b")
    tree = {**backend.tree(SHOW_B, first_b.id), SECOND: backend.tree(SHOW_A, first_a.id)[FIRST]}
    with pytest.raises(StorageError) as refused:
        backend.commit(SHOW_B, _child(first_b, tree), tree, {})
    assert refused.value.code == "CORRUPT"


def test_blob_stored_by_no_revision_is_refused_after_a_tree_read(tmp_path: Path) -> None:
    backend = FileBackend(tmp_path)
    first = _landed(backend, SHOW_A, b"one")
    tree = {**backend.tree(SHOW_A, first.id), SECOND: MISSING}
    with pytest.raises(StorageError) as refused:
        backend.commit(SHOW_A, _child(first, tree), tree, {})
    assert refused.value.code == "CORRUPT"
    assert refused.value.context["digests"] == [MISSING]


def test_remembered_trees_keep_the_shows_seen_last() -> None:
    trees = RememberedTrees(max_shows=SHOWS_KEPT)
    for name in ("s1", "s2", "s3"):
        trees.remember(name, "r", {FIRST: name})

    def unread(revision: str) -> Record:
        raise LookupError(revision)

    assert set(trees.digests("s3", "r", unread)) == {"s3"}
    assert set(trees.digests("s2", "r", unread)) == {"s2"}
    with pytest.raises(LookupError):
        trees.digests("s1", "r", unread)
    with pytest.raises(LookupError):
        trees.digests("s3", "another", unread)
