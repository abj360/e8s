#!/usr/bin/env python3

"""
test_rename_race.py --- tests a commit racing a writer held between its temp write and its rename

Without hard links a writer fills and flushes a temp file beside each name, then renames it into
place. These tests hold one writer just before one such rename and run a second commit to its
end meanwhile: the second commit finds the name free, never a partial file, so it lands without
a single reread pause, and the held writer then gets a ConflictError naming it.

Contains:
    test_writer_held_before_its_rename_never_shows_a_partial_file: lands the second commit at
        once, for a held layout file, manifest, blob, record or slot, and conflicts the writer
"""

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pytest

from e8s.core.errors import ConflictError, E8sError
from e8s.show import exclusive_rename
from e8s.show.backend import digest
from e8s.show.document_repository import revision_id
from e8s.show.file_backend import FileBackend
from e8s.show.fsck import fsck
from e8s.show.history_models import Revision
from e8s.show.storage import ROOT_REVISION
from tests.fixtures.no_hard_links import refuse_hard_links

AT = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
SHOW_ID = "renamed"
SHARED = b"shared"
SEED = b"seed"
WRITER_PATH = "/renders/writer.txt"
OTHER_PATH = "/renders/other.txt"
SEED_PATH = "/renders/seed.txt"
EVENT_TIMEOUT_S = 60.0


@dataclass(frozen=True)
class _Case:
    """Names the file the held writer has not renamed into place yet, and the commits around it.

    Attributes:
        is_held_on: Tells whether a name the writer renames to is the one it is held before.
        is_first_commit: Whether both commits land on an empty show, not on a seeded revision.
        is_same_revision: Whether the second commit is the writer's own revision.
    """

    is_held_on: Callable[[Path], bool]
    is_first_commit: bool = False
    is_same_revision: bool = False


CASES = {
    "layout": _Case(lambda path: path.name == "layout.json", is_first_commit=True),
    "manifest": _Case(lambda path: path.name == "show.json", is_first_commit=True),
    "blob": _Case(lambda path: path.name == digest(SHARED)),
    "record": _Case(lambda path: path.parent.name == "records", is_same_revision=True),
    "slot": _Case(lambda path: path.parent.name == "log"),
}


@dataclass
class _HeldWriter:
    """Holds one writer just before it renames its temp file into place.

    Attributes:
        held: Set once the writer has written and flushed its temp file and stopped.
        release: Lets the writer rename it.
        target: The name the writer is held before.
        outcome: The writer's commit result: True when it landed, else the error it raised.
    """

    held: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)
    target: list[Path] = field(default_factory=list)
    outcome: list[bool | E8sError] = field(default_factory=list)


def _change(parent: str, path: str) -> tuple[Revision, dict[str, str], dict[str, bytes]]:
    tree = {path: digest(SHARED)}
    if parent != ROOT_REVISION:
        tree[SEED_PATH] = digest(SEED)
    changed = {path: digest(SHARED)}
    revision = Revision(id=revision_id(parent, AT, changed), parent=parent, at=AT, changed=(path,))
    return revision, tree, {digest(SHARED): SHARED}


def _seeded(root: Path, case: _Case) -> str:
    if case.is_first_commit:
        return ROOT_REVISION
    tree = {SEED_PATH: digest(SEED)}
    seed = Revision(id=revision_id("", AT, tree), parent="", at=AT, changed=(SEED_PATH,))
    FileBackend(root).commit(SHOW_ID, seed, tree, {digest(SEED): SEED})
    return seed.id


def _commit(root: Path, change: tuple[Revision, dict[str, str], dict[str, bytes]]) -> bool:
    FileBackend(root).commit(SHOW_ID, *change)
    return True


def _hold(monkeypatch: pytest.MonkeyPatch, case: _Case, writer: threading.Thread) -> _HeldWriter:
    """Holds `writer` before it renames the case's file, its temp file already whole."""
    held = _HeldWriter()
    real_rename = exclusive_rename.rename_new

    def rename_new(source: Path, target: Path) -> bool | None:
        is_held = threading.current_thread() is writer and case.is_held_on(target)
        if is_held and not held.held.is_set():
            held.target.append(target)
            held.held.set()
            held.release.wait(EVENT_TIMEOUT_S)
        return real_rename(source, target)

    monkeypatch.setattr(exclusive_rename, "rename_new", rename_new)
    return held


def _start_writer(
    monkeypatch: pytest.MonkeyPatch, root: Path, case: _Case, parent: str
) -> tuple[threading.Thread, _HeldWriter]:
    change = _change(parent, WRITER_PATH)

    def run() -> None:
        try:
            held.outcome.append(_commit(root, change))
        except E8sError as error:
            held.outcome.append(error)

    writer = threading.Thread(target=run, daemon=True)
    held = _hold(monkeypatch, case, writer)
    writer.start()
    assert held.held.wait(EVENT_TIMEOUT_S)
    return writer, held


def _paused_reads(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Records every pause of the main thread: a reread of a file that looked partial."""
    pauses: list[float] = []
    real_sleep = time.sleep

    def sleep(seconds: float) -> None:
        if threading.current_thread() is threading.main_thread():
            pauses.append(seconds)
        real_sleep(seconds)

    monkeypatch.setattr(time, "sleep", sleep)
    return pauses


def _finish(writer: threading.Thread, held: _HeldWriter) -> bool | E8sError:
    held.release.set()
    writer.join(EVENT_TIMEOUT_S)
    assert not writer.is_alive()
    [outcome] = held.outcome
    return outcome


@pytest.mark.parametrize("kind", sorted(CASES))
def test_writer_held_before_its_rename_never_shows_a_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    case = CASES[kind]
    refuse_hard_links(monkeypatch)
    parent = _seeded(tmp_path, case)
    writer, held = _start_writer(monkeypatch, tmp_path, case, parent)
    pauses = _paused_reads(monkeypatch)
    try:
        assert not os.path.lexists(held.target[0])
        change = _change(parent, WRITER_PATH if case.is_same_revision else OTHER_PATH)
        second = _commit(tmp_path, change)
    finally:
        first = _finish(writer, held)
    assert second is True
    assert pauses == []
    log = FileBackend(tmp_path).log(SHOW_ID)
    assert log[-1] == change[0]
    assert len(log) == (1 if parent == ROOT_REVISION else 2)
    assert isinstance(first, ConflictError), first
    assert first.context["head"] == change[0].id
    report = fsck(tmp_path)
    assert report.findings == (), report.findings
