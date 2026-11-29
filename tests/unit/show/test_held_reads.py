#!/usr/bin/env python3

"""
test_held_reads.py --- tests reads of a stored file that Windows refuses to open for a moment

Right after a writer renames a file into place, Windows may refuse another process's open of it
with EACCES ("Permission denied", no winerror) for a moment. These tests run the read path as on
Windows, with `os.open` faked to refuse that way, and require the read to wait and succeed, to
fail closed after a bounded number of pauses, and to stay unchanged elsewhere.

Contains:
    test_open_refused_twice_on_windows_is_read_after_two_pauses: reads the file after the first
        two pauses of HELD_OPEN_PAUSES_S
    test_open_refused_throughout_on_windows_fails_closed_after_every_pause: raises the refusal
        after exactly one run of the pauses
    test_open_refused_elsewhere_is_not_retried: raises at once off Windows, and on Windows for a
        missing file
    test_regression_racer_reading_a_just_renamed_slot_ends_in_a_conflict: gives the second of two
        commits a ConflictError, not IO, when its first open of the winner's slot is refused
    test_storage_error_names_the_os_error: puts errno, winerror and both paths in the context
"""

import errno
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from e8s.core.errors import ConflictError, StorageError
from e8s.show import durable_reads
from e8s.show.backend import digest
from e8s.show.document_repository import revision_id
from e8s.show.durable_io import mapped_io
from e8s.show.durable_reads import HELD_OPEN_PAUSES_S, read_capped
from e8s.show.file_backend import SLOT_DIGITS, FileBackend
from e8s.show.history_models import Revision
from e8s.show.show_folders import show_folder
from tests.fixtures.no_hard_links import refuse_hard_links

AT = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
SHOW_ID = "held_reads"
DATA = b"stored bytes"
CAP = 1024
SHARING_VIOLATION = 32


class _SharingViolationError(PermissionError):
    winerror = SHARING_VIOLATION


def _refuse(_path: Path, reason: str) -> ValueError:
    return ValueError(reason)


def _refuse_opens(
    monkeypatch: pytest.MonkeyPatch, is_refused: Callable[[Path], bool], times: int
) -> list[Path]:
    """Refuses the first `times` opens of each path `is_refused` names with EACCES, no winerror."""
    refused: list[Path] = []
    real_open = os.open

    def open_held(path: str | os.PathLike[str], flags: int, *args: int, **options: int) -> int:
        target = Path(path)
        if is_refused(target) and refused.count(target) < times:
            refused.append(target)
            raise PermissionError(errno.EACCES, "Permission denied", str(target))
        return real_open(path, flags, *args, **options)

    monkeypatch.setattr(os, "open", open_held)
    return refused


def _pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    pauses: list[float] = []
    monkeypatch.setattr(time, "sleep", pauses.append)
    return pauses


def _as_windows(monkeypatch: pytest.MonkeyPatch, *, is_windows: bool = True) -> None:
    monkeypatch.setattr(durable_reads, "IS_WINDOWS", is_windows)


def _stored(tmp_path: Path) -> Path:
    path = tmp_path / "stored"
    path.write_bytes(DATA)
    return path


def test_open_refused_twice_on_windows_is_read_after_two_pauses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _stored(tmp_path)
    _as_windows(monkeypatch)
    refused = _refuse_opens(monkeypatch, lambda target: target == path, 2)
    pauses = _pauses(monkeypatch)
    assert read_capped(path, "file", CAP, _refuse) == DATA
    assert len(refused) == 2
    assert pauses == list(HELD_OPEN_PAUSES_S[:2])


def test_open_refused_throughout_on_windows_fails_closed_after_every_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _stored(tmp_path)
    _as_windows(monkeypatch)
    attempts = len(HELD_OPEN_PAUSES_S) + 1
    refused = _refuse_opens(monkeypatch, lambda target: target == path, 2 * attempts)
    pauses = _pauses(monkeypatch)
    with pytest.raises(PermissionError) as caught:
        read_capped(path, "file", CAP, _refuse)
    assert caught.value.errno == errno.EACCES
    assert len(refused) == attempts
    assert pauses == list(HELD_OPEN_PAUSES_S)
    with pytest.raises(StorageError) as mapped, mapped_io(SHOW_ID, path):
        read_capped(path, "file", CAP, _refuse)
    assert mapped.value.code == "IO"
    assert mapped.value.context["errno"] == errno.EACCES
    assert len(refused) == 2 * attempts


def test_open_refused_elsewhere_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _stored(tmp_path)
    _as_windows(monkeypatch, is_windows=False)
    refused = _refuse_opens(monkeypatch, lambda target: target == path, 1)
    pauses = _pauses(monkeypatch)
    with pytest.raises(PermissionError):
        read_capped(path, "file", CAP, _refuse)
    assert len(refused) == 1
    _as_windows(monkeypatch)
    real_open = os.open

    def vanished(target: str | os.PathLike[str], flags: int, *args: int, **options: int) -> int:
        if Path(target) == path:
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(target))
        return real_open(target, flags, *args, **options)

    monkeypatch.setattr(os, "open", vanished)
    with pytest.raises(ValueError, match="missing"):
        read_capped(path, "file", CAP, _refuse)
    assert pauses == []


def _change(parent: str, path: str) -> tuple[Revision, dict[str, str], dict[str, bytes]]:
    tree = {path: digest(DATA)}
    revision = Revision(id=revision_id(parent, AT, tree), parent=parent, at=AT, changed=(path,))
    return revision, tree, {digest(DATA): DATA}


def test_regression_racer_reading_a_just_renamed_slot_ends_in_a_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refuse_hard_links(monkeypatch)
    seed = _change("", "/renders/seed.txt")
    FileBackend(tmp_path).commit(SHOW_ID, *seed)
    winner = _change(seed[0].id, "/renders/a.txt")
    FileBackend(tmp_path).commit(SHOW_ID, *winner)
    _as_windows(monkeypatch)
    pauses = _pauses(monkeypatch)
    slot = tmp_path / "shows" / show_folder(SHOW_ID) / "log" / f"{2:0{SLOT_DIGITS}d}"
    refused = _refuse_opens(monkeypatch, lambda target: target == slot, 1)
    with pytest.raises(ConflictError) as lost:
        FileBackend(tmp_path).commit(SHOW_ID, *_change(seed[0].id, "/renders/b.txt"))
    assert lost.value.context["head"] == winner[0].id
    assert refused == [slot]
    assert pauses == [HELD_OPEN_PAUSES_S[0]]


def test_storage_error_names_the_os_error(tmp_path: Path) -> None:
    source, target = tmp_path / "a", tmp_path / "b"
    with pytest.raises(StorageError) as caught, mapped_io(SHOW_ID, tmp_path):
        raise _SharingViolationError(errno.EACCES, "in use", str(source), None, str(target))
    assert caught.value.code == "IO"
    context = caught.value.context
    assert set(context) == {"path", "other_path", "errno", "winerror", "show"}
    assert (context["errno"], context["winerror"], context["show"]) == (
        errno.EACCES,
        SHARING_VIOLATION,
        SHOW_ID,
    )
    assert str(context["path"]).endswith(source.name)
    assert str(context["other_path"]).endswith(target.name)
