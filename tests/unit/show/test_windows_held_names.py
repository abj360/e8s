#!/usr/bin/env python3

"""
test_windows_held_names.py --- tests racing commits where Windows refuses renames onto held files

Windows refuses a rename onto a file another process holds open with "access denied" rather than
"file exists", and a scanner holding a temp file makes its removal fail the same way. These tests
run the rename path as on Windows, with `os.rename` and `os.unlink` faked to fail that way, and
require a concurrent commit to end as a winner or a ConflictError, never IO.

Contains:
    test_regression_rename_onto_a_held_name_ends_in_a_conflict: lands the first commit and gives
        the second, whose layout file and slot renames are refused as access denied, a
        ConflictError
    test_temp_held_by_a_scanner_is_left_for_gc: lands or conflicts as usual and leaves the temp
        file, which fsck reports as stale and gc removes
    test_temp_removal_refused_for_another_reason_fails_closed: raises IO on a refusal that is not
        a Windows sharing error
"""

import errno
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from e8s.core.errors import ConflictError, StorageError
from e8s.show import durable_io
from e8s.show.backend import digest
from e8s.show.document_repository import revision_id
from e8s.show.durable_io import TEMP_PREFIX
from e8s.show.file_backend import FileBackend
from e8s.show.fsck import fsck
from e8s.show.gc import gc
from e8s.show.history_models import Revision
from e8s.show.layout import TEMP_DIR
from tests.fixtures.no_hard_links import refuse_hard_links

AT = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
SHOW_ID = "held"
SHARED = b"shared"
ACCESS_DENIED = 5
SHARING_VIOLATION = 32
LATER = datetime(2200, 1, 1, tzinfo=UTC)


class _AccessDeniedError(PermissionError):
    winerror = ACCESS_DENIED


class _SharingViolationError(PermissionError):
    winerror = SHARING_VIOLATION


def _change(parent: str, path: str) -> tuple[Revision, dict[str, str], dict[str, bytes]]:
    tree = {path: digest(SHARED)}
    revision = Revision(id=revision_id(parent, AT, tree), parent=parent, at=AT, changed=(path,))
    return revision, tree, {digest(SHARED): SHARED}


def _as_windows(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Renames as Windows does where another writer holds the target open: access denied."""
    refuse_hard_links(monkeypatch)
    monkeypatch.setattr(sys, "platform", "win32")
    refused: list[Path] = []
    real_rename = os.rename

    def rename(source: Path, target: Path) -> None:
        if os.path.lexists(target):
            refused.append(Path(target))
            raise _AccessDeniedError(errno.EACCES, "Access is denied", str(source))
        real_rename(source, target)

    monkeypatch.setattr(os, "rename", rename)
    return refused


def _hold_temps(monkeypatch: pytest.MonkeyPatch, root: Path, error: PermissionError) -> list[Path]:
    """Makes the removal of every temp file fail with `error`, as while a scanner holds it."""
    held: list[Path] = []
    real_remove = durable_io.remove_file

    def remove_file(path: Path) -> None:
        is_published_temp = path.parent != root / TEMP_DIR and path.name.startswith(TEMP_PREFIX)
        if is_published_temp and path.exists():
            held.append(path)
            raise error
        real_remove(path)

    monkeypatch.setattr(durable_io, "remove_file", remove_file)
    return held


def _first_lands_second_conflicts(root: Path) -> None:
    first = _change("", "/renders/a.txt")
    FileBackend(root).commit(SHOW_ID, *first)
    second = _change("", "/renders/b.txt")
    with pytest.raises(ConflictError) as lost:
        FileBackend(root).commit(SHOW_ID, *second)
    assert lost.value.context["head"] == first[0].id
    assert FileBackend(root).log(SHOW_ID) == [first[0]]


def test_regression_rename_onto_a_held_name_ends_in_a_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refused = _as_windows(monkeypatch)
    _first_lands_second_conflicts(tmp_path)
    assert {path.parent.name for path in refused} == {tmp_path.name, "log"}
    assert list(tmp_path.rglob(f"{TEMP_PREFIX}*")) == []
    assert fsck(tmp_path).findings == ()


def test_temp_held_by_a_scanner_is_left_for_gc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _as_windows(monkeypatch)
    held = _hold_temps(monkeypatch, tmp_path, _SharingViolationError(errno.EACCES, "in use"))
    _first_lands_second_conflicts(tmp_path)
    assert held
    assert all(path.exists() for path in held)
    report = fsck(tmp_path)
    assert report.ok, report.findings
    assert {item.code for item in report.findings} <= {"STALE_TEMP", "UNREACHABLE"}
    monkeypatch.undo()
    gc(tmp_path, at=LATER, confirm=True)
    assert not any(path.exists() for path in held)


def test_temp_removal_refused_for_another_reason_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _as_windows(monkeypatch)
    _hold_temps(monkeypatch, tmp_path, PermissionError(errno.EACCES, "Permission denied"))
    FileBackend(tmp_path).commit(SHOW_ID, *_change("", "/renders/a.txt"))
    with pytest.raises(StorageError) as caught:
        FileBackend(tmp_path).commit(SHOW_ID, *_change("", "/renders/b.txt"))
    assert caught.value.code == "IO"
