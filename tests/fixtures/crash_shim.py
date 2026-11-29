#!/usr/bin/env python3

"""
crash_shim.py --- stops a commit after any one of its write calls and models a power loss

Every folder, file, link, rename, flush, removal and move a layout-2 commit makes goes through
the write functions of `durable_io` and `exclusive_rename`. WriteShim wraps them, counts each
completed top-level call as one step, stops the commit after a chosen step, and can undo every
change no flush made durable, as a power loss would.

Contains:
    WRITE_FUNCTIONS: lists the write functions whose calls are the steps
    MOVES: names the calls that create a name and remove another
    NAME, FOLDER, CONTENT, REMOVED: name the kinds of change a power loss undoes
    Crash: stops a commit; a BaseException, so no library handler maps or swallows it
    Change: holds one change a write call made that a power loss can undo
    WriteShim: counts a commit's write calls, stops it after one and models a power loss
"""

import os
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest

from e8s.show import durable_io, exclusive_rename

# The write functions whose calls are the steps; a call one of them makes to another is part of
# the outer step. A call that raises changes nothing on disk, so it is no step.
WRITE_FUNCTIONS = (
    (durable_io, "make_folder"),
    (durable_io, "write_temp_pieces"),
    (durable_io, "link_new"),
    (durable_io, "link_file"),
    (durable_io, "open_new"),
    (durable_io, "write_new"),
    (durable_io, "flush_file"),
    (durable_io, "flush_directory"),
    (durable_io, "remove_file"),
    (durable_io, "freshen"),
    (durable_io, "move_new"),
    (exclusive_rename, "open_temp"),
    (exclusive_rename, "rename_new"),
)
# Calls that create a name and remove another: a power loss undoes both until both are flushed.
MOVES = frozenset({"move_new", "rename_new"})
NAME = "name"
FOLDER = "folder"
CONTENT = "content"
REMOVED = "removed"


class Crash(BaseException):
    """Stops a commit as a crash would; not an Exception, so no library handler catches it.

    Attributes:
        step: Number of the write call after which the commit stopped.
    """

    def __init__(self, step: int) -> None:
        super().__init__(f"stopped after write call {step}")
        self.step = step


@dataclass(frozen=True)
class Change:
    """Holds one change a write call made that a power loss undoes until it is flushed.

    Attributes:
        kind: NAME or FOLDER for a created entry, CONTENT for a new file's bytes, REMOVED for a
            removed file.
        path: The entry the change concerns; for CONTENT, the file's first name.
        data: Bytes of a removed file, which a power loss brings back.
        file: For CONTENT, the number the shim gave the file, which every name of it shares.
    """

    kind: str
    path: Path
    data: bytes = b""
    file: int = 0


def _as_path(value: object) -> Path:
    assert isinstance(value, Path), value
    return value


def _missing_folders(path: Path) -> list[Path]:
    """Returns the folders a make_folder call on `path` creates, outermost first."""
    missing: list[Path] = []
    while not os.path.lexists(path):
        missing.append(path)
        path = path.parent
    return missing[::-1]


def _saved_bytes(path: Path) -> bytes | None:
    """Returns the bytes of a regular file about to be removed, None when there is none."""
    if path.is_symlink() or not path.is_file():
        return None
    return path.read_bytes()


class WriteShim:
    """Counts the write calls of a commit, stops it after one of them and models a power loss.

    After the stop every write call raises Crash without running, as the process is gone; a
    descriptor the stopped call opened is closed, as the system closes a dead process's files.

    Attributes:
        stop_after: Number of the call after which the commit stops; None never stops it.
        calls: Write calls completed so far.
        has_crashed: Whether the commit was stopped.
    """

    def __init__(self, stop_after: int | None) -> None:
        self.stop_after = stop_after
        self.calls = 0
        self.has_crashed = False
        self._depth = 0
        self._changes: list[Change] = []
        self._durable: set[int] = set()
        self._files: dict[tuple[int, int], int] = {}
        self._names: dict[int, list[Path]] = {}
        self._nested_flushes: set[tuple[int, int]] = set()

    def install(self, patches: pytest.MonkeyPatch) -> None:
        """Replaces each write function with a counting wrapper."""
        for module, name in WRITE_FUNCTIONS:
            patches.setattr(module, name, self._wrapped(name, getattr(module, name)))

    def _wrapped(self, name: str, real: Callable[..., object]) -> Callable[..., object]:
        def wrapped(*args: object, **kwargs: object) -> object:
            if self.has_crashed:
                raise Crash(self.calls)
            if self._depth:
                if name == "flush_file" and isinstance(args[0], int):
                    self._nested_flushes.add(_inode(os.fstat(args[0])))
                return real(*args, **kwargs)
            self._depth += 1
            try:
                result = self._observed(name, real, args, kwargs)
            finally:
                self._depth -= 1
            self.calls += 1
            if self.calls != self.stop_after:
                return result
            self.has_crashed = True
            if name == "open_new" and isinstance(result, int):
                os.close(result)
            if name == "open_temp" and isinstance(result, tuple):
                os.close(result[0])
            raise Crash(self.calls)

        return wrapped

    def _observed(
        self,
        name: str,
        real: Callable[..., object],
        args: tuple[object, ...],
        kwargs: Mapping[str, object],
    ) -> object:
        """Runs one write call and records the changes a power loss could undo."""
        created = _missing_folders(_as_path(args[0])) if name == "make_folder" else []
        removed = (
            _saved_bytes(_as_path(args[0])) if name == "remove_file" or name in MOVES else None
        )
        self._nested_flushes.clear()
        result = real(*args, **kwargs)
        self._changes.extend(Change(FOLDER, folder) for folder in created)
        if name == "write_temp_pieces":
            temp = _as_path(result)
            self._changes.append(Change(NAME, temp))
            is_flushed = _inode(temp.lstat()) in self._nested_flushes
            self._new_file(temp, temp.lstat(), is_flushed=is_flushed)
        elif name in {"link_new", "link_file", *MOVES} and result is True:
            target = _as_path(args[1])
            self._changes.append(Change(NAME, target))
            self._names.setdefault(self._files.get(_inode(target.lstat()), 0), []).append(target)
        elif name == "open_new" and isinstance(result, int):
            target = _as_path(args[0])
            self._changes.append(Change(NAME, target))
            self._new_file(target, os.fstat(result), is_flushed=False)
        elif name == "open_temp" and isinstance(result, tuple):
            descriptor, temp = result
            self._changes.append(Change(NAME, _as_path(temp)))
            self._new_file(_as_path(temp), os.fstat(descriptor), is_flushed=False)
        elif name == "flush_file" and isinstance(args[0], int):
            self._mark_file_durable(self._files.get(_inode(os.fstat(args[0])), 0))
        elif name == "flush_directory":
            self._mark_folder_durable(_as_path(args[0]))
        if removed is not None and (name == "remove_file" or result is True):
            self._changes.append(Change(REMOVED, _as_path(args[0]), removed))
        return result

    def _new_file(self, path: Path, info: os.stat_result, *, is_flushed: bool) -> None:
        """Records a new file's bytes, durable only when a flush of the file already ran."""
        number = max(self._names, default=0) + 1
        self._files[_inode(info)] = number
        self._names[number] = [path]
        self._changes.append(Change(CONTENT, path, file=number))
        if is_flushed:
            self._durable.add(len(self._changes) - 1)

    def _mark_file_durable(self, number: int) -> None:
        for index, change in enumerate(self._changes):
            if change.kind == CONTENT and change.file == number:
                self._durable.add(index)

    def _mark_folder_durable(self, folder: Path) -> None:
        for index, change in enumerate(self._changes):
            if change.kind != CONTENT and change.path.parent == folder:
                self._durable.add(index)

    def lose_unflushed(self) -> None:
        """Undoes, newest first, every change no flush made durable, as a power loss would."""
        for index in reversed(range(len(self._changes))):
            if index in self._durable:
                continue
            change = self._changes[index]
            if change.kind == FOLDER and os.path.lexists(change.path):
                shutil.rmtree(change.path)
            elif change.kind == NAME:
                change.path.unlink(missing_ok=True)
            elif change.kind == CONTENT:
                self._empty_file(change.file)
            elif change.kind == REMOVED and not os.path.lexists(change.path):
                change.path.write_bytes(change.data)

    def _empty_file(self, number: int) -> None:
        """Empties a file whose bytes no flush made durable, through any name it still has."""
        for path in self._names[number]:
            if path.is_file() and self._files.get(_inode(path.lstat())) == number:
                path.write_bytes(b"")
                return


def _inode(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino
