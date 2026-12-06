#!/usr/bin/env python3

"""
test_durable_read_ownership.py --- tests that every descriptor a capped open makes is closed once

Each case records the descriptors `os.open` returned, the `os.close` calls the code made and the
descriptors a file object took. A file object closes its descriptor without `os.close`, so a
descriptor a file object took must never be passed to `os.close`, and one no file object took
must be passed to it exactly once. The fakes replace both ways a file object is built, `open`
with an opener and `os.fdopen`, so the same cases run against the earlier form.

Contains:
    test_regression_opened_capped_closes_each_descriptor_once: closes each descriptor once on
        every path: refused before or after opening, building the file object failing before or
        after it takes the descriptor, an interruption that drops it, and opened
    test_regression_open_regular_closes_each_descriptor_once: closes each descriptor once on
        the same paths, where a refusal answers None
    test_opened_capped_answers_as_before: refuses and opens every kind of file as the earlier
        form did, at caps around the file's size
    test_open_regular_answers_as_before: refuses and opens every kind of file as the earlier
        form did
    test_opened_capped_makes_the_same_calls_as_before: opens, checks and closes with as many
        calls as the earlier form on a read that succeeds
"""

import builtins
import os
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, BinaryIO

import pytest

from e8s.show import durable_reads, file_compare
from tests.fixtures import durable_reads_reference

BYTES = b"four"
CAP = 16
REAL_OPEN = os.open
REAL_CLOSE = os.close
REAL_FSTAT = os.fstat
REAL_FDOPEN = os.fdopen
REAL_FILE_OPEN = builtins.open
IS_POSIX = sys.platform != "win32"
POSIX_ONLY = pytest.mark.skipif(not IS_POSIX, reason="symlinks, FIFOs and open folders need POSIX")
REAL = "real"
FAILS_UNBUILT = "fails_unbuilt"
CLOSES_BUILT = "closes_built"
DROPS_BUILT = "drops_built"

Opener = Callable[[Path], BinaryIO | None]
FileOpener = Callable[[str, int], int]
Outcome = tuple[object, ...]
CappedOpen = Callable[[Path, str, int, Callable[[Path, str], Exception]], BinaryIO]


class _RefusalError(Exception):
    """Carries the name of a refused file and the reason, as a read's `fail` hook builds it."""


class _InterruptedError(BaseException):
    """Stands for an interruption, such as Ctrl-C, that lands while a file object is built."""


def _refusal(path: Path, reason: str) -> _RefusalError:
    """Builds the refusal a read raises, naming the file without its folder."""
    return _RefusalError(path.name, reason)


@dataclass
class _Ledger:
    """Records the calls a read makes on descriptors.

    Attributes:
        opened: Descriptors `os.open` returned, in order.
        closed: Descriptors passed to `os.close`, in order, one entry per call.
        stats: Number of `os.fstat` calls.
        built: Descriptors a file object took, in order.
    """

    opened: list[int] = field(default_factory=list)
    closed: list[int] = field(default_factory=list)
    stats: int = 0
    built: list[int] = field(default_factory=list)


def _build(ledger: _Ledger, builder: str, make: Callable[[], IO[bytes]]) -> IO[bytes]:
    """Builds a file object as `builder` says: really, or failing before or after it is built.

    A failure after the build closes the file object first, as `io.open` does when wrapping
    fails, or drops it, as an interruption does; either way the object closes its descriptor.
    """
    if builder == FAILS_UNBUILT:
        raise MemoryError("no file object was built")
    handle = make()
    ledger.built.append(handle.fileno())
    if builder == REAL:
        return handle
    if builder == CLOSES_BUILT:
        handle.close()
        raise MemoryError("wrapping the file object failed")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResourceWarning)
        del handle
    raise _InterruptedError


def _record(monkeypatch: pytest.MonkeyPatch, builder: str = REAL) -> _Ledger:
    """Wraps `os.open`, `os.close`, `os.fstat` and both file object builders to record calls."""
    ledger = _Ledger()

    def recording_open(path: Path, flags: int) -> int:
        descriptor = REAL_OPEN(path, flags)
        ledger.opened.append(descriptor)
        return descriptor

    def recording_close(descriptor: int) -> None:
        ledger.closed.append(descriptor)
        REAL_CLOSE(descriptor)

    def recording_fstat(descriptor: int) -> os.stat_result:
        ledger.stats += 1
        return REAL_FSTAT(descriptor)

    def building_fdopen(descriptor: int, mode: str = "r") -> IO[bytes]:
        return _build(ledger, builder, lambda: REAL_FDOPEN(descriptor, mode))

    def building_open(file: Path, mode: str, *, opener: FileOpener) -> IO[bytes]:
        return _build(ledger, builder, lambda: REAL_FILE_OPEN(file, mode, opener=opener))

    monkeypatch.setattr(os, "open", recording_open)
    monkeypatch.setattr(os, "close", recording_close)
    monkeypatch.setattr(os, "fstat", recording_fstat)
    monkeypatch.setattr(os, "fdopen", building_fdopen)
    monkeypatch.setattr(durable_reads, "open", building_open, raising=False)
    return ledger


def _capped(opened_capped: CappedOpen, cap: int) -> Opener:
    return lambda path: opened_capped(path, "blob", cap, _refusal)


def _is_open(descriptor: int) -> bool:
    try:
        REAL_FSTAT(descriptor)
    except OSError:
        return False
    return True


def _swap_for_fifo_on_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Puts a FIFO in place of the file between its lookup and its open."""
    real = durable_reads._open_no_follow

    def swapping_open(path: Path, fail: Callable[[Path, str], Exception]) -> int:
        path.unlink()
        os.mkfifo(path)
        return real(path, fail)

    monkeypatch.setattr(durable_reads, "_open_no_follow", swapping_open)


def _prepare(folder: Path, kind: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Builds the file a case reads in a new folder, and any swap the case needs."""
    folder.mkdir()
    path = folder / "blob"
    if kind == "missing":
        return path
    if kind == "folder":
        path.mkdir()
        return path
    path.write_bytes(BYTES)
    if kind == "link":
        target = folder / "target"
        path.rename(target)
        path.symlink_to(target)
    elif kind == "fifo":
        _swap_for_fifo_on_open(monkeypatch)
    return path


@dataclass(frozen=True)
class _Case:
    """One path through an open: the file, the cap, how the file object is built, the result.

    Attributes:
        kind: The file or swap `_prepare` builds.
        cap: Largest size the read accepts.
        builder: How the file object is built: really, or failing before or after the build.
        opens: Number of descriptors the read opens.
        raised: Exception the read raises, or None when it answers.
    """

    kind: str
    cap: int
    builder: str
    opens: int
    raised: type[BaseException] | None


_BUILD_CASES = [
    pytest.param(_Case("file", CAP, FAILS_UNBUILT, 0, MemoryError), id=FAILS_UNBUILT),
    pytest.param(_Case("file", CAP, CLOSES_BUILT, 1, MemoryError), id=CLOSES_BUILT),
    pytest.param(_Case("file", CAP, DROPS_BUILT, 1, _InterruptedError), id=DROPS_BUILT),
    pytest.param(_Case("file", CAP, REAL, 1, None), id="opened"),
]

_CAPPED_CASES = [
    pytest.param(_Case("link", CAP, REAL, 0, _RefusalError), id="link", marks=POSIX_ONLY),
    pytest.param(_Case("missing", CAP, REAL, 0, FileNotFoundError), id="missing"),
    pytest.param(_Case("folder", CAP, REAL, 0, _RefusalError), id="folder"),
    pytest.param(_Case("file", 2, REAL, 1, _RefusalError), id="too_large"),
    pytest.param(_Case("fifo", CAP, REAL, 1, _RefusalError), id="fifo", marks=POSIX_ONLY),
    *_BUILD_CASES,
]

_REGULAR_CASES = [
    pytest.param(
        _Case("link", CAP, REAL, 0, file_compare._RefusedError), id="link", marks=POSIX_ONLY
    ),
    pytest.param(_Case("missing", CAP, REAL, 0, FileNotFoundError), id="missing"),
    pytest.param(_Case("folder", CAP, REAL, 1, None), id="folder", marks=POSIX_ONLY),
    pytest.param(_Case("fifo", CAP, REAL, 1, None), id="fifo", marks=POSIX_ONLY),
    *_BUILD_CASES,
]


def _check_closed_once(case: _Case, open_file: Opener, path: Path, ledger: _Ledger) -> None:
    """Runs an open and checks that each descriptor it made ends closed exactly once.

    A descriptor a file object took is closed by that object alone; any other is passed to
    `os.close` once.
    """
    if case.raised is None:
        handle = open_file(path)
        if handle is not None:
            assert ledger.closed == []
            assert all(_is_open(descriptor) for descriptor in ledger.opened)
            handle.close()
    else:
        with pytest.raises(case.raised):
            open_file(path)
    for descriptor in ledger.opened:
        taken = descriptor in ledger.built
        assert ledger.closed.count(descriptor) == (0 if taken else 1)
        assert not _is_open(descriptor)
    assert len(ledger.opened) == case.opens


@pytest.mark.parametrize("case", _CAPPED_CASES)
def test_regression_opened_capped_closes_each_descriptor_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: _Case
) -> None:
    """A descriptor a file object took is closed by it alone; any other is closed by the read.

    Closing a descriptor twice can close a file another thread has just opened under the same
    number, and an interruption while the file object is built must not do that.
    """
    path = _prepare(tmp_path / "read", case.kind, monkeypatch)
    ledger = _record(monkeypatch, case.builder)
    _check_closed_once(case, _capped(durable_reads.opened_capped, case.cap), path, ledger)


@pytest.mark.parametrize("case", _REGULAR_CASES)
def test_regression_open_regular_closes_each_descriptor_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: _Case
) -> None:
    """A comparison's open never leaks a descriptor that no file object took."""
    path = _prepare(tmp_path / "read", case.kind, monkeypatch)
    ledger = _record(monkeypatch, case.builder)
    _check_closed_once(case, file_compare._open_regular, path, ledger)


def _outcome(open_file: Opener, path: Path) -> Outcome:
    """Describes what an open did: the bytes it opened, None, or the exception it raised."""
    try:
        handle = open_file(path)
    except (OSError, _RefusalError, file_compare._RefusedError) as error:
        cause = None if error.__cause__ is None else type(error.__cause__)
        if isinstance(error, OSError):
            name = None if error.filename is None else Path(error.filename).name
            return (type(error), error.errno, error.strerror, name, cause)
        return (type(error), error.args, cause)
    if handle is None:
        return (None,)
    with handle:
        return (handle.read(),)


_KINDS = [
    pytest.param("link", marks=POSIX_ONLY),
    "missing",
    "folder",
    pytest.param("fifo", marks=POSIX_ONLY),
    "file",
]


@pytest.mark.parametrize("cap", [len(BYTES) - 1, len(BYTES), len(BYTES) + 1, 0])
@pytest.mark.parametrize("kind", _KINDS)
def test_opened_capped_answers_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, cap: int
) -> None:
    outcomes = []
    for name, opened_capped in (
        ("library", durable_reads.opened_capped),
        ("reference", durable_reads_reference.opened_capped),
    ):
        with monkeypatch.context() as patch:
            path = _prepare(tmp_path / name, kind, patch)
            outcomes.append(_outcome(_capped(opened_capped, cap), path))
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize(
    "kind",
    [kind for kind in _KINDS if kind != "folder"] + [pytest.param("folder", marks=POSIX_ONLY)],
)
def test_open_regular_answers_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    outcomes = []
    for name, open_regular in (
        ("library", file_compare._open_regular),
        ("reference", durable_reads_reference.open_regular),
    ):
        with monkeypatch.context() as patch:
            path = _prepare(tmp_path / name, kind, patch)
            outcomes.append(_outcome(open_regular, path))
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize(
    ("library", "reference"),
    [
        (
            _capped(durable_reads.opened_capped, CAP),
            _capped(durable_reads_reference.opened_capped, CAP),
        ),
        (file_compare._open_regular, durable_reads_reference.open_regular),
    ],
    ids=["opened_capped", "open_regular"],
)
def test_opened_capped_makes_the_same_calls_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, library: Opener, reference: Opener
) -> None:
    counts = []
    for name, open_file in (("library", library), ("reference", reference)):
        path = _prepare(tmp_path / name, "file", monkeypatch)
        with monkeypatch.context() as patch:
            ledger = _record(patch)
            handle = open_file(path)
            assert handle is not None
            handle.close()
        counts.append((len(ledger.opened), ledger.stats, len(ledger.closed), len(ledger.built)))
    assert counts[0] == counts[1] == (1, 1, 0, 1)
