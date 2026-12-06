#!/usr/bin/env python3

"""
test_asset_write_ownership.py --- tests that every descriptor an asset write makes ends closed once

Each case records the descriptors `os.open` returned (the temp file's too, which `tempfile`
opens through `os.open`), the `os.close` calls the code made and the descriptors a file object
took. A file object closes its descriptor without `os.close`, so each descriptor must be either
passed to `os.close` once or taken by a file object once. `Path.unlink` refuses while a recorded
descriptor is still open, as Windows refuses to remove an open file, so a leak shows up as the
original error being replaced. The fakes replace both ways a file object is built, `open` with an
opener and `os.fdopen`, so the same cases run against the earlier form.

Contains:
    test_regression_put_closes_or_hands_over_each_descriptor_once: closes or hands over each
        descriptor once, raises the original error and leaves no file behind on every path:
        building the temp or in-place file object failing before or after it takes the
        descriptor, an interruption that drops it, a failing write, a taken name, no hard links
    test_put_stores_and_refuses_as_before: stores the same files with the same modes and raises
        the same errors as the earlier form, with the same opens, syncs, closes and links
    test_put_makes_the_same_calls_as_before: opens, syncs, closes and links as often as the
        earlier form on a put that succeeds, with and without hard links
"""

import builtins
import errno
import os
import re
import stat
import sys
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import pytest

from e8s.core.errors import StorageError
from e8s.show import assets
from e8s.show.assets import FileAssetStore
from e8s.show.durable_io import CREATED_FILE_MODE
from e8s.show.integrity import blob_digest
from e8s.show.layout1 import TEMP_PREFIX
from tests.fixtures import assets_reference

BYTES = b"asset bytes"
OTHER_BYTES = b"another writer's bytes"
REAL_OPEN = os.open
REAL_CLOSE = os.close
REAL_FSTAT = os.fstat
REAL_FSYNC = os.fsync
REAL_LINK = os.link
REAL_FDOPEN = os.fdopen
REAL_FILE_OPEN = builtins.open
REAL_UNLINK = Path.unlink
IS_POSIX = sys.platform != "win32"
# A put flushes the asset folder through its own descriptor everywhere except on Windows.
FOLDER_OPENS = 0 if sys.platform == "win32" else 1
CAN_REFUSE_WRITES = IS_POSIX and getattr(os, "geteuid", lambda: 0)() != 0
REFUSES_WRITES_ONLY = pytest.mark.skipif(
    not CAN_REFUSE_WRITES, reason="needs POSIX permissions and a user other than root"
)
TEMP_NAME = re.compile(re.escape(TEMP_PREFIX) + r"[A-Za-z0-9_]+")
REAL = "real"
FAILS_UNBUILT = "fails_unbuilt"
CLOSES_BUILT = "closes_built"
DROPS_BUILT = "drops_built"
LINKS = "links"
TAKEN = "taken"
NO_LINKS = "no_links"
NO_LINKS_TAKEN = "no_links_taken"
TEMP_BUILD = 1
IN_PLACE_BUILD = 2
# tempfile.mkstemp creates its file readable and writable by its owner only.
TEMP_FILE_MODE = 0o600

FileOpener = Callable[[str, int], int]
LinkFn = Callable[[Path, Path, bytes], None]
Outcome = tuple[object, ...]


class _InterruptedError(BaseException):
    """Stands for an interruption, such as Ctrl-C, that lands while a file object is built."""


@dataclass
class _Descriptor:
    """One descriptor `os.open` returned, and what was done with it.

    Attributes:
        number: The descriptor number.
        path: Path it was opened at.
        flags: Flags it was opened with.
        mode: Mode bits it was opened with.
        closes: Number of `os.close` calls on it.
        handovers: Number of file objects that took it.
    """

    number: int
    path: str
    flags: int
    mode: int
    closes: int = 0
    handovers: int = 0


@dataclass
class _Ledger:
    """Records the calls an asset write makes on descriptors and files.

    Attributes:
        descriptors: Every descriptor `os.open` returned, in order.
        current: The latest descriptor under each number.
        syncs: What each `os.fsync` call flushed, "file" or "folder", in order.
        links: Number of `os.link` calls.
        builds: Number of file objects asked for, built or not; an opener that fails counts.
    """

    descriptors: list[_Descriptor] = field(default_factory=list)
    current: dict[int, _Descriptor] = field(default_factory=dict)
    syncs: list[str] = field(default_factory=list)
    links: int = 0
    builds: int = 0

    def holds_open(self) -> bool:
        """Tells whether a recorded descriptor neither closed nor taken is still open."""
        return any(
            entry.closes == 0 and entry.handovers == 0 and _is_open(entry.number)
            for entry in self.current.values()
        )

    def counts(self) -> tuple[int, int, int, int, int]:
        """Counts the opens, syncs, closes, links and descriptors file objects took."""
        closes = sum(entry.closes for entry in self.descriptors)
        handovers = sum(entry.handovers for entry in self.descriptors)
        return (len(self.descriptors), len(self.syncs), closes, self.links, handovers)


@dataclass(frozen=True)
class _Faults:
    """The failures a write meets.

    Attributes:
        builder: How the file object of build number `build` is built: really, or failing
            before or after it takes the descriptor.
        build: Which file object the builder applies to: the temp file's, or the in-place one's.
        link: What `os.link` does: links, finds the name taken, or has no hard links (and
            the name taken by another writer before the in-place create).
        failing_sync: Which file sync fails with ENOSPC, counting from 1, or 0 for none.
        folder_sync_fails: Whether the folder sync fails with EIO.
    """

    builder: str = REAL
    build: int = TEMP_BUILD
    link: str = LINKS
    failing_sync: int = 0
    folder_sync_fails: bool = False


def _is_open(descriptor: int) -> bool:
    try:
        REAL_FSTAT(descriptor)
    except OSError:
        return False
    return True


def _build(ledger: _Ledger, faults: _Faults, make: Callable[[], IO[bytes]]) -> IO[bytes]:
    """Builds a file object as the faults say: really, or failing before or after it is built.

    A failure after the build closes the file object first, as `io.open` does when wrapping
    fails, or drops it, as an interruption does; either way the object closes its descriptor.
    """
    ledger.builds += 1
    builder = faults.builder if ledger.builds == faults.build else REAL
    if builder == FAILS_UNBUILT:
        raise MemoryError("no file object was built")
    handle = make()
    ledger.current[handle.fileno()].handovers += 1
    if builder == REAL:
        return handle
    if builder == CLOSES_BUILT:
        handle.close()
        raise MemoryError("wrapping the file object failed")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResourceWarning)
        del handle
    raise _InterruptedError


def _fake_link(ledger: _Ledger, faults: _Faults) -> Callable[[Path, Path], None]:
    """Builds an `os.link` that links, finds the name taken, or has no hard links.

    Where the name is taken, another writer stores other bytes under it first.
    """

    def link(source: Path, target: Path) -> None:
        ledger.links += 1
        if faults.link in {TAKEN, NO_LINKS_TAKEN}:
            Path(target).write_bytes(OTHER_BYTES)
        if faults.link == TAKEN:
            raise FileExistsError(errno.EEXIST, "File exists", str(source), None, str(target))
        if faults.link in {NO_LINKS, NO_LINKS_TAKEN}:
            raise PermissionError(errno.EPERM, "Operation not permitted")
        REAL_LINK(source, target)

    return link


def _fake_fsync(ledger: _Ledger, faults: _Faults) -> Callable[[int], None]:
    """Builds an `os.fsync` that records what it flushes and fails where the faults say."""

    def fsync(descriptor: int) -> None:
        kind = "folder" if stat.S_ISDIR(REAL_FSTAT(descriptor).st_mode) else "file"
        ledger.syncs.append(kind)
        if kind == "folder" and faults.folder_sync_fails:
            raise OSError(errno.EIO, "Input/output error")
        if kind == "file" and ledger.syncs.count("file") == faults.failing_sync:
            raise OSError(errno.ENOSPC, "No space left on device")
        REAL_FSYNC(descriptor)

    return fsync


def _record(monkeypatch: pytest.MonkeyPatch, faults: _Faults) -> _Ledger:
    """Wraps the descriptor, sync, link and unlink calls of a write to record and fault them."""
    ledger = _Ledger()

    def recording_open(path: str | Path, flags: int, mode: int = 0o777, **options: int) -> int:
        descriptor = REAL_OPEN(path, flags, mode, **options)
        entry = _Descriptor(descriptor, str(path), flags, mode)
        ledger.descriptors.append(entry)
        ledger.current[descriptor] = entry
        return descriptor

    def recording_close(descriptor: int) -> None:
        if descriptor in ledger.current:
            ledger.current[descriptor].closes += 1
        REAL_CLOSE(descriptor)

    def building_fdopen(descriptor: int, mode: str = "r") -> IO[bytes]:
        return _build(ledger, faults, lambda: REAL_FDOPEN(descriptor, mode))

    def building_open(file: Path, mode: str, *, opener: FileOpener) -> IO[bytes]:
        return _build(ledger, faults, lambda: REAL_FILE_OPEN(file, mode, opener=opener))

    def guarded_unlink(path: Path, missing_ok: bool = False) -> None:
        if ledger.holds_open():
            raise PermissionError(errno.EACCES, "the file is open", str(path))
        REAL_UNLINK(path, missing_ok=missing_ok)

    monkeypatch.setattr(os, "open", recording_open)
    monkeypatch.setattr(os, "close", recording_close)
    monkeypatch.setattr(os, "fdopen", building_fdopen)
    monkeypatch.setattr(assets, "open", building_open, raising=False)
    monkeypatch.setattr(os, "fsync", _fake_fsync(ledger, faults))
    monkeypatch.setattr(os, "link", _fake_link(ledger, faults))
    monkeypatch.setattr(Path, "unlink", guarded_unlink)
    return ledger


@contextmanager
def _closing_leaks(ledger: _Ledger) -> Iterator[None]:
    """Closes any descriptor a write leaked once the case has checked it."""
    try:
        yield
    finally:
        for entry in ledger.current.values():
            if entry.closes == 0 and entry.handovers == 0 and _is_open(entry.number):
                REAL_CLOSE(entry.number)


def _stored_mode(faults: _Faults) -> int:
    """Gives the mode bits of a stored asset: a linked temp file's, or one created in place."""
    if faults.link != NO_LINKS:
        return TEMP_FILE_MODE
    mask = os.umask(0)
    os.umask(mask)
    return CREATED_FILE_MODE & ~mask


@dataclass(frozen=True)
class _Case:
    """One path through a put: the faults it meets and what it must leave.

    Attributes:
        faults: The failures the write meets.
        raised: Exception the put raises, or None when it stores the asset.
        opens: Number of descriptors the put opens.
        stored: Bytes the asset file holds afterwards, or None when there is none.
    """

    faults: _Faults
    raised: type[BaseException] | None
    opens: int
    stored: bytes | None


def _in_place(builder: str) -> _Faults:
    return _Faults(builder=builder, build=IN_PLACE_BUILD, link=NO_LINKS)


_OWNERSHIP_CASES = [
    pytest.param(_Case(_Faults(), None, 1 + FOLDER_OPENS, BYTES), id="stored"),
    pytest.param(_Case(_Faults(FAILS_UNBUILT), MemoryError, 0, None), id="temp_" + FAILS_UNBUILT),
    pytest.param(_Case(_Faults(CLOSES_BUILT), MemoryError, 1, None), id="temp_" + CLOSES_BUILT),
    pytest.param(_Case(_Faults(DROPS_BUILT), _InterruptedError, 1, None), id="temp_" + DROPS_BUILT),
    pytest.param(_Case(_Faults(failing_sync=1), StorageError, 1, None), id="temp_write_fails"),
    pytest.param(_Case(_Faults(link=TAKEN), None, 1 + FOLDER_OPENS, OTHER_BYTES), id="name_taken"),
    pytest.param(_Case(_Faults(link=NO_LINKS), None, 2 + FOLDER_OPENS, BYTES), id="no_links"),
    pytest.param(
        _Case(_Faults(link=NO_LINKS_TAKEN), None, 1 + FOLDER_OPENS, OTHER_BYTES),
        id="no_links_taken",
    ),
    pytest.param(
        _Case(_in_place(FAILS_UNBUILT), MemoryError, 1, None), id="in_place_" + FAILS_UNBUILT
    ),
    pytest.param(
        _Case(_in_place(CLOSES_BUILT), MemoryError, 2, None), id="in_place_" + CLOSES_BUILT
    ),
    pytest.param(
        _Case(_in_place(DROPS_BUILT), _InterruptedError, 2, None), id="in_place_" + DROPS_BUILT
    ),
    pytest.param(
        _Case(_Faults(link=NO_LINKS, failing_sync=2), StorageError, 2, None),
        id="in_place_write_fails",
    ),
]


def _check_put(case: _Case, root: Path) -> None:
    """Runs a put and checks the error it raises and the files it leaves."""
    asset = root / "assets" / blob_digest(BYTES)
    if case.raised is None:
        FileAssetStore(root).put(BYTES)
    else:
        with pytest.raises(case.raised) as raised:
            FileAssetStore(root).put(BYTES)
        if case.raised is StorageError:
            cause = raised.value.__cause__
            assert isinstance(cause, OSError)
            assert cause.errno == errno.ENOSPC
    assert list((root / "tmp").iterdir()) == []
    if case.stored is None:
        assert not asset.exists()
        return
    assert asset.read_bytes() == case.stored
    if IS_POSIX and case.stored == BYTES:
        assert stat.S_IMODE(asset.stat().st_mode) == _stored_mode(case.faults)


@pytest.mark.parametrize("case", _OWNERSHIP_CASES)
def test_regression_put_closes_or_hands_over_each_descriptor_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: _Case
) -> None:
    """Each descriptor is closed by `os.close` or taken by a file object, exactly once.

    A descriptor leaked when building its file object fails keeps Windows from removing the
    file, and that refusal would replace the original error and leave the file behind.

    The `fails_unbuilt` cases fail before the opener runs, so the library opens nothing there and
    passes them trivially; they carry the failure of the earlier form, which had already opened
    the descriptor. The `closes_built` and `drops_built` cases check the library's own hand-over:
    the file object took the descriptor, so no `os.close` may follow.
    """
    ledger = _record(monkeypatch, case.faults)
    with _closing_leaks(ledger):
        _check_put(case, tmp_path)
        for entry in ledger.descriptors:
            assert entry.closes + entry.handovers == 1, entry
            assert not _is_open(entry.number)
        assert len(ledger.descriptors) == case.opens


def _normalized(text: str) -> str:
    return TEMP_NAME.sub(TEMP_PREFIX + "<name>", text)


def _error_outcome(error: StorageError) -> Outcome:
    """Describes an error by its type, code, message, hint, context and cause."""
    cause = error.__cause__
    cause_errno = cause.errno if isinstance(cause, OSError) else None
    context = {key: _normalized(str(value)) for key, value in error.context.items()}
    return (
        type(error),
        error.code,
        _normalized(error.message),
        error.hint,
        context,
        type(cause),
        cause_errno,
    )


def _tree(root: Path) -> list[tuple[str, bytes, int]]:
    """Lists every file under a root with its bytes and mode bits."""
    return sorted(
        (path.relative_to(root).as_posix(), path.read_bytes(), stat.S_IMODE(path.stat().st_mode))
        for path in root.rglob("*")
        if path.is_file()
    )


def _calls(ledger: _Ledger) -> Outcome:
    """Describes the opens by path, flags and mode, then the syncs, closes and links."""
    opens = [(_normalized(entry.path), entry.flags, entry.mode) for entry in ledger.descriptors]
    return (opens, ledger.syncs, ledger.counts())


def _put_outcome(
    root: Path, faults: _Faults, refuse: str | None, link_from_temp: LinkFn
) -> Outcome:
    """Puts the bytes twice under the faults and describes the errors, calls and files.

    `refuse` names a folder under the root made read-only first, or is None.
    """
    store = FileAssetStore(root)
    if refuse is not None:
        (root / refuse).mkdir(parents=True)
        (root / refuse).chmod(0o555)
    errors: list[Outcome] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(assets, "_link_from_temp", link_from_temp)
        ledger = _record(patch, faults)
        try:
            for _ in range(2):
                try:
                    store.put(BYTES)
                except StorageError as error:
                    errors.append(_error_outcome(error))
        finally:
            if refuse is not None:
                (root / refuse).chmod(0o755)
    return (errors, _calls(ledger), _tree(root))


_SWEEP = [
    pytest.param(_Faults(), None, id="stored"),
    pytest.param(_Faults(link=NO_LINKS), None, id="no_links"),
    pytest.param(_Faults(link=TAKEN), None, id="name_taken"),
    pytest.param(_Faults(link=NO_LINKS_TAKEN), None, id="no_links_taken"),
    pytest.param(_Faults(failing_sync=1), None, id="temp_disk_full"),
    pytest.param(_Faults(link=NO_LINKS, failing_sync=2), None, id="in_place_disk_full"),
    pytest.param(_Faults(folder_sync_fails=True), None, id="folder_sync_fails"),
    pytest.param(_Faults(), "assets", id="read_only_assets", marks=REFUSES_WRITES_ONLY),
    pytest.param(_Faults(), "tmp", id="read_only_tmp", marks=REFUSES_WRITES_ONLY),
]


@pytest.mark.parametrize(("faults", "refuse"), _SWEEP)
def test_put_stores_and_refuses_as_before(
    tmp_path: Path, faults: _Faults, refuse: str | None
) -> None:
    """Each form runs at the same root, so the paths its errors name are the same."""
    outcomes = []
    for name, link_from_temp in (
        ("library", assets._link_from_temp),
        ("reference", assets_reference.link_from_temp),
    ):
        root = tmp_path / "root"
        outcomes.append(_put_outcome(root, faults, refuse, link_from_temp))
        root.rename(tmp_path / name)
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize(
    ("link", "expected"),
    [
        (LINKS, (1 + FOLDER_OPENS, 1 + FOLDER_OPENS, FOLDER_OPENS, 1, 1)),
        (NO_LINKS, (2 + FOLDER_OPENS, 2 + FOLDER_OPENS, FOLDER_OPENS, 1, 2)),
    ],
    ids=[LINKS, NO_LINKS],
)
def test_put_makes_the_same_calls_as_before(
    tmp_path: Path, link: str, expected: tuple[int, ...]
) -> None:
    """A put that succeeds opens, syncs, closes, links and hands over as often as before."""
    counts = []
    for name, link_from_temp in (
        ("library", assets._link_from_temp),
        ("reference", assets_reference.link_from_temp),
    ):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(assets, "_link_from_temp", link_from_temp)
            ledger = _record(patch, _Faults(link=link))
            FileAssetStore(tmp_path / name).put(BYTES)
        counts.append(ledger.counts())
    assert counts[0] == counts[1] == expected
