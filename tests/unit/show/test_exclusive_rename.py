#!/usr/bin/env python3

"""
test_exclusive_rename.py --- tests the rename that publishes a temp file under a name never taken

The real-system tests run the platform's own exclusive rename. Each platform branch is also run
with a fake libc or a fake `os.rename`, since only one platform runs here at a time; the Windows
retry on a sharing violation is covered only by such fakes.

Contains:
    test_open_temp_creates_an_empty_private_temp_file: creates a new temp file in the folder
    test_rename_new_moves_a_file_to_a_free_name: renames on this system and reports it
    test_rename_new_never_replaces_a_taken_name: reports a taken name and leaves both files whole
    test_rename_new_refuses_a_symlink_in_place_of_the_name: keeps a link at the name untouched
    test_linux_calls_renameat2_with_noreplace: passes both names and RENAME_NOREPLACE
    test_macos_calls_renamex_np_with_excl: passes both names and RENAME_EXCL
    test_taken_name_is_reported_on_each_native_branch: turns EEXIST into False
    test_unsupported_rename_is_reported_unavailable: turns ENOSYS, EINVAL, ENOTSUP and EOPNOTSUPP
        into None
    test_missing_libc_or_symbol_is_reported_unavailable: turns a missing libc or function into None
    test_other_platforms_have_no_exclusive_rename: reports None where no primitive is known
    test_other_native_failure_raises: raises any other errno as OSError naming both files
    test_windows_rename_reports_a_taken_name: turns FileExistsError into False
    test_windows_rename_retries_a_sharing_violation: retries after each bounded pause and lands
    test_windows_rename_reports_a_name_taken_during_a_retry: reports False once the held-up
        rename finds the name taken, renaming nothing
    test_windows_rename_reports_a_held_taken_name_as_taken: returns False at once when a refused
        rename's target exists, as when another writer holds it open
    test_windows_rename_retries_a_held_free_name: retries while the target is still free
    test_windows_rename_of_a_held_free_name_fails_closed_after_every_retry: raises after the cap
        for each held error
    test_windows_rename_fails_closed_after_every_retry: raises once the pauses run out
    test_windows_rename_raises_other_refusals_at_once: never retries another PermissionError
"""

import ctypes
import errno
import os
import stat
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from e8s.show import exclusive_rename
from e8s.show.durable_io import TEMP_PREFIX

SOURCE_BYTES = b"new"
TAKEN_BYTES = b"old"
SHARING_VIOLATION = 32
ACCESS_DENIED_BY_POLICY = 1314


class _FakeFunction:
    """Stands in for a libc function: records each call and returns a set result.

    Attributes:
        calls: The arguments of each call.
        result: What each call returns; -1 reports a failure through the fake errno.
        argtypes: Set by the code under test.
        restype: Set by the code under test.
    """

    def __init__(self, result: int) -> None:
        self.calls: list[tuple[object, ...]] = []
        self.result = result
        self.argtypes: object = None
        self.restype: object = None

    def __call__(self, *args: object) -> int:
        self.calls.append(args)
        return self.result


class _FakeLibc:
    """Stands in for the loaded C library, holding only the functions it is given."""

    def __init__(self, functions: dict[str, _FakeFunction]) -> None:
        self._functions = functions

    def __getattr__(self, name: str) -> _FakeFunction:
        try:
            return self._functions[name]
        except KeyError:
            raise AttributeError(name) from None


class _AccessDeniedError(PermissionError):
    winerror = 5


class _SharingViolationError(PermissionError):
    winerror = SHARING_VIOLATION


class _LockViolationError(PermissionError):
    winerror = 33


HELD_ERRORS: dict[int, type[PermissionError]] = {
    5: _AccessDeniedError,
    32: _SharingViolationError,
    33: _LockViolationError,
}


class _DeniedByPolicyError(PermissionError):
    winerror = ACCESS_DENIED_BY_POLICY


@pytest.fixture(autouse=True)
def _fresh_resolution() -> Iterator[None]:
    exclusive_rename.native_rename.cache_clear()
    yield
    exclusive_rename.native_rename.cache_clear()


def _files(tmp_path: Path) -> tuple[Path, Path]:
    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(SOURCE_BYTES)
    return source, target


def _fake_platform(
    monkeypatch: pytest.MonkeyPatch, platform: str, functions: dict[str, _FakeFunction], code: int
) -> None:
    """Makes the code under test run as on `platform`, with a fake libc and errno."""
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_options: _FakeLibc(functions))
    monkeypatch.setattr(ctypes, "get_errno", lambda: code)


def test_open_temp_creates_an_empty_private_temp_file(tmp_path: Path) -> None:
    descriptor, temp = exclusive_rename.open_temp(tmp_path)
    try:
        assert os.fstat(descriptor).st_ino == temp.stat().st_ino
    finally:
        os.close(descriptor)
    assert temp.parent == tmp_path
    assert temp.name.startswith(TEMP_PREFIX)
    assert temp.read_bytes() == b""
    if sys.platform != "win32":
        assert stat.S_IMODE(temp.stat().st_mode) == 0o600


def test_rename_new_moves_a_file_to_a_free_name(tmp_path: Path) -> None:
    source, target = _files(tmp_path)
    assert exclusive_rename.rename_new(source, target) is True
    assert not source.exists()
    assert target.read_bytes() == SOURCE_BYTES


def test_rename_new_never_replaces_a_taken_name(tmp_path: Path) -> None:
    source, target = _files(tmp_path)
    target.write_bytes(TAKEN_BYTES)
    assert exclusive_rename.rename_new(source, target) is False
    assert source.read_bytes() == SOURCE_BYTES
    assert target.read_bytes() == TAKEN_BYTES


@pytest.mark.skipif(sys.platform == "win32", reason="creating symlinks needs privilege")
def test_rename_new_refuses_a_symlink_in_place_of_the_name(tmp_path: Path) -> None:
    source, target = _files(tmp_path)
    pointed = tmp_path / "pointed"
    pointed.write_bytes(TAKEN_BYTES)
    target.symlink_to(pointed)
    assert exclusive_rename.rename_new(source, target) is False
    assert target.is_symlink()
    assert pointed.read_bytes() == TAKEN_BYTES
    assert source.read_bytes() == SOURCE_BYTES


def test_linux_calls_renameat2_with_noreplace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, target = _files(tmp_path)
    renameat2 = _FakeFunction(0)
    _fake_platform(monkeypatch, "linux", {"renameat2": renameat2}, 0)
    assert exclusive_rename.rename_new(source, target) is True
    at = exclusive_rename.LINUX_AT_FDCWD
    flag = exclusive_rename.RENAME_NOREPLACE
    assert renameat2.calls == [(at, os.fsencode(source), at, os.fsencode(target), flag)]
    assert renameat2.argtypes is not None
    assert renameat2.restype is ctypes.c_int


def test_macos_calls_renamex_np_with_excl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, target = _files(tmp_path)
    renamex_np = _FakeFunction(0)
    _fake_platform(monkeypatch, "darwin", {"renamex_np": renamex_np}, 0)
    assert exclusive_rename.rename_new(source, target) is True
    flag = exclusive_rename.RENAME_EXCL
    assert renamex_np.calls == [(os.fsencode(source), os.fsencode(target), flag)]
    assert renamex_np.argtypes is not None
    assert renamex_np.restype is ctypes.c_int


NATIVE_BRANCHES = [("linux", "renameat2"), ("darwin", "renamex_np")]


@pytest.mark.parametrize(("platform", "function"), NATIVE_BRANCHES)
def test_taken_name_is_reported_on_each_native_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, function: str
) -> None:
    source, target = _files(tmp_path)
    _fake_platform(monkeypatch, platform, {function: _FakeFunction(-1)}, errno.EEXIST)
    assert exclusive_rename.rename_new(source, target) is False


@pytest.mark.parametrize("code", sorted(exclusive_rename.UNAVAILABLE_ERRNOS))
@pytest.mark.parametrize(("platform", "function"), NATIVE_BRANCHES)
def test_unsupported_rename_is_reported_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, function: str, code: int
) -> None:
    source, target = _files(tmp_path)
    _fake_platform(monkeypatch, platform, {function: _FakeFunction(-1)}, code)
    assert exclusive_rename.rename_new(source, target) is None
    assert source.read_bytes() == SOURCE_BYTES


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_missing_libc_or_symbol_is_reported_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    source, target = _files(tmp_path)
    _fake_platform(monkeypatch, platform, {}, 0)
    assert exclusive_rename.rename_new(source, target) is None
    exclusive_rename.native_rename.cache_clear()

    def no_libc(*_args: object, **_options: object) -> None:
        raise OSError(errno.ENOENT, "no C library")

    monkeypatch.setattr(ctypes, "CDLL", no_libc)
    assert exclusive_rename.rename_new(source, target) is None
    assert source.read_bytes() == SOURCE_BYTES


def test_other_platforms_have_no_exclusive_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, target = _files(tmp_path)
    _fake_platform(monkeypatch, "freebsd14", {"renameat2": _FakeFunction(0)}, 0)
    assert exclusive_rename.rename_new(source, target) is None


@pytest.mark.parametrize(("platform", "function"), NATIVE_BRANCHES)
def test_other_native_failure_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, function: str
) -> None:
    source, target = _files(tmp_path)
    _fake_platform(monkeypatch, platform, {function: _FakeFunction(-1)}, errno.EACCES)
    with pytest.raises(PermissionError) as raised:
        exclusive_rename.rename_new(source, target)
    assert raised.value.errno == errno.EACCES
    assert raised.value.filename == str(source)
    assert raised.value.filename2 == str(target)


def _windows(
    monkeypatch: pytest.MonkeyPatch, outcomes: list[OSError | None]
) -> list[tuple[Path, Path]]:
    """Runs as on Windows; each os.rename call raises the next outcome or renames for real."""
    monkeypatch.setattr(sys, "platform", "win32")
    calls: list[tuple[Path, Path]] = []
    real_rename = os.rename

    def rename(source: Path, target: Path) -> None:
        calls.append((source, target))
        outcome = outcomes.pop(0)
        if outcome is not None:
            raise outcome
        real_rename(source, target)

    monkeypatch.setattr(os, "rename", rename)
    return calls


def _recorded_sleep() -> tuple[list[float], Callable[[float], None]]:
    pauses: list[float] = []
    return pauses, pauses.append


def test_windows_rename_reports_a_taken_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, target = _files(tmp_path)
    _windows(monkeypatch, [FileExistsError(errno.EEXIST, "exists")])
    pauses, sleep = _recorded_sleep()
    assert exclusive_rename.rename_new(source, target, sleep=sleep) is False
    assert pauses == []
    assert source.read_bytes() == SOURCE_BYTES


def test_windows_rename_retries_a_sharing_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, target = _files(tmp_path)
    held = [
        _SharingViolationError(errno.EACCES, "in use"),
        _SharingViolationError(errno.EACCES, "in use"),
    ]
    calls = _windows(monkeypatch, [*held, None])
    pauses, sleep = _recorded_sleep()
    assert exclusive_rename.rename_new(source, target, sleep=sleep) is True
    assert pauses == list(exclusive_rename.SHARING_PAUSES_S[:2])
    assert calls == [(source, target)] * 3
    assert target.read_bytes() == SOURCE_BYTES


def test_windows_rename_reports_a_name_taken_during_a_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, target = _files(tmp_path)
    outcomes: list[OSError | None] = [
        _SharingViolationError(errno.EACCES, "in use"),
        FileExistsError(errno.EEXIST, "exists"),
    ]
    calls = _windows(monkeypatch, outcomes)
    pauses, sleep = _recorded_sleep()
    assert exclusive_rename.rename_new(source, target, sleep=sleep) is False
    assert pauses == [exclusive_rename.SHARING_PAUSES_S[0]]
    assert len(calls) == 2
    assert source.read_bytes() == SOURCE_BYTES
    assert not target.exists()


def test_windows_rename_fails_closed_after_every_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, target = _files(tmp_path)
    attempts = len(exclusive_rename.SHARING_PAUSES_S) + 1
    calls = _windows(monkeypatch, [_SharingViolationError(errno.EACCES, "in use")] * attempts)
    pauses, sleep = _recorded_sleep()
    with pytest.raises(PermissionError):
        exclusive_rename.rename_new(source, target, sleep=sleep)
    assert pauses == list(exclusive_rename.SHARING_PAUSES_S)
    assert len(calls) == attempts
    assert source.read_bytes() == SOURCE_BYTES
    assert not target.exists()


def test_windows_rename_raises_other_refusals_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, target = _files(tmp_path)
    calls = _windows(monkeypatch, [_DeniedByPolicyError(errno.EACCES, "denied")])
    pauses, sleep = _recorded_sleep()
    with pytest.raises(PermissionError):
        exclusive_rename.rename_new(source, target, sleep=sleep)
    assert pauses == []
    assert len(calls) == 1


@pytest.mark.parametrize("winerror", sorted(HELD_ERRORS))
def test_windows_rename_reports_a_held_taken_name_as_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, winerror: int
) -> None:
    source, target = _files(tmp_path)
    target.write_bytes(TAKEN_BYTES)
    calls = _windows(monkeypatch, [HELD_ERRORS[winerror](errno.EACCES, "held")])
    pauses, sleep = _recorded_sleep()
    assert exclusive_rename.rename_new(source, target, sleep=sleep) is False
    assert pauses == []
    assert len(calls) == 1
    assert source.read_bytes() == SOURCE_BYTES
    assert target.read_bytes() == TAKEN_BYTES


@pytest.mark.parametrize("winerror", sorted(HELD_ERRORS))
def test_windows_rename_retries_a_held_free_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, winerror: int
) -> None:
    source, target = _files(tmp_path)
    calls = _windows(monkeypatch, [HELD_ERRORS[winerror](errno.EACCES, "held"), None])
    pauses, sleep = _recorded_sleep()
    assert exclusive_rename.rename_new(source, target, sleep=sleep) is True
    assert pauses == [exclusive_rename.SHARING_PAUSES_S[0]]
    assert len(calls) == 2
    assert target.read_bytes() == SOURCE_BYTES


@pytest.mark.parametrize("winerror", sorted(HELD_ERRORS))
def test_windows_rename_of_a_held_free_name_fails_closed_after_every_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, winerror: int
) -> None:
    source, target = _files(tmp_path)
    attempts = len(exclusive_rename.SHARING_PAUSES_S) + 1
    calls = _windows(monkeypatch, [HELD_ERRORS[winerror](errno.EACCES, "held")] * attempts)
    pauses, sleep = _recorded_sleep()
    with pytest.raises(PermissionError):
        exclusive_rename.rename_new(source, target, sleep=sleep)
    assert pauses == list(exclusive_rename.SHARING_PAUSES_S)
    assert len(calls) == attempts
    assert source.read_bytes() == SOURCE_BYTES
    assert not target.exists()
