"""
exclusive_rename.py --- renames a temp file to a name no entry has, never replacing one

A file system that cannot hard-link can still publish a whole file at once: the writer fills and
flushes a temp file in the target's folder, then renames it with a rename that fails where the
name is taken. Linux has `renameat2` with RENAME_NOREPLACE, macOS `renamex_np` with RENAME_EXCL,
and Windows `os.rename`, which never replaces a file. The C library is reached through ctypes on
first use, never at import.

Contains:
    RENAME_NOREPLACE: names the Linux `renameat2` flag that refuses a taken name
    RENAME_EXCL: names the macOS `renamex_np` flag that refuses a taken name
    LINUX_AT_FDCWD: names the Linux descriptor that makes a path relative to the working folder
    UNAVAILABLE_ERRNOS: lists the errno values meaning the system or file system has no
        exclusive rename
    SHARING_WINERRORS: lists the Windows errors of a file another process holds for a moment
    SHARING_PAUSES_S: sets the pause before each retry of a rename another process held up
    is_held(): tells whether a Windows refusal means another process holds a file for a moment
    NativeRename: calls a C exclusive rename, returning 0 or the errno it failed with
    native_rename(): resolves the C exclusive rename of a platform, once
    open_temp(): creates an empty temp file in a folder, open for writing
    rename_new(): renames a file to a name no entry has, telling a taken name from no support
"""

import ctypes
import errno
import os
import sys
import tempfile
import time
from collections.abc import Callable
from functools import cache
from pathlib import Path

from e8s.show.durable_io import TEMP_PREFIX

# linux/fs.h and sys/stdio.h; neither is exported by Python's os module.
RENAME_NOREPLACE = 1
RENAME_EXCL = 0x00000004
LINUX_AT_FDCWD = -100
# A kernel without the call, a file system without the flag, or a C library that rejects it.
UNAVAILABLE_ERRNOS = frozenset({errno.ENOSYS, errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP})
# ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION: an antivirus or indexer
# that opened the new file, or a name whose earlier file is still being deleted.
SHARING_WINERRORS = frozenset({5, 32, 33})
SHARING_PAUSES_S = (0.01, 0.05, 0.1, 0.25)

type NativeRename = Callable[[bytes, bytes], int]


def _renameat2() -> NativeRename | None:
    """Resolves Linux `renameat2`, or None when the C library lacks it."""
    try:
        function = ctypes.CDLL(None, use_errno=True).renameat2
    except (OSError, AttributeError):
        return None
    function.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    function.restype = ctypes.c_int

    def call(source: bytes, target: bytes) -> int:
        result: int = function(LINUX_AT_FDCWD, source, LINUX_AT_FDCWD, target, RENAME_NOREPLACE)
        return 0 if result == 0 else ctypes.get_errno()

    return call


def _renamex_np() -> NativeRename | None:
    """Resolves macOS `renamex_np`, or None when the C library lacks it."""
    try:
        function = ctypes.CDLL(None, use_errno=True).renamex_np
    except (OSError, AttributeError):
        return None
    function.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
    function.restype = ctypes.c_int

    def call(source: bytes, target: bytes) -> int:
        result: int = function(source, target, RENAME_EXCL)
        return 0 if result == 0 else ctypes.get_errno()

    return call


@cache
def native_rename(platform: str) -> NativeRename | None:
    """Resolves the C exclusive rename of a platform once; None where it has none.

    Args:
        platform: Value of `sys.platform`.

    Returns:
        rename: Calls the C function, returning 0 or the errno it failed with.
    """
    if platform.startswith("linux"):
        return _renameat2()
    if platform == "darwin":
        return _renamex_np()
    return None


def open_temp(folder: Path) -> tuple[int, Path]:
    """Creates an empty temp file in `folder`, which only its creator can read or write.

    Returns:
        descriptor: Open descriptor of the file for writing; the caller closes it.
        temp: Path of the file; the caller renames or removes it.

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     descriptor, temp = open_temp(Path(folder))
    ...     os.close(descriptor)
    ...     temp.name.startswith(TEMP_PREFIX), temp.read_bytes()
    (True, b'')
    """
    descriptor, name = tempfile.mkstemp(dir=folder, prefix=TEMP_PREFIX)
    return descriptor, Path(name)


def is_held(error: OSError) -> bool:
    """Tells whether a Windows refusal means another process holds a file for a moment."""
    return getattr(error, "winerror", None) in SHARING_WINERRORS


def _renamed_unless_taken(source: Path, target: Path, *, is_last: bool) -> bool | None:
    """Renames on Windows: False when the name is taken, None while a file is held.

    Windows refuses a rename onto a file another process holds open as access denied, not as
    file exists; the rename never replaced it, so an entry under the name means it is taken.
    A held file with the name still free raises on the last attempt.
    """
    try:
        source.rename(target)
    except FileExistsError:
        return False
    except PermissionError as error:
        if not is_held(error):
            raise
        if os.path.lexists(target):
            return False
        if is_last:
            raise
        return None
    return True


def _windows_rename(source: Path, target: Path, sleep: Callable[[float], None]) -> bool:
    """Renames on Windows, retrying while another process holds the file or its folder."""
    for pause in SHARING_PAUSES_S:
        is_renamed = _renamed_unless_taken(source, target, is_last=False)
        if is_renamed is not None:
            return is_renamed
        sleep(pause)
    return _renamed_unless_taken(source, target, is_last=True) is True


def rename_new(
    source: Path, target: Path, *, sleep: Callable[[float], None] = time.sleep
) -> bool | None:
    """Renames `source` to `target` only where no file, folder or link has that name.

    Args:
        source: File to rename, in the same folder as `target`.
        target: New name; an entry already there is never replaced.
        sleep: Waits before a retry on Windows, where another process may hold a file briefly.

    Returns:
        is_renamed: True when the file now has the new name, False when the name was taken,
            None when this system or file system has no exclusive rename; both leave `source`.

    Raises:
        OSError: Any other refusal, and on Windows a file held while the name stays free past
            every pause in SHARING_PAUSES_S.

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     a, b = Path(folder) / "a", Path(folder) / "b"
    ...     _ = a.write_bytes(b"x")
    ...     rename_new(a, b), b.read_bytes()
    (True, b'x')
    """
    if sys.platform == "win32":
        return _windows_rename(source, target, sleep)
    rename = native_rename(sys.platform)
    if rename is None:
        return None
    code = rename(os.fsencode(source), os.fsencode(target))
    if code == 0:
        return True
    if code == errno.EEXIST:
        return False
    if code in UNAVAILABLE_ERRNOS:
        return None
    raise OSError(code, os.strerror(code), str(source), None, str(target))
