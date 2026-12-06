"""
durable_reads.py --- the reads of the file backends: capped, no-follow reads, lookups and listings

A file swapped for a symlink or a FIFO after it was looked up is never followed or blocked on,
and every read is capped at a size before it allocates.

Contains:
    READ_FLAGS: opens stored files without following symlinks or blocking on FIFOs
    SYMLINK_OPEN_ERRNOS: lists the errno values an O_NOFOLLOW open of a symlink raises
    HELD_OPEN_PAUSES_S: sets the pause before each retry of an open Windows refused for a moment
    opened_capped(): opens a regular file of at most a given size for reading, never following a
        symlink
    opened_checked(): opens a file for reading through a file object that owns its descriptor
        once a check of its fstat result passes
    read_capped(): reads a regular file of at most a given size, reporting problems through a hook
    lstat_info(): returns the lstat result of a path, or None when it is absent
    lstat_mode(): returns the lstat mode of a path, or None when it is absent
    listed_entries(): lists a folder's entries with their lstat results, sorted by name
    is_redirect(): tells whether a path is a symlink or a Windows junction
    stat_info(): returns the stat result of a path, following links, or None when it is absent
    existing_ancestor(): splits a path into its deepest existing ancestor, resolved, and the
        names below it
    lies_within(): tells whether a path is a folder or lies under it, by file identity
    is_own_file(): tells whether the current user owns a file, which it may then retime
"""

import errno
import os
import stat
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import BinaryIO

from e8s.show.durable_io import DIRECTORY_FLAGS, IS_WINDOWS, NOFOLLOW_FLAG, mapped_io

# A file swapped in between the lstat check and the open must not be followed (symlink) or
# block the open (FIFO), so the open itself refuses both and fstat checks the descriptor.
# Windows has neither flag; there only the lstat check guards, and creating symlinks needs
# privilege. O_BINARY (Windows only) keeps the C runtime from translating line endings.
READ_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_BINARY", 0)
)
# open(O_NOFOLLOW) on a symlink fails with ELOOP on Linux and macOS, EMLINK on FreeBSD.
SYMLINK_OPEN_ERRNOS = frozenset({errno.ELOOP, errno.EMLINK})
# Right after another process renames a file into place, Windows may refuse an open of it with
# EACCES for a moment, while that process still holds it. An open refused so is tried again after
# each pause, 0.425 s in all; one still refused then is a real refusal and raises.
HELD_OPEN_PAUSES_S = (0.005, 0.02, 0.05, 0.1, 0.25)


def _open_no_follow(path: Path, fail: Callable[[Path, str], Exception]) -> int:
    """Opens a stored file for reading; on Windows an open refused for a moment is tried again.

    Every read of a stored file goes through here, so readers of a file another writer has just
    renamed into place wait for it as long as HELD_OPEN_PAUSES_S allows, then raise the refusal.
    """
    pauses = iter(HELD_OPEN_PAUSES_S if IS_WINDOWS else ())
    while True:
        try:
            return os.open(path, READ_FLAGS)
        except PermissionError:
            pause = next(pauses, None)
            if pause is None:
                raise
            time.sleep(pause)
        except OSError as error:
            if error.errno in SYMLINK_OPEN_ERRNOS:
                raise fail(path, "file is a symbolic link") from error
            raise


def _read_sized(
    path: Path,
    handle: BinaryIO,
    kind: str,
    cap: int,
    fail: Callable[[Path, str], Exception],
    *,
    allows_growth: bool,
) -> bytes:
    """Reads an open file by its fstat size, which `read(n)` allocates up front."""
    size = os.fstat(handle.fileno()).st_size
    if size > cap:
        raise fail(path, f"{kind} is larger than {cap} bytes")
    data = handle.read(size + 1)
    if len(data) > size:
        if allows_growth:
            return data[:size]
        raise fail(path, f"{kind} grew while it was read")
    return data


def opened_capped(
    path: Path, kind: str, cap: int, fail: Callable[[Path, str], Exception]
) -> BinaryIO:
    """Opens a regular file of at most `cap` bytes for reading, checking it before and after open.

    Args:
        path: File to open; a symlink, a FIFO, a directory or a missing file is refused.
        kind: What the file holds, named in the size message.
        cap: Largest size accepted, in bytes.
        fail: Builds the exception raised for a refused file from its path and the reason.

    Returns:
        handle: The open file; the caller closes it.

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     (Path(folder) / "a").write_bytes(b"hi")
    ...     refuse = lambda path, why: ValueError(why)
    ...     with opened_capped(Path(folder) / "a", "note", 16, refuse) as handle:
    ...         handle.read()
    2
    b'hi'
    """
    mode = path.lstat().st_mode
    if stat.S_ISLNK(mode):
        raise fail(path, "file is a symbolic link")
    if not stat.S_ISREG(mode):
        raise fail(path, "file is missing or not a regular file")

    def check(info: os.stat_result) -> None:
        """Refuses an opened descriptor that is not a regular file or is larger than `cap`."""
        if not stat.S_ISREG(info.st_mode):
            raise fail(path, "file is missing or not a regular file")
        if info.st_size > cap:
            raise fail(path, f"{kind} is larger than {cap} bytes")

    return opened_checked(path, fail, check)


def opened_checked(
    path: Path,
    fail: Callable[[Path, str], Exception],
    check: Callable[[os.stat_result], None],
) -> BinaryIO:
    """Opens a file for reading through a file object that owns its descriptor once it is checked.

    The descriptor passes to the file object at its opener's return, with no Python code between,
    and only after `check` accepts its fstat result; the opener closes it when the check or fstat
    raises. From then on only the file object closes it: when building it fails, when wrapping it
    fails, or when it is dropped. No path closes the number twice, which could close a file
    another thread has just opened under it.

    Args:
        path: File to open; a symlink is refused through `fail`.
        fail: Builds the exception raised for a refused file from its path and the reason.
        check: Raises to refuse the opened file, given its descriptor's fstat result.

    Returns:
        handle: The open file; the caller closes it.

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     (Path(folder) / "a").write_bytes(b"hi")
    ...     refuse = lambda path, why: ValueError(why)
    ...     with opened_checked(Path(folder) / "a", refuse, lambda info: None) as handle:
    ...         handle.read()
    2
    b'hi'
    """

    def opener(_name: str, _flags: int) -> int:
        """Opens `path` without following a link and returns the descriptor once checked."""
        descriptor = _open_no_follow(path, fail)
        try:
            check(os.fstat(descriptor))
            return descriptor
        except BaseException:
            os.close(descriptor)
            raise

    return open(path, "rb", opener=opener)


def read_capped(
    path: Path,
    kind: str,
    cap: int,
    fail: Callable[[Path, str], Exception],
    *,
    allows_growth: bool = False,
) -> bytes:
    """Reads a regular file of at most `cap` bytes, checking its size before reading.

    Args:
        path: File to read; a symlink, a FIFO, a directory or a missing file is refused.
        kind: What the file holds, named in the size messages.
        cap: Largest size accepted, in bytes.
        fail: Builds the exception raised for a refused file from its path and the reason.
        allows_growth: Whether a file that grows while it is read, as one another writer is
            still filling in place does, returns the bytes it held when the read began instead
            of being refused.

    Returns:
        data: The file's bytes.

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     (Path(folder) / "a").write_bytes(b"hi")
    ...     read_capped(Path(folder) / "a", "note", 16, lambda p, why: ValueError(why))
    2
    b'hi'
    """
    try:
        with opened_capped(path, kind, cap, fail) as handle:
            return _read_sized(path, handle, kind, cap, fail, allows_growth=allows_growth)
    except (FileNotFoundError, IsADirectoryError) as error:
        raise fail(path, "file is missing or not a file") from error


def lstat_info(show_id: str, path: Path) -> os.stat_result | None:
    """Returns the lstat result of `path`, or None if absent; ENAMETOOLONG is never hidden."""
    with mapped_io(show_id, path):
        try:
            return os.lstat(path)
        except FileNotFoundError:
            return None


def lstat_mode(show_id: str, path: Path) -> int | None:
    """Returns the lstat mode of `path`, or None if absent; ENAMETOOLONG is never hidden."""
    info = lstat_info(show_id, path)
    return None if info is None else info.st_mode


def listed_entries(
    folder: Path, *, follows_links: bool = False
) -> list[tuple[str, os.stat_result]]:
    """Lists a folder's entries with their lstat results, sorted by name.

    The folder is opened without following a symlink where the system allows it, so a folder
    swapped for a link after its caller checked it is refused rather than listed. An entry that
    vanishes between the listing and its lstat was removed by a writer, so it is left out. An
    entry the listing reports with inode 0, as every Windows listing does, is looked up again,
    so its result names its device and inode wherever the file system has them.

    Args:
        folder: Existing folder.
        follows_links: Whether `folder` may be a symlink; true only for the repository root,
            which a host may link, while every folder under it is checked to be a real folder.

    Returns:
        entries: Each entry's name and lstat result, sorted by name.

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     _ = (Path(folder) / "b").write_bytes(b"x")
    ...     [(name, info.st_size) for name, info in listed_entries(Path(folder))]
    [('b', 1)]
    """
    if IS_WINDOWS or os.scandir not in os.supports_fd:
        with os.scandir(folder) as entries:
            return _entry_stats(entries, None)
    descriptor = os.open(
        folder, DIRECTORY_FLAGS & ~NOFOLLOW_FLAG if follows_links else DIRECTORY_FLAGS
    )
    try:
        with os.scandir(descriptor) as entries:
            return _entry_stats(entries, descriptor)
    finally:
        os.close(descriptor)


def _entry_lstat(entry: os.DirEntry[str], descriptor: int | None) -> os.stat_result:
    """Returns an entry's lstat result, looked up again where the listing reports inode 0.

    Windows listings report the device, inode and link count as 0, which no lookup of the file
    matches; the lookup goes through the folder's descriptor where the listing used one.
    """
    info = entry.stat(follow_symlinks=False)
    if info.st_ino != 0:
        return info
    if descriptor is None:
        return os.lstat(entry.path)
    return os.lstat(entry.name, dir_fd=descriptor)


def _entry_stats(
    entries: Iterator[os.DirEntry[str]], descriptor: int | None
) -> list[tuple[str, os.stat_result]]:
    listed: list[tuple[str, os.stat_result]] = []
    for entry in entries:
        try:
            listed.append((entry.name, _entry_lstat(entry, descriptor)))
        except FileNotFoundError:
            continue
    return sorted(listed, key=lambda item: item[0])


def is_redirect(path: Path, mode: int) -> bool:
    """Tells whether a path with lstat mode `mode` is a symlink or a Windows junction.

    Python 3.12 stopped reporting a junction as a symlink, so a junction needs its own check.
    """
    return stat.S_ISLNK(mode) or os.path.isjunction(path)


def stat_info(path: Path) -> os.stat_result | None:
    """Returns the stat result of `path`, following links, or None when it or a parent is absent.

    Args:
        path: Path to look up; a parent that is a file counts as absent.
    """
    try:
        return path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None


def _identity(info: os.stat_result, path: Path) -> tuple[int, int] | str:
    """Names the file a stat result is of: its device and inode, else its resolved path.

    A file system that reports inode 0 proves nothing by it, so the resolved, case-folded path
    names the file there instead.
    """
    if info.st_ino == 0:
        return os.path.normcase(str(path.resolve()))
    return (info.st_dev, info.st_ino)


def existing_ancestor(path: Path) -> tuple[Path, tuple[str, ...]]:
    """Splits a path into its deepest existing ancestor, resolved, and the names below it.

    The file system walks the existing part, so its symlinks and `..` land where they lead;
    the names below it are returned as spelled, since nothing on disk gives them meaning yet.

    Args:
        path: Path that may not exist yet.

    Returns:
        ancestor: Deepest ancestor of `path`, `path` itself included, that exists, resolved.
        tail: Names under `ancestor` that do not exist yet, as spelled in `path`.

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as root:
    ...     ancestor, tail = existing_ancestor(Path(root) / "a" / "b")
    ...     ancestor == Path(root).resolve(), tail
    (True, ('a', 'b'))
    """
    absolute = path.absolute()
    for depth, candidate in enumerate((absolute, *absolute.parents)):
        if stat_info(candidate) is not None:
            return candidate.resolve(strict=True), absolute.parts[len(absolute.parts) - depth :]
    return Path(absolute.anchor), absolute.parts[1:]


def lies_within(path: Path, folder: Path) -> bool:
    """Tells whether `path` is `folder` or lies under it, comparing files, never spellings.

    A name in another case, another Unicode normalization, through a symlink or through `..`
    still names the same folder, so each existing ancestor of `path`, `path` itself included, is
    compared with `folder` by device and inode.

    Args:
        path: Path that may not exist yet.
        folder: Existing folder.

    Returns:
        is_within: True when an existing ancestor of `path`, or `path` itself, is `folder`.

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as root:
    ...     inside = lies_within(Path(root) / "a" / "b", Path(root))
    ...     inside, lies_within(Path(root), Path(root) / "a")
    (True, False)
    """
    folder_info = stat_info(folder)
    if folder_info is None:
        return False
    wanted = _identity(folder_info, folder)
    absolute = path.absolute()
    for candidate in (absolute, *absolute.parents):
        info = stat_info(candidate)
        if info is not None and _identity(info, candidate) == wanted:
            return True
    return False


def is_own_file(info: os.stat_result) -> bool:
    """Tells whether the current user owns a file; True where the system has no POSIX owners.

    Only a file's owner may set its times, so a hard link to another user's file could never
    be freshened by a later commit that reuses it.

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     is_own_file(Path(folder).stat())
    True
    """
    return not hasattr(os, "geteuid") or info.st_uid == os.geteuid()
