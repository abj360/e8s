"""
file_compare.py --- tells stored files apart: by their lstat identity, and by their bytes in pieces

Contains:
    COMPARE_PIECE_BYTES: sets how many bytes of each file one step of a comparison reads
    moved_file_identity(): returns the lstat fields a move keeps: device, inode, size, mtime
    file_identity(): returns the lstat fields that tell a file and its state apart
    is_same_file(): tells whether two lstat results show one file in one state
    has_same_bytes(): tells whether two regular files hold the same bytes, reading in pieces
    file_pieces(): yields the bytes of an open file a piece at a time, up to a size
"""

import os
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from e8s.show import durable_reads

# Two files up to BLOB_MAX_BYTES each are compared a mebibyte at a time, never held whole.
COMPARE_PIECE_BYTES = 2**20


class _RefusedError(Exception):
    """Marks a file a comparison will not open: a link, or not a regular file."""


def _refused(_path: Path, _reason: str) -> _RefusedError:
    """Builds the refusal of a link found when a comparison opens a file."""
    return _RefusedError()


class _NotRegularError(Exception):
    """Marks an opened descriptor that is not a regular file, which a comparison never reads."""


def _require_regular(info: os.stat_result) -> None:
    """Refuses an opened descriptor whose fstat result is not a regular file."""
    if not stat.S_ISREG(info.st_mode):
        raise _NotRegularError


def moved_file_identity(info: os.stat_result) -> tuple[int, int, int, int]:
    """Returns what a move keeps of a file and its state: device, inode, size, modification time.

    A link, unlink or rename sets the file's change time on POSIX, so this leaves it out.
    """
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def file_identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    """Returns what tells a file and its state apart: moved_file_identity() and the change time.

    A file system may give a freed inode to the next file it creates, so the inode never proves
    alone that a name still holds the file it held. A replacement or a write changes the size or
    a time; on POSIX the change time moves even where a writer sets the modification time back.
    On Windows st_ctime is the creation time, which NTFS may carry over to a file created under
    a name just freed, so there the size and modification time carry the check, and NTFS does
    not soon give a freed file ID to another file.
    """
    return (*moved_file_identity(info), info.st_ctime_ns)


def is_same_file(first: os.stat_result, second: os.stat_result) -> bool:
    """Tells whether two lstat results show one file in one state, by file_identity().

    Python documents st_ino as unique only when non-zero; where a file system reports 0, the
    device, size and times must still all match, and a result with 0 never matches one without.

    It answers whether a name still holds the file an earlier lookup saw, never whether two files
    hold the same bytes: a reused inode and a coarse clock (Windows) let two files written
    moments apart match in every field. Ask has_same_bytes() about content, and never remove a
    file on this answer alone: a file a writer places is fresh, so an age check must hold too.
    """
    return file_identity(first) == file_identity(second)


def _open_regular(path: Path) -> BinaryIO | None:
    """Opens a file for reading only if its descriptor is a regular file; else answers None.

    A folder, FIFO or device swapped in after the lookup is refused by the descriptor's own
    mode, and its descriptor closed, before any file object is built for it.
    """
    try:
        return durable_reads.opened_checked(path, _refused, _require_regular)
    except _NotRegularError:
        return None


def _pieces_match(first: BinaryIO, second: BinaryIO) -> bool:
    """Tells whether two open files hold the same bytes, reading COMPARE_PIECE_BYTES at a time."""
    while True:
        piece = first.read(COMPARE_PIECE_BYTES)
        if piece != second.read(COMPARE_PIECE_BYTES):
            return False
        if not piece:
            return True


def has_same_bytes(first: Path, second: Path) -> bool:
    """Tells whether two regular files hold the same bytes, comparing them a piece at a time.

    Only the bytes answer "same", even for one file under two names. Metadata answers only
    "different": files of different sizes differ. A device, inode, size and times never prove
    equal bytes, since a reused inode and a coarse clock (Windows) let two files written moments
    apart match in every field, and some file systems (FUSE pass-through, shares spanning several
    disks) give two different files one device and inode even while both are open. A link, a
    folder, a missing file or a file swapped for one of those after the lookup never matches. At
    most COMPARE_PIECE_BYTES of each file are in memory at once.

    Args:
        first: One file.
        second: The other file.

    Returns:
        is_same: True only when both are regular files with equal bytes.

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     a, b = Path(folder) / "a", Path(folder) / "b"
    ...     _ = a.write_bytes(b"x"), b.write_bytes(b"x")
    ...     has_same_bytes(a, b)
    True
    """
    infos = [durable_reads.lstat_info("", path) for path in (first, second)]
    if not all(info is not None and stat.S_ISREG(info.st_mode) for info in infos):
        return False
    one, other = (info for info in infos if info is not None)
    if one.st_size != other.st_size:
        return False
    try:
        left = _open_regular(first)
        if left is None:
            return False
        with left:
            right = _open_regular(second)
            if right is None:
                return False
            with right:
                return _pieces_match(left, right)
    except (_RefusedError, FileNotFoundError):
        return False


def file_pieces(handle: BinaryIO, size: int) -> Iterator[bytes]:
    """Yields the first `size` bytes of an open file, COMPARE_PIECE_BYTES at a time.

    A file that is shorter yields what it holds; bytes past `size` are never read, so memory and
    time stay bounded however the file changes while it is read.

    Args:
        handle: File open for reading.
        size: Most bytes to read.

    Returns:
        pieces: The bytes in order, each piece at most COMPARE_PIECE_BYTES long.

    >>> import io
    >>> list(file_pieces(io.BytesIO(b"abc"), 2))
    [b'ab']
    """
    left = size
    while left > 0:
        piece = handle.read(min(COMPARE_PIECE_BYTES, left))
        if not piece:
            return
        left -= len(piece)
        yield piece
