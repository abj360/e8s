#!/usr/bin/env python3

"""
durable_reads_reference.py --- the capped opens as written before their descriptor fix, as an oracle

The library's opens close each descriptor exactly once. These functions keep the earlier form,
which refused and opened the same files, so tests can compare every refusal and every success with
it. They look up the library's own open helper at call time, so a test's swap applies to both.

Contains:
    opened_capped(): opens a regular file of at most a given size, as the earlier form did
    open_regular(): opens a file only if its descriptor is a regular file, as the earlier form did
"""

import os
import stat
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

from e8s.show import durable_reads, file_compare


def opened_capped(
    path: Path, kind: str, cap: int, fail: Callable[[Path, str], Exception]
) -> BinaryIO:
    """Opens a regular file of at most `cap` bytes, closing the descriptor on any exception."""
    mode = path.lstat().st_mode
    if stat.S_ISLNK(mode):
        raise fail(path, "file is a symbolic link")
    if not stat.S_ISREG(mode):
        raise fail(path, "file is missing or not a regular file")
    descriptor = durable_reads._open_no_follow(path, fail)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise fail(path, "file is missing or not a regular file")
        if info.st_size > cap:
            raise fail(path, f"{kind} is larger than {cap} bytes")
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


def open_regular(path: Path) -> BinaryIO | None:
    """Opens a file only if its descriptor is a regular file, wrapping it after the check."""
    descriptor = durable_reads._open_no_follow(path, file_compare._refused)
    is_regular = False
    try:
        is_regular = stat.S_ISREG(os.fstat(descriptor).st_mode)
    finally:
        if not is_regular:
            os.close(descriptor)
    return os.fdopen(descriptor, "rb") if is_regular else None
