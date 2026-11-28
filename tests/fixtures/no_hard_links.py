#!/usr/bin/env python3

"""
no_hard_links.py --- makes the file system look like one without hard links or exclusive renames

Contains:
    refuse_hard_links(): makes every hard link fail with EPERM, as on exFAT
    refuse_exclusive_renames(): reports every exclusive rename as unavailable, so commits create
        files in place
"""

import errno
import os
from pathlib import Path

import pytest

from e8s.show import exclusive_rename


def refuse_hard_links(monkeypatch: pytest.MonkeyPatch) -> None:
    """Makes every hard link fail with EPERM, which commits read as a file system without them."""

    def refuse(_source: str | Path, _target: str | Path, **_options: object) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", refuse)


def refuse_exclusive_renames(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reports every exclusive rename as unavailable, as on a system that has none.

    Combined with refuse_hard_links(), commits fall back to creating each file in place.
    """

    def unavailable(_source: Path, _target: Path, **_options: object) -> None:
        return None

    monkeypatch.setattr(exclusive_rename, "rename_new", unavailable)
