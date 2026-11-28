#!/usr/bin/env python3

"""
test_folder_temps.py --- tests temp files a writer leaves beside the file it publishes by rename

A writer without hard links fills a temp file in the folder of the file it publishes, then
renames it into place. A writer that stops first leaves the temp file in the root, a show folder,
`log/`, `records/` or `objects/`, where reads, fsck and gc must treat it as a writer's temp file.

Contains:
    test_regression_root_holding_a_writers_temp_file_is_current: reads a root holding only a temp
        file beside `tmp/` as an empty layout-2 root
    test_fsck_reports_temp_files_in_every_folder_a_writer_publishes_to: lists old ones at `at`,
        every one without it, and passes
    test_fsck_reports_a_temp_named_entry_that_is_no_file: reports a folder with a temp name as
        unknown
    test_gc_removes_old_temp_files_in_every_folder_a_writer_publishes_to: removes them, keeps
        young ones, and leaves every revision loading
    test_regression_gc_leaves_the_temp_files_of_a_skipped_show: keeps every file of a show with
        a failing finding, its temp files included, and still cleans a healthy show
"""

from datetime import timedelta
from pathlib import Path

import pytest

from e8s.core.error_codes import ErrorCode
from e8s.core.errors import StorageError
from e8s.show.durable_io import TEMP_PREFIX
from e8s.show.file_backend import FileBackend
from e8s.show.fsck import fsck
from e8s.show.gc import gc
from e8s.show.layout import CURRENT_LAYOUT, TEMP_DIR, read_layout
from tests.fixtures.fsck_repos import (
    AT,
    DAY,
    OTHER_ID,
    SHOW_ID,
    age_by,
    codes,
    landed_revisions,
    relative,
    show_path,
)

pytestmark = pytest.mark.usefixtures("no_reread_pauses")

SECOND = timedelta(seconds=1)
LEFT = b"left by a stopped writer"


def _publish_folders(root: Path) -> list[Path]:
    """Lists every folder a commit publishes a file to: root, show folder and its subfolders."""
    folder = show_path(root)
    return [root, folder, folder / "log", folder / "records", folder / "objects"]


def _temps(root: Path, name: str, by: timedelta) -> list[Path]:
    """Leaves one temp file in each folder a commit publishes to, last modified `by` before AT."""
    temps = [folder / f"{TEMP_PREFIX}{name}" for folder in _publish_folders(root)]
    for temp in temps:
        temp.write_bytes(LEFT)
        age_by(temp, by)
    return temps


def test_regression_root_holding_a_writers_temp_file_is_current(tmp_path: Path) -> None:
    (tmp_path / TEMP_DIR).mkdir()
    (tmp_path / f"{TEMP_PREFIX}layout").write_bytes(b"")
    assert read_layout(tmp_path) == CURRENT_LAYOUT
    assert fsck(tmp_path).ok
    (tmp_path / f"{TEMP_PREFIX}layout").unlink()
    (tmp_path / f"{TEMP_PREFIX}layout").mkdir()
    with pytest.raises(StorageError) as caught:
        read_layout(tmp_path)
    assert caught.value.code == ErrorCode.CORRUPT


def test_fsck_reports_temp_files_in_every_folder_a_writer_publishes_to(tmp_path: Path) -> None:
    landed_revisions(tmp_path, 2)
    old = _temps(tmp_path, "old", DAY + SECOND)
    young = _temps(tmp_path, "young", DAY - SECOND)
    report = fsck(tmp_path, at=AT)
    assert report.ok, report.findings
    expected_old = sorted(("STALE_TEMP", relative(tmp_path, temp)) for temp in old)
    assert sorted(codes(tmp_path, at=AT)) == expected_old
    every = sorted(("STALE_TEMP", relative(tmp_path, temp)) for temp in [*old, *young])
    assert sorted(codes(tmp_path)) == every
    assert fsck(tmp_path).ok


def test_fsck_reports_a_temp_named_entry_that_is_no_file(tmp_path: Path) -> None:
    landed_revisions(tmp_path, 1)
    folders = [folder / f"{TEMP_PREFIX}folder" for folder in _publish_folders(tmp_path)]
    for folder in folders:
        folder.mkdir()
    report = fsck(tmp_path)
    assert {(item.code, item.path) for item in report.findings} == {
        ("UNKNOWN_FILE", relative(tmp_path, folder)) for folder in folders
    }
    assert not report.ok


def test_gc_removes_old_temp_files_in_every_folder_a_writer_publishes_to(tmp_path: Path) -> None:
    landed = landed_revisions(tmp_path, 2)
    old = _temps(tmp_path, "old", DAY + SECOND)
    young = _temps(tmp_path, "young", DAY - SECOND)
    dry = gc(tmp_path, at=AT)
    assert dry.removed == tuple(sorted(relative(tmp_path, temp) for temp in old))
    assert all(temp.exists() for temp in old)
    report = gc(tmp_path, at=AT, confirm=True)
    assert report.removed == dry.removed
    assert report.bytes_freed == len(LEFT) * len(old)
    assert report.skipped == ()
    assert not any(temp.exists() for temp in old)
    assert all(temp.read_bytes() == LEFT for temp in young)
    assert fsck(tmp_path, at=AT).findings == ()
    assert FileBackend(tmp_path).log(SHOW_ID) == landed


def test_regression_gc_leaves_the_temp_files_of_a_skipped_show(tmp_path: Path) -> None:
    landed_revisions(tmp_path, 1)
    landed_revisions(tmp_path, 1, OTHER_ID)
    healthy = show_path(tmp_path) / "records" / f"{TEMP_PREFIX}old"
    skipped = show_path(tmp_path, OTHER_ID) / "records" / f"{TEMP_PREFIX}old"
    stray = show_path(tmp_path, OTHER_ID) / "records" / "stray.txt"
    for path in (healthy, skipped, stray):
        path.write_bytes(LEFT)
        age_by(path, DAY + SECOND)
    expected_skipped = (
        (
            relative(tmp_path, show_path(tmp_path, OTHER_ID)),
            "fsck finds UNKNOWN_FILE; run fsck(root)",
        ),
    )
    for confirm in (False, True):
        report = gc(tmp_path, at=AT, confirm=confirm)
        assert report.removed == (relative(tmp_path, healthy),)
        assert report.skipped == expected_skipped
    assert not healthy.exists()
    assert skipped.read_bytes() == LEFT
    assert stray.read_bytes() == LEFT
