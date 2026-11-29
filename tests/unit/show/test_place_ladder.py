#!/usr/bin/env python3

"""
test_place_ladder.py --- tests how commits place files where the file system cannot hard-link

Hard links are refused as exFAT refuses them. The placer then fills a temp file beside each
name, flushes it, renames it into place with a rename that never replaces a name, and flushes
the folder; only where every exclusive rename is refused too does it create files in place.

Contains:
    test_probe_ladder_picks_links_then_renames_then_creates: picks the first way that works and
        leaves nothing in the temp folder
    test_exclusive_renames_are_probed_once_per_backend: probes on a backend's first commit only
    test_rename_probe_refused_for_another_reason_fails_closed: raises IO, leaves nothing in tmp/
        and no layout file, rather than falling to in-place creates
    test_commit_without_hard_links_publishes_every_file_whole: renames the layout file, manifest,
        blobs, record and slot into place, each whole, and creates nothing in place
    test_rename_follows_the_temp_flush_and_precedes_the_folder_flush: keeps the flush order of a
        commit point
    test_taken_name_keeps_the_existing_file_and_removes_the_temp: places once, then reports the
        name taken and leaves no temp file
    test_rename_refused_after_the_probe_falls_back_to_exclusive_create: moves the placer down to
        in-place creates and lands every commit
    test_commit_without_any_exclusive_rename_creates_in_place: creates files in place, as before
"""

import errno
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from e8s.core.canonical import jcs
from e8s.core.errors import StorageError
from e8s.show import durable_io, exclusive_rename
from e8s.show.backend import digest
from e8s.show.commit_writes import FilePlacer, PlaceMode, probed_mode
from e8s.show.document_repository import revision_id
from e8s.show.durable_io import TEMP_PREFIX
from e8s.show.file_backend import FileBackend
from e8s.show.fsck import fsck
from e8s.show.history_models import Revision
from e8s.show.layout import TEMP_DIR, read_layout
from e8s.show.show_folders import show_folder
from tests.fixtures.no_hard_links import refuse_exclusive_renames, refuse_hard_links

AT = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
SHOW_ID = "ladder"
RENDER = "/renders/a.txt"
COMMITS = 3
RENAME = "rename"
FLUSH = "flush"
FOLDER = "folder"


def _change(parent: str, n: int) -> tuple[Revision, dict[str, str], dict[str, bytes]]:
    data = f"render {n}".encode()
    tree = {RENDER: digest(data)}
    revision = Revision(id=revision_id(parent, AT, tree), parent=parent, at=AT, changed=(RENDER,))
    return revision, tree, {digest(data): data}


def _landed(root: Path, count: int) -> list[Revision]:
    backend, landed, parent = FileBackend(root), list[Revision](), ""
    for n in range(count):
        revision, tree, blobs = _change(parent, n)
        backend.commit(SHOW_ID, revision, tree, blobs)
        landed.append(revision)
        parent = revision.id
    return landed


def _no_in_place_creates(monkeypatch: pytest.MonkeyPatch) -> None:
    def create_new(target: Path, _data: bytes) -> bool:
        raise AssertionError(f"created in place: {target}")

    monkeypatch.setattr(durable_io, "create_new", create_new)


def _temps(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob(f"{TEMP_PREFIX}*"))


def test_probe_ladder_picks_links_then_renames_then_creates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert probed_mode(tmp_path, SHOW_ID) is PlaceMode.LINK
    refuse_hard_links(monkeypatch)
    assert probed_mode(tmp_path, SHOW_ID) is PlaceMode.RENAME
    refuse_exclusive_renames(monkeypatch)
    assert probed_mode(tmp_path, SHOW_ID) is PlaceMode.CREATE
    assert list(tmp_path.iterdir()) == []


def test_exclusive_renames_are_probed_once_per_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refuse_hard_links(monkeypatch)
    probes: list[Path] = []
    real_rename = exclusive_rename.rename_new

    def rename_new(source: Path, target: Path) -> bool | None:
        if target.parent == tmp_path / TEMP_DIR:
            probes.append(target)
        return real_rename(source, target)

    monkeypatch.setattr(exclusive_rename, "rename_new", rename_new)
    landed = _landed(tmp_path, COMMITS)
    assert len(probes) == 1
    revision, tree, blobs = _change(landed[-1].id, COMMITS)
    FileBackend(tmp_path).commit(SHOW_ID, revision, tree, blobs)
    assert len(probes) == 2
    assert _temps(tmp_path) == []


def test_rename_probe_refused_for_another_reason_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refuse_hard_links(monkeypatch)

    def forbidden(source: Path, target: Path) -> bool | None:
        raise PermissionError(
            errno.EPERM, "Operation not permitted", str(source), None, str(target)
        )

    monkeypatch.setattr(exclusive_rename, "rename_new", forbidden)
    revision, tree, blobs = _change("", 0)
    with pytest.raises(StorageError) as caught:
        FileBackend(tmp_path).commit(SHOW_ID, revision, tree, blobs)
    assert caught.value.code == "IO"
    assert caught.value.context["errno"] == errno.EPERM
    assert list((tmp_path / "tmp").iterdir()) == []
    assert not (tmp_path / "layout.json").exists()


def test_commit_without_hard_links_publishes_every_file_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refuse_hard_links(monkeypatch)
    _no_in_place_creates(monkeypatch)
    published: dict[str, bytes] = {}
    real_rename = exclusive_rename.rename_new

    def rename_new(source: Path, target: Path) -> bool | None:
        assert source.parent == target.parent
        assert source.name.startswith(TEMP_PREFIX)
        is_renamed = real_rename(source, target)
        if is_renamed and target.parent != tmp_path / TEMP_DIR:
            published[f"{target.parent.name}/{target.name}"] = target.read_bytes()
        return is_renamed

    monkeypatch.setattr(exclusive_rename, "rename_new", rename_new)
    landed = _landed(tmp_path, COMMITS)
    assert FileBackend(tmp_path).log(SHOW_ID) == landed
    assert read_layout(tmp_path) == 2
    expected = {f"{tmp_path.name}/layout.json", f"{show_folder(SHOW_ID)}/show.json"}
    for seq, revision in enumerate(landed, start=1):
        expected.add(f"log/{seq:012d}")
        expected.add(f"records/{revision.id}.json")
        expected.add(f"objects/{digest(f'render {seq - 1}'.encode())}")
    assert set(published) == expected
    for seq, revision in enumerate(landed, start=1):
        assert published[f"log/{seq:012d}"] == jcs(revision.to_json()) + b"\n"
    for name, data in published.items():
        if name.startswith("objects/"):
            assert digest(data) == name.removeprefix("objects/")
    assert _temps(tmp_path) == []
    assert fsck(tmp_path).findings == ()


def test_rename_follows_the_temp_flush_and_precedes_the_folder_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refuse_hard_links(monkeypatch)
    calls: list[tuple[str, str]] = []
    flushed: set[tuple[int, int]] = set()
    real_rename, real_flush_file = exclusive_rename.rename_new, durable_io.flush_file
    real_flush_directory = durable_io.flush_directory

    def flush_file(descriptor: int) -> None:
        info = os.fstat(descriptor)
        flushed.add((info.st_dev, info.st_ino))
        real_flush_file(descriptor)

    def rename_new(source: Path, target: Path) -> bool | None:
        info = source.stat()
        assert (info.st_dev, info.st_ino) in flushed, target
        calls.append((RENAME, str(target)))
        return real_rename(source, target)

    def flush_directory(
        path: Path, *, is_commit_point: bool = False, follows_links: bool = False
    ) -> None:
        calls.append((FOLDER, str(path)))
        real_flush_directory(path, is_commit_point=is_commit_point, follows_links=follows_links)

    monkeypatch.setattr(durable_io, "flush_file", flush_file)
    monkeypatch.setattr(exclusive_rename, "rename_new", rename_new)
    monkeypatch.setattr(durable_io, "flush_directory", flush_directory)
    _landed(tmp_path, 1)
    renames = [index for index, (kind, _) in enumerate(calls) if kind == RENAME]
    temp_folder = tmp_path / TEMP_DIR
    published = [
        calls[index][1] for index in renames if Path(calls[index][1]).parent != temp_folder
    ]
    assert len(published) == 5
    for index in renames:
        target = Path(calls[index][1])
        if target.parent == temp_folder:
            continue
        later = [Path(path) for kind, path in calls[index + 1 :] if kind == FOLDER]
        assert target.parent in later, target


def test_taken_name_keeps_the_existing_file_and_removes_the_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refuse_hard_links(monkeypatch)
    _no_in_place_creates(monkeypatch)
    (tmp_path / "tmp").mkdir()
    placer = FilePlacer(tmp_path / "tmp")
    target = tmp_path / "file"
    assert placer.place(SHOW_ID, target, b"first") is True
    assert placer.place(SHOW_ID, target, b"second") is False
    assert target.read_bytes() == b"first"
    assert _temps(tmp_path) == []


def test_rename_refused_after_the_probe_falls_back_to_exclusive_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refuse_hard_links(monkeypatch)
    real_rename = exclusive_rename.rename_new
    tried: list[str] = []

    def rename_inside_tmp_only(source: Path, target: Path) -> bool | None:
        tried.append(target.parent.name)
        return real_rename(source, target) if target.parent == tmp_path / TEMP_DIR else None

    monkeypatch.setattr(exclusive_rename, "rename_new", rename_inside_tmp_only)
    landed = _landed(tmp_path, COMMITS)
    assert tried == ["tmp", tmp_path.name]
    assert FileBackend(tmp_path).log(SHOW_ID) == landed
    assert read_layout(tmp_path) == 2
    assert _temps(tmp_path) == []
    assert fsck(tmp_path).findings == ()


def test_commit_without_any_exclusive_rename_creates_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refuse_hard_links(monkeypatch)
    refuse_exclusive_renames(monkeypatch)
    created: list[str] = []
    real_create = durable_io.create_new

    def create_new(target: Path, data: bytes) -> bool:
        created.append(target.parent.name)
        return real_create(target, data)

    monkeypatch.setattr(durable_io, "create_new", create_new)
    landed = _landed(tmp_path, COMMITS)
    assert FileBackend(tmp_path).log(SHOW_ID) == landed
    assert created.count("log") == COMMITS
    assert _temps(tmp_path) == []
