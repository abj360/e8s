#!/usr/bin/env python3

"""
test_revert_old_format.py --- tests that revert restores revisions written in an older format

Contains:
    test_regression_revert_to_an_old_format_revision_reads_no_render_blobs(): reverts to a
        v1 revision without reading a render stored beside it
    test_regression_revert_restores_every_old_format_revision(): reverts, after an upgrade and
        a save, to each revision of each released fixture and checks the head equals the show
        that revision loads as
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from e8s.show.blob_digests import blob_digest
from e8s.show.documents import migrated_view
from e8s.show.file_repository import FileRepository
from e8s.show.fsck import fsck
from e8s.show.history import revert
from e8s.show.history_models import Revision
from e8s.show.show_io import load_show, save_show
from e8s.show.upgrade import upgrade_repository
from e8s.show.workspace import open_workspace
from tests.fixtures.layout1 import append_layout1
from tests.fixtures.upgrade_repos import copied

AT = datetime(2026, 11, 30, tzinfo=UTC)
RELEASES = ("v0.1.1", "v0.2.0", "v0.3.0", "v0.4.0")


def _every_revision(release: str, tmp_path: Path) -> list[tuple[str, str, FileRepository]]:
    source = copied(tmp_path, release)
    target = tmp_path / "new"
    upgrade_repository(source, target)
    repo = FileRepository(target)
    return [(show, r.id, repo) for show in repo.shows() for r in repo.revisions(show)]


@pytest.mark.parametrize("release", RELEASES)
def test_regression_revert_restores_every_old_format_revision(release: str, tmp_path: Path) -> None:
    for show_id, rid, repo in _every_revision(release, tmp_path):
        ws = open_workspace(repo, show_id)
        wanted = ws.show_at(rid)
        assert wanted is not None
        head = load_show(ws)
        save_show(ws, head.replace(title=head.title + "!"), AT)
        reverted = revert(ws, rid, AT + timedelta(minutes=1))
        assert dict(ws.tree_at(reverted.id)) == dict(migrated_view(ws.tree_at(rid)))
        assert fsck(repo.root).ok
        assert revert(ws, rid, AT + timedelta(minutes=2)).id == reverted.id
        assert load_show(ws).replace(revision="") == wanted.replace(revision="")


def test_regression_revert_to_an_old_format_revision_reads_no_render_blobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = copied(tmp_path, "v0.1.1")
    show_dir = next(p for p in source.iterdir() if p.is_dir())
    last = "root"
    while (show_dir / "next" / last).exists():
        last = (show_dir / "next" / last).read_text()
    tree = dict(json.loads((show_dir / "trees" / f"{last}.json").read_text())["tree"])
    big = b"render-bytes" * 100
    tree["/renders/big.bin"] = blob_digest(big)
    old = Revision(id=blob_digest(last.encode()), parent=last, at=AT, changed=("/renders/big.bin",))
    append_layout1(source, show_dir.name, old, tree, {blob_digest(big): big})
    upgrade_repository(source, tmp_path / "new")
    repo = FileRepository(tmp_path / "new")
    show_id = repo.shows()[0]
    ws = open_workspace(repo, show_id)
    save_show(ws, load_show(ws).replace(title="edited"), AT + timedelta(minutes=1))
    reads: list[str] = []
    files = FileRepository(tmp_path / "new")
    cold = open_workspace(files, show_id)
    real_blob = files.backend.blob

    def counting(show: str, digest: str) -> bytes:
        reads.append(digest)
        return real_blob(show, digest)

    monkeypatch.setattr(files.backend, "blob", counting)
    revert(cold, old.id, AT + timedelta(minutes=2))
    assert reads
    assert blob_digest(big) not in reads
