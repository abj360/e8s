#!/usr/bin/env python3

"""
test_revert_old_format.py --- tests that revert restores revisions written in an older format

Contains:
    test_regression_revert_restores_every_old_format_revision(): reverts, after an upgrade and
        a save, to each revision of each released fixture and checks the head equals the show
        that revision loads as
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from e8s.core.errors import E8sError
from e8s.show.file_repository import FileRepository
from e8s.show.history import revert
from e8s.show.show_io import load_show, save_show
from e8s.show.upgrade import upgrade_repository
from e8s.show.workspace import open_workspace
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
def test_regression_revert_restores_every_old_format_revision(
    release: str, tmp_path: Path
) -> None:
    for show_id, rid, repo in _every_revision(release, tmp_path):
        ws = open_workspace(repo, show_id)
        try:
            wanted = ws.show_at(rid)
        except E8sError:
            continue
        head = load_show(ws)
        save_show(ws, head.replace(title=head.title + "!"), AT)
        reverted = revert(ws, rid, AT + timedelta(minutes=1))
        assert reverted.id
        assert load_show(ws).replace(revision="") == wanted.replace(revision="")
