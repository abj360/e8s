#!/usr/bin/env python3

"""
histories.py --- builds long revision histories by committing straight to a backend

Contains:
    HISTORY_PATH: names the path every built revision changes
    fill_history(): commits revisions that each delete one path, returning their IDs
"""

from collections.abc import Mapping
from datetime import datetime

from e8s.show import document_repository
from e8s.show.backend import RepositoryBackend
from e8s.show.history_models import Revision
from e8s.show.storage import ROOT_REVISION

HISTORY_PATH = "/a"


def fill_history(
    backend: RepositoryBackend,
    show_id: str,
    count: int,
    *,
    at: datetime,
    parent: str = ROOT_REVISION,
    tree: Mapping[str, str] | None = None,
) -> list[str]:
    """Commits `count` revisions that each delete HISTORY_PATH and keep `tree` as it is.

    No document is decoded and no blob is sent, so a thousand revisions land in about a second
    on files when flushes are skipped. The IDs depend only on `parent` and `at`: two shows filled
    from the root at the same time get the same IDs.

    Args:
        backend: Backend the revisions are committed to.
        show_id: Show written.
        count: Number of revisions to commit.
        at: Time stamp of every revision.
        parent: Revision the first one follows; the root revision starts a new show.
        tree: Tree every revision keeps; its blobs must already be stored for the show.

    Returns:
        ids: The new revisions' IDs, oldest first.
    """
    kept = dict(tree or {})
    ids: list[str] = []
    for _ in range(count):
        revision_id = document_repository.revision_id(parent, at, {HISTORY_PATH: None})
        revision = Revision(id=revision_id, parent=parent, at=at, changed=(HISTORY_PATH,))
        backend.commit(show_id, revision, kept, {})
        ids.append(revision.id)
        parent = revision.id
    return ids
