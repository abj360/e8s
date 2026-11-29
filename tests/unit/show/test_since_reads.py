#!/usr/bin/env python3

"""
test_since_reads.py --- tests the readers that list revisions after one: one log read, one error

Contains:
    test_regression_a_since_landing_after_the_log_read_is_unknown: raises UnknownRefError, not a
        bare ValueError, when `since` landed after events_since or changelog read the log
    test_an_unknown_since_names_close_matches: raises the log lookup's error with close matches
    test_since_reads_read_the_log_once: reads revisions() once and get_revision never
"""

from collections.abc import Callable
from datetime import UTC, datetime

import pytest

from e8s.core.errors import UnknownRefError
from e8s.examples import two_set_show
from e8s.show.backend import unknown_revision_error
from e8s.show.document_repository import DocumentRepository
from e8s.show.events import events_since
from e8s.show.history import changelog
from e8s.show.history_models import Revision
from e8s.show.memory_backend import _MemoryBackend
from e8s.show.show_io import save_show
from e8s.show.workspace import Workspace, open_workspace

AT = datetime(2026, 11, 11, 12, 0, tzinfo=UTC)
LATER = datetime(2026, 11, 11, 12, 5, tzinfo=UTC)
SHOW_ID = "show_1"
RENDER = "/renders/a.txt"

type SinceReader = Callable[[Workspace, str], object]

READERS: dict[str, SinceReader] = {"events_since": events_since, "changelog": changelog}


class _CountingRepository(DocumentRepository):
    """Counts log reads and revision lookups; can serve a log read before the newest landed.

    Attributes:
        log_reads: Calls to revisions().
        lookups: Calls to get_revision().
        is_stale: Leaves the newest revision out of revisions(), as a read made just before it
            landed would.
    """

    def __init__(self) -> None:
        super().__init__(_MemoryBackend())
        self.log_reads = 0
        self.lookups = 0
        self.is_stale = False

    def revisions(self, show_id: str) -> list[Revision]:
        self.log_reads += 1
        log = super().revisions(show_id)
        return log[:-1] if self.is_stale else log

    def get_revision(self, show_id: str, revision_id: str) -> Revision:
        self.lookups += 1
        return super().get_revision(show_id, revision_id)


def _two_revisions() -> tuple[_CountingRepository, list[str]]:
    repo = _CountingRepository()
    first = save_show(open_workspace(repo, SHOW_ID), two_set_show(), AT)
    second = repo.transaction(SHOW_ID, {RENDER: b"x"}, expected_revision=first.id, at=LATER)
    return repo, [first.id, second.id]


@pytest.mark.parametrize("reader", sorted(READERS))
def test_regression_a_since_landing_after_the_log_read_is_unknown(reader: str) -> None:
    repo, ids = _two_revisions()
    repo.is_stale = True
    with pytest.raises(UnknownRefError) as caught:
        READERS[reader](open_workspace(repo, SHOW_ID), ids[-1])
    assert caught.value.context == {"show": SHOW_ID, "revision": ids[-1]}


@pytest.mark.parametrize("reader", sorted(READERS))
def test_an_unknown_since_names_close_matches(reader: str) -> None:
    repo, ids = _two_revisions()
    near = ids[0][:-1] + ("0" if ids[0][-1] != "0" else "1")
    with pytest.raises(UnknownRefError) as caught:
        READERS[reader](open_workspace(repo, SHOW_ID), near)
    assert caught.value.hint == unknown_revision_error(SHOW_ID, near, ids).hint


@pytest.mark.parametrize("reader", sorted(READERS))
def test_since_reads_read_the_log_once(reader: str) -> None:
    repo, ids = _two_revisions()
    repo.log_reads = repo.lookups = 0
    READERS[reader](open_workspace(repo, SHOW_ID), ids[0])
    assert (repo.log_reads, repo.lookups) == (1, 0)
