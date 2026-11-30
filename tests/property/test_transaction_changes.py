#!/usr/bin/env python3

"""
test_transaction_changes.py --- checks that a transaction lists exactly the paths it changed

A transaction compares only the paths its changes name, since every other path keeps its
digest. The property compares each revision's changed paths with a diff of the whole tree
before and after, over random writes, rewrites of the same bytes and deletes, present or not.

Contains:
    test_revision_lists_exactly_the_paths_whose_documents_differ: random transactions list the
        paths a whole-tree diff finds, and a transaction that changes nothing lands nothing
"""

from datetime import UTC, datetime, timedelta

from hypothesis import given
from hypothesis import strategies as st

from e8s.show.memory_backend import InMemoryRepository

SHOW_ID = "changes_show"
AT = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
STEP = timedelta(seconds=1)
PATHS = ("/renders/a.txt", "/renders/b.txt", "/exports/c.txt", "/lib/drafts/d.txt")
SEED_DOCUMENT = b"seed"

changes = st.dictionaries(
    st.sampled_from(PATHS), st.one_of(st.none(), st.sampled_from([b"x", b"y", SEED_DOCUMENT]))
)


@given(st.lists(changes, max_size=6))
def test_revision_lists_exactly_the_paths_whose_documents_differ(
    steps: list[dict[str, bytes | None]],
) -> None:
    repo = InMemoryRepository()
    head = repo.transaction(SHOW_ID, {PATHS[0]: SEED_DOCUMENT}, expected_revision="", at=AT)
    for n, step in enumerate(steps, start=1):
        before = dict(repo.documents(SHOW_ID, head.id))
        after = {**before, **{p: d for p, d in step.items() if d is not None}}
        for path in (p for p, d in step.items() if d is None):
            after.pop(path, None)
        expected = tuple(sorted(p for p in {*before, *after} if before.get(p) != after.get(p)))
        if not after:
            continue
        revision = repo.transaction(SHOW_ID, step, expected_revision=head.id, at=AT + STEP * n)
        if not expected:
            assert revision == head
            continue
        assert revision.changed == expected
        assert dict(repo.documents(SHOW_ID, revision.id)) == after
        head = revision
