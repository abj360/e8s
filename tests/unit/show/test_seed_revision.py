#!/usr/bin/env python3

"""
test_seed_revision.py --- tests that loading an older revision never loses a later restore

Contains:
    test_regression_restoring_a_set_from_an_older_revision_is_saved: a set taken from
        load_show_at of an older revision and put back into the head show lands as a new
        revision that a fresh workspace reads back as restored
"""

from datetime import UTC, datetime, timedelta

from e8s.examples import two_set_show
from e8s.show.changes import apply_change
from e8s.show.collab_models import CountsOp
from e8s.show.memory_backend import InMemoryRepository
from e8s.show.show_io import load_show, load_show_at, save_show
from e8s.show.workspace import open_workspace

SHOW_ID = "show_1"
AT = datetime(2026, 11, 29, tzinfo=UTC)
STEP = timedelta(minutes=5)
EDITED_SET = 1


def test_regression_restoring_a_set_from_an_older_revision_is_saved() -> None:
    repo = InMemoryRepository()
    ws = open_workspace(repo, SHOW_ID)
    first = save_show(ws, two_set_show(), AT)
    edited_counts = load_show(ws).sets[EDITED_SET].counts + 2
    edit = CountsOp(set_id=load_show(ws).sets[EDITED_SET].id, counts=edited_counts)
    second = save_show(ws, apply_change(load_show(ws), [edit]), AT + STEP)
    fresh = open_workspace(repo, SHOW_ID)
    head = load_show(fresh)
    old = load_show_at(fresh, first.id)
    assert old.sets[EDITED_SET] != head.sets[EDITED_SET]
    sets = (*head.sets[:EDITED_SET], old.sets[EDITED_SET], *head.sets[EDITED_SET + 1 :])
    restored = head.replace(sets=sets)
    third = save_show(fresh, restored, AT + 2 * STEP)
    assert third.id != second.id
    assert load_show(open_workspace(repo, SHOW_ID)).sets == restored.sets
