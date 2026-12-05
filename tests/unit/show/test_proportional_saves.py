#!/usr/bin/env python3

"""
test_proportional_saves.py --- counts the work a one-spot save does, which must not grow with the
number of sets

Each test stores a seeded show, loads it through a workspace, moves one spot and saves, counting
calls into the passes that once walked the whole show. The same bound must hold at 12 and at 120
sets: the counts follow the documents the save changes, not the show.

Contains:
    test_regression_commit_check_decodes_only_the_changed_sets: counts decoded documents and
        whole-show checks in the commit check of a one-spot save
"""

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from functools import wraps

import pytest

from e8s.show import integrity
from e8s.show.decode_cache import DecodeCache
from e8s.show.memory_backend import InMemoryRepository
from e8s.show.show_io import load_show, save_show
from e8s.show.workspace import open_workspace
from tests.fixtures.generators import seeded_show
from tests.fixtures.reopened_saves import moved_spot

AT = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
STEP = timedelta(minutes=1)
SHOW_ID = "proportional"
SEED = 11
SIZES = [(6, 12), (40, 120)]
EDITED_SET = "7"
# Per changed set: its new set.json entry and its forms in the commit check, and its base set.json
# entry in the stale-form check of the save. Besides them: show.json's format check, and show.json
# read once for the base's set keys.
DECODES_PER_CHANGED_SET = 3
EXTRA_DECODES = 2


@contextmanager
def _counting(
    monkeypatch: pytest.MonkeyPatch, targets: dict[str, tuple[object, str]]
) -> Iterator[Counter[str]]:
    """Counts the calls of each named attribute while the context is open."""
    counts: Counter[str] = Counter()
    for name, (owner, attribute) in targets.items():
        original = getattr(owner, attribute)

        def counted(
            *args: object,
            _name: str = name,
            _original: Callable[..., object] = original,
            **kwargs: object,
        ) -> object:
            counts[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(owner, attribute, wraps(original)(counted))
    yield counts
    monkeypatch.undo()


def _one_spot_save(spots: int, sets: int, monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    """Stores a seeded show, loads it, moves one spot and counts the calls the save makes."""
    repo = InMemoryRepository()
    save_show(open_workspace(repo, SHOW_ID), seeded_show(SEED, spots, sets), AT)
    ws = open_workspace(repo, SHOW_ID)
    loaded = load_show(ws)
    edited = moved_spot(loaded, EDITED_SET)
    targets = {
        "get_or_decode": (DecodeCache, "get_or_decode"),
        "decode_show": (integrity, "decode_show"),
        "require_storable": (integrity, "require_storable"),
        "require_no_orphans": (integrity, "_require_no_orphans"),
    }
    with _counting(monkeypatch, targets) as counts:
        saved = save_show(ws, edited, AT + STEP)
    counts["changed"] = len(saved.changed)
    return counts


@pytest.mark.parametrize(("spots", "sets"), SIZES)
def test_regression_commit_check_decodes_only_the_changed_sets(
    spots: int, sets: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts = _one_spot_save(spots, sets, monkeypatch)
    assert counts["changed"] == 1
    assert counts["decode_show"] == 0
    assert counts["require_storable"] == 0
    assert counts["require_no_orphans"] == 0
    assert counts["get_or_decode"] <= DECODES_PER_CHANGED_SET * counts["changed"] + EXTRA_DECODES
