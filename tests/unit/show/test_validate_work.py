#!/usr/bin/env python3

"""
test_validate_work.py --- counts the work whole-show validation does per set and spot

Contains:
    test_regression_validate_show_lists_set_spots_independent_of_cast_size: lists each set's
        spots a fixed number of times per transition, however many spots the cast has
"""

from collections.abc import Callable

import pytest

from e8s.choreo.models import Set
from e8s.core.ids import SpotId
from e8s.show.models import Show
from e8s.show.validate import validate_show
from tests.fixtures.generators import seeded_show

SEED = 0
FEW_SPOTS = 6
MANY_SPOTS = 24
FEW_SETS = 12


def _entity_id_lists(monkeypatch: pytest.MonkeyPatch, show: Show) -> int:
    """Returns how many times validate_show lists a set's spots."""
    calls = 0
    listed: Callable[[Set], tuple[SpotId, ...]] = Set.entity_ids

    def counting(candidate: Set) -> tuple[SpotId, ...]:
        nonlocal calls
        calls += 1
        return listed(candidate)

    with monkeypatch.context() as patched:
        patched.setattr(Set, "entity_ids", counting)
        assert validate_show(show).ok
    return calls


def test_regression_validate_show_lists_set_spots_independent_of_cast_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lists each set's spots a fixed number of times per transition, whatever the cast size."""
    few = _entity_id_lists(monkeypatch, seeded_show(SEED, FEW_SPOTS, FEW_SETS))
    many = _entity_id_lists(monkeypatch, seeded_show(SEED, MANY_SPOTS, FEW_SETS))
    assert few == many
