#!/usr/bin/env python3

"""
test_validate_values.py --- tests the stored-value checks of a whole show

Contains:
    test_non_finite_scan_skips_values_shared_with_a_known_show: searches only the values that are
        not the very objects of a show known to hold no non-finite number
    test_non_finite_scan_finds_a_bad_number_in_every_float_field_kind: answers as the full search
        for an infinite, NaN or numpy number put in each float field of every model kind
"""

import math
from collections.abc import Iterator, Mapping

import numpy as np
from pydantic import BaseModel

from e8s.core.types import FrozenModel
from e8s.show.models import Show
from e8s.show.validate_values import NonFiniteScan, non_finite_issues
from tests.fixtures import validate_reference as reference
from tests.fixtures.model_examples import model_examples
from tests.fixtures.shows import two_set_show

type Place = tuple[tuple[str, object], ...]

FIELD = "field"
KEY = "key"
INDEX = "index"
FLOAT_SUBCLASS_FINITE = np.float64(1.5)
BAD_NUMBERS = (math.nan, -math.inf, np.float64(math.inf))
REQUIRED_KINDS = frozenset(
    {
        "TempoSection",
        "BlockRecipe",
        "TextRecipe",
        "Shape",
        "Group",
        "Route",
        "Waypoint",
        "WeaveParams",
        "Easing",
        "Placement",
        "PathRow",
        "TransitionSpec",
    }
)


def test_non_finite_scan_skips_values_shared_with_a_known_show() -> None:
    """Searches only values that are not the very objects of a show holding none."""
    show = two_set_show()
    infinite = show.sets[1]._copied(update={"counts": math.inf})
    edited = show._copied(update={"sets": (show.sets[0], infinite)})
    found = non_finite_issues(edited)
    assert [issue.where for issue in found] == ["sets[1].counts"]
    assert non_finite_issues(edited, known=show) == found
    assert non_finite_issues(edited, known=edited) == []
    assert NonFiniteScan().holds(infinite)
    assert not NonFiniteScan().holds(infinite, known=infinite)


def _float_places(value: object, owner: str, place: Place = ()) -> Iterator[tuple[Place, str]]:
    """Yields the place of every float a value holds, with the model kind that holds it."""
    if isinstance(value, float):
        yield place, owner
    elif isinstance(value, FrozenModel):
        for name in type(value)._field_names():
            inner = getattr(value, name)
            yield from _float_places(inner, type(value).__name__, (*place, (FIELD, name)))
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _float_places(item, owner, (*place, (KEY, key)))
    elif isinstance(value, tuple | list):
        for index, item in enumerate(value):
            yield from _float_places(item, owner, (*place, (INDEX, index)))


def _replaced(value: object, place: Place, number: float) -> object:
    """Returns a copy of value with the float at place replaced, copying only along the way."""
    if not place:
        return number
    (kind, step), rest = place[0], place[1:]
    if kind == FIELD and isinstance(value, BaseModel):
        name = str(step)
        inner = _replaced(getattr(value, name), rest, number)
        return BaseModel.model_copy(value, update={name: inner})
    if kind == KEY and isinstance(value, Mapping):
        return {**value, step: _replaced(value[step], rest, number)}
    assert isinstance(value, tuple | list)
    assert isinstance(step, int)
    items = [_replaced(item, rest, number) if i == step else item for i, item in enumerate(value)]
    return type(value)(items)


def _field_kind(place: Place, owner: str) -> tuple[str, object]:
    """Returns the model kind and field name a float sits in, its index and keys aside."""
    fields = [step for kind, step in place if kind == FIELD]
    return owner, fields[-1] if fields else None


def _assert_scan_matches(corrupted: object, example: object) -> None:
    assert NonFiniteScan().holds(corrupted) == reference.has_non_finite(corrupted)
    assert NonFiniteScan().holds(corrupted, example) == reference.has_non_finite(corrupted, example)
    if isinstance(corrupted, Show) and isinstance(example, Show):
        assert non_finite_issues(corrupted) == reference.non_finite_issues(corrupted)
        assert non_finite_issues(corrupted, known=example) == reference.non_finite_issues(
            corrupted, known=example
        )


def test_non_finite_scan_finds_a_bad_number_in_every_float_field_kind() -> None:
    """Answers as the full search for a bad or numpy number in each float field of every kind.

    In each example, each model kind's field is corrupted once, where it is first found.
    """
    owners: set[str] = set()
    for cls, examples in model_examples().items():
        example = examples[0]
        fields: set[tuple[str, object]] = set()
        for place, owner in _float_places(example, cls.__name__):
            if _field_kind(place, owner) in fields:
                continue
            fields.add(_field_kind(place, owner))
            owners.add(owner)
            for number in (*BAD_NUMBERS, FLOAT_SUBCLASS_FINITE):
                _assert_scan_matches(_replaced(example, place, number), example)
            assert NonFiniteScan().holds(_replaced(example, place, math.inf))
    assert owners >= REQUIRED_KINDS
