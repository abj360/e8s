#!/usr/bin/env python3

"""
test_validate_reference.py --- checks whole-show validation against its earlier, plainer form

Shows come from the seeded bases and random edits of the revalidation property, which reach
pins, forms, unknown and faced spots, counts mismatches and negative and infinite counts. On top,
some examples put infinite or NaN numbers into placements (a tuple inside a tuple), into a path
row (a model inside a mapping) or into a transition's counts, or flood every placement with NaN so
the report's cap on non-finite issues is reached; others make several spots of one transition
follow an unknown route, so its compile issues must keep cast order. Every report must equal the
reference's, issue order and fields included.

Contains:
    test_validate_show_equals_the_reference: validate_show, each consecutive transition's
        skip and issues, validate_paths and the non-finite issues equal the reference's, with
        and without the default motions passed
    test_revalidate_equals_the_reference: revalidate from the reference's report of the show
        before the edit equals the reference's report after it, with and without the default
        motions passed, and the searches that skip values shared with the earlier show give the
        reference's answers
"""

import math

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from e8s.choreo.models import Placement
from e8s.choreo.motion import DEFAULT_MOTIONS
from e8s.choreo.path_models import PathRow, PathStyle
from e8s.core.ids import RouteId, SpotId
from e8s.show.models import Show
from e8s.show.revalidate import revalidate
from e8s.show.validate import skips_transition, transition_issues, validate_paths, validate_show
from e8s.show.validate_values import non_finite_issues
from tests.fixtures import validate_reference as reference
from tests.fixtures.revalidate_edits import (
    SEED_COUNT,
    Step,
    applied_edits,
    base_show,
    earlier_edits,
    edits,
    seeds,
)

NON_FINITE = (math.inf, -math.inf, math.nan)
PLACEMENT_FIELDS = ("x", "y", "facing")
ROW_FIELDS = ("start", "pace", "turn_counts")
CORRUPTION_KINDS = 5
UNKNOWN_ROUTE = RouteId("zz")
LOST_SPOT_STRIDE = 2
type Corruption = tuple[int, int]

corruptions = st.lists(
    st.tuples(
        st.integers(min_value=0, max_value=CORRUPTION_KINDS - 1),
        st.integers(min_value=0, max_value=60),
    ),
    max_size=2,
)


@pytest.fixture(scope="module", autouse=True)
def _built_bases() -> None:
    """Builds every seeded base show before the properties run, so no timed example builds one."""
    for seed in range(SEED_COUNT):
        base_show(seed)


def _bad_placement(placement: Placement, pick: int) -> Placement:
    name = PLACEMENT_FIELDS[pick % len(PLACEMENT_FIELDS)]
    return placement._copied(update={name: NON_FINITE[pick % len(NON_FINITE)]})


def _placement(show: Show, pick: int) -> Show:
    position = pick % len(show.sets)
    owner = show.sets[position]
    index = pick % len(owner.placements)
    placements = tuple(
        _bad_placement(p, pick) if i == index else p for i, p in enumerate(owner.placements)
    )
    edited = owner._copied(update={"placements": placements})
    return show._copied(
        update={"sets": tuple(edited if i == position else s for i, s in enumerate(show.sets))}
    )


def _flooded(show: Show) -> Show:
    sets = tuple(
        owner._copied(
            update={
                "placements": tuple(
                    p._copied(update=dict.fromkeys(PLACEMENT_FIELDS, math.nan))
                    for p in owner.placements
                )
            }
        )
        for owner in show.sets
    )
    return show._copied(update={"sets": sets})


def _row(show: Show, pick: int) -> Show:
    spec = show.transitions[pick % len(show.transitions)]
    spot = SpotId(show.cast.ids()[pick % len(show.cast.ids())])
    row = spec.rows.get(spot) or PathRow(entity=spot)
    name = ROW_FIELDS[pick % len(ROW_FIELDS)]
    bad = row._copied(update={name: NON_FINITE[pick % len(NON_FINITE)]})
    edited = spec._copied(update={"rows": {**spec.rows, spot: bad}})
    return show._copied(
        update={"transitions": tuple(edited if t is spec else t for t in show.transitions)}
    )


def _counts(show: Show, pick: int) -> Show:
    spec = show.transitions[pick % len(show.transitions)]
    edited = spec._copied(update={"counts": NON_FINITE[pick % len(NON_FINITE)]})
    return show._copied(
        update={"transitions": tuple(edited if t is spec else t for t in show.transitions)}
    )


def _lost(show: Show, pick: int) -> Show:
    spec = show.transitions[pick % len(show.transitions)]
    spots = show.cast.ids()[pick % LOST_SPOT_STRIDE :: LOST_SPOT_STRIDE]
    lost = {
        SpotId(spot): PathRow(entity=SpotId(spot), style=PathStyle.FOLLOW, route=UNKNOWN_ROUTE)
        for spot in spots
    }
    edited = spec._copied(update={"rows": {**spec.rows, **lost}})
    return show._copied(
        update={"transitions": tuple(edited if t is spec else t for t in show.transitions)}
    )


def _corrupted(show: Show, steps_taken: list[Corruption]) -> Show:
    for kind, pick in steps_taken:
        if kind == 0:
            show = _placement(show, pick)
        elif kind == 1:
            show = _flooded(show)
        elif kind == 2 and show.transitions:
            show = _row(show, pick)
        elif kind == 3 and show.transitions:
            show = _counts(show, pick)
        elif kind == 4 and show.transitions:
            show = _lost(show, pick)
    return show


def _assert_transitions_match(show: Show) -> None:
    for tid in show.transition_ids():
        skipped = reference.skips_transition(show, tid)
        assert skips_transition(show, tid) == skipped
        expected = reference.transition_issues(show, tid)
        assert transition_issues(show, tid) == expected
        assert transition_issues(show, tid, motions=DEFAULT_MOTIONS) == expected
        if not skipped:
            spec = show.transition(tid)
            paths = reference.validate_paths(show, spec)
            assert validate_paths(show, spec) == paths
            assert validate_paths(show, spec, motions=DEFAULT_MOTIONS) == paths


# In order: a clean seeded show; an infinite coordinate; NaN in every placement, past the cap of
# listed issues; a NaN path row field; an infinite transition count; a NaN placement after a
# pin, a counts edit and a group edit; half the spots of one transition following an unknown route.
@example(seed=0, later=[(0, 7, 3.0)], bad=[])
@example(seed=1, later=[(0, 7, 3.0)], bad=[(0, 0)])
@example(seed=5, later=[(0, 7, 3.0)], bad=[(1, 0)])
@example(seed=2, later=[(9, 3, 0.0)], bad=[(2, 1)])
@example(seed=3, later=[(0, 7, 3.0)], bad=[(3, 0)])
@example(seed=0, later=[(6, 2, 0.0), (5, 4, 0.0), (25, 0, 0.0)], bad=[(0, 2)])
@example(seed=4, later=[(0, 7, 3.0)], bad=[(4, 1)])
@given(seed=seeds, later=edits, bad=corruptions)
def test_validate_show_equals_the_reference(
    seed: int, later: list[Step], bad: list[Corruption]
) -> None:
    """Gives the reference's reports for the whole show and each consecutive transition."""
    show = _corrupted(applied_edits(base_show(seed), later), bad)
    expected = reference.validate_show(show)
    assert validate_show(show) == expected
    assert validate_show(show, motions=DEFAULT_MOTIONS) == expected
    assert non_finite_issues(show) == reference.non_finite_issues(show)
    _assert_transitions_match(show)


# In order: an infinite coordinate; a NaN path row after a pin; an infinite coordinate in a set
# added after the earlier show's last one, so the earlier show has no counterpart there.
@example(seed=0, earlier=[], later=[(0, 7, 3.0)], bad=[(0, 3)])
@example(seed=3, earlier=[(6, 58, 1.0)], later=[(5, 35, 3.0)], bad=[(2, 4)])
@example(seed=0, earlier=[], later=[(18, 0, 0.0)], bad=[(0, 4)])
@given(seed=seeds, earlier=earlier_edits, later=edits, bad=corruptions)
def test_revalidate_equals_the_reference(
    seed: int, earlier: list[Step], later: list[Step], bad: list[Corruption]
) -> None:
    """Gives the reference's report after an edit, and its searches that skip shared values."""
    before = applied_edits(base_show(seed), earlier)
    after = _corrupted(applied_edits(before, later), bad)
    expected = reference.validate_show(after)
    previous = reference.validate_show(before)
    assert revalidate(previous, before, after) == expected
    assert revalidate(previous, before, after, motions=DEFAULT_MOTIONS) == expected
    assert non_finite_issues(after, known=before) == reference.non_finite_issues(
        after, known=before
    )
    for tid in after.transition_ids():
        assert skips_transition(after, tid, before) == reference.skips_transition(
            after, tid, before
        )
