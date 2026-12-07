#!/usr/bin/env python3

"""
test_validate_motions.py --- checks validation with a caller's motions against full and older runs

Shows come from the seeded bases and random edits of the revalidation property. On top, random
motion edits give a spot's row in one transition a custom motion: the weave function registered
under a user name, the built-in weave with valid parameters, a registered motion that returns
too few samples at compile, or a name no registry holds; or drop the row. With the user
registry, revalidation must equal a full validation; with the default registry, the library
must equal the reference written before the registry was threaded through, issue order and
fields included.

Contains:
    test_revalidate_with_motions_equals_validate_show: revalidate from validate_show's report of
        the show before the edit equals validate_show's report after it, both with the user
        registry, and no issue names a motion the registry holds
    test_default_motions_equal_the_reference: validate_show, transition_issues and
        validate_paths with the default registry equal the reference on shows with custom rows
"""

import math
from collections.abc import Mapping

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from e8s.choreo.motion import DEFAULT_MOTIONS, FloatArray, register_motion, weave
from e8s.choreo.path_models import PathRow
from e8s.core.error_codes import ErrorCode
from e8s.core.ids import SpotId
from e8s.core.json_types import JsonValue
from e8s.core.types import Point, Points
from e8s.core.validation import ValidationReport
from e8s.show.models import Show
from e8s.show.revalidate import revalidate
from e8s.show.validate import transition_issues, validate_paths, validate_show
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

GLIDE = "glide"
SHORT = "short"
UNREGISTERED = "ghost"
SHORT_SAMPLES = 9
WEAVE = "weave"
WEAVE_PARAMS: dict[str, JsonValue] = {"amplitude": 0.5, "cycles": 2.0}
ROW_MOTIONS = (GLIDE, SHORT, UNREGISTERED, None, WEAVE)
UNKNOWN_MOTION = "unknown motion"
type MotionStep = tuple[int, int]


def _short(u: FloatArray, start: Point, end: Point, params: Mapping[str, JsonValue]) -> Points:
    return weave(u, start, end, params)[:SHORT_SAMPLES]


MOTIONS = register_motion(register_motion(DEFAULT_MOTIONS, GLIDE, weave), SHORT, _short)

motion_steps = st.lists(
    st.tuples(
        st.integers(min_value=0, max_value=len(ROW_MOTIONS) - 1),
        st.integers(min_value=0, max_value=60),
    ),
    max_size=3,
)


@pytest.fixture(scope="module", autouse=True)
def _built_bases() -> None:
    """Builds every seeded base show before the properties run, so no timed example builds one."""
    for seed in range(SEED_COUNT):
        base_show(seed)


def _has_spec(show: Show, tid: tuple[str, str]) -> bool:
    """Tells whether the show can give the transition's paths: stored, or built from finite counts.

    A set with non-finite counts is valid input to validation, but straight moves into it cannot
    be built as paths, so there is no row of that transition to give a motion.
    """
    known = show.transition_id(tid)
    return known in show.lookup.stored or math.isfinite(show.set(known.to_set).counts)


def _with_motion(show: Show, step: MotionStep) -> Show:
    """Returns the show with one spot's row in one transition set to a custom motion or dropped.

    Args:
        show: The show to edit.
        step: The motion to give, as an index into ROW_MOTIONS, and a pick of transition and spot.

    Returns:
        edited: The show with that row changed; the show itself when it has no transition.
    """
    kind, pick = step
    tids = show.transition_ids()
    if not tids or not show.cast.ids():
        return show
    tid = tids[pick % len(tids)]
    if not _has_spec(show, tid):
        return show
    spec = show.transition(tid)
    spot = SpotId(show.cast.ids()[pick % len(show.cast.ids())])
    rows = {entity: row for entity, row in spec.rows.items() if entity != spot}
    motion = ROW_MOTIONS[kind]
    if motion is not None:
        params = WEAVE_PARAMS if motion == WEAVE else {}
        rows[spot] = PathRow.from_json(
            {"entity": spot, "style": "custom", "motion_fn": motion, "motion_params": params}
        )
    others = tuple(t for t in show.transitions if t.id != spec.id)
    return show._copied(update={"transitions": (*others, spec.replace(rows=rows))})


def _with_motions(show: Show, steps_taken: list[MotionStep]) -> Show:
    for step in steps_taken:
        show = _with_motion(show, step)
    return show


def _unknown_motions(report: ValidationReport) -> set[str]:
    return {
        issue.message.removeprefix(UNKNOWN_MOTION).strip(" '")
        for issue in report.issues
        if issue.code == ErrorCode.UNKNOWN_REF and issue.message.startswith(UNKNOWN_MOTION)
    }


# In order: a clean seeded show gaining a user motion; a row dropped back to straight; a
# bad-shape motion beside an unknown name; a user motion added before a pin and a set count edit;
# a user motion on a show that gains a set, so revalidate falls back to a full validation.
@example(seed=0, earlier=[], before_rows=[], later=[(0, 7, 3.0)], after_rows=[(0, 0)])
@example(seed=1, earlier=[], before_rows=[(0, 1)], later=[(0, 7, 3.0)], after_rows=[(3, 1)])
@example(seed=2, earlier=[], before_rows=[(0, 2)], later=[(0, 7, 3.0)], after_rows=[(1, 2), (2, 3)])
@example(seed=0, earlier=[(6, 3, 0.0)], before_rows=[(0, 3)], later=[(5, 4, 0.0)], after_rows=[])
@example(seed=3, earlier=[], before_rows=[(0, 0)], later=[(18, 0, 0.0)], after_rows=[(0, 5)])
@given(
    seed=seeds,
    earlier=earlier_edits,
    before_rows=motion_steps,
    later=edits,
    after_rows=motion_steps,
)
def test_revalidate_with_motions_equals_validate_show(
    seed: int,
    earlier: list[Step],
    before_rows: list[MotionStep],
    later: list[Step],
    after_rows: list[MotionStep],
) -> None:
    """Equals validate_show with the user registry, and names no motion the registry holds."""
    before = _with_motions(applied_edits(base_show(seed), earlier), before_rows)
    after = _with_motions(applied_edits(before, later), after_rows)
    expected = validate_show(after, motions=MOTIONS)
    previous = validate_show(before, motions=MOTIONS)
    assert revalidate(previous, before, after, motions=MOTIONS) == expected
    assert not _unknown_motions(expected) & set(MOTIONS.names())


# In order: a clean seeded show with a user motion; a bad-shape motion beside an unknown name;
# the built-in weave with valid parameters, which compiles, beside a user motion; a set with
# non-finite counts that a transition without stored paths leads into, which takes no row.
@example(seed=0, later=[(0, 7, 3.0)], rows=[(0, 0)])
@example(seed=2, later=[(0, 7, 3.0)], rows=[(1, 2), (2, 3)])
@example(seed=1, later=[(0, 7, 3.0)], rows=[(4, 1), (4, 9), (0, 2)])
@example(seed=0, later=[(29, 0, 0.0), (4, 1, 1.0)], rows=[(0, 0)])
@given(seed=seeds, later=edits, rows=motion_steps)
def test_default_motions_equal_the_reference(
    seed: int, later: list[Step], rows: list[MotionStep]
) -> None:
    """Gives the reference's reports with the default registry, on shows with custom rows."""
    show = _with_motions(applied_edits(base_show(seed), later), rows)
    assert validate_show(show, motions=DEFAULT_MOTIONS) == reference.validate_show(show)
    for tid in show.transition_ids():
        expected = reference.transition_issues(show, tid)
        assert transition_issues(show, tid, motions=DEFAULT_MOTIONS) == expected
        if not reference.skips_transition(show, tid):
            spec = show.transition(tid)
            paths = validate_paths(show, spec, motions=DEFAULT_MOTIONS)
            assert paths == reference.validate_paths(show, spec)
