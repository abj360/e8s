#!/usr/bin/env python3

"""
test_validate_motions.py --- checks that whole-show validation compiles with the caller's motions

A show stores only a custom row's motion name and parameters, so validation compiles with the
registry the caller passes. These tests use the weave function registered under a user name, a
registered motion that returns too few samples at compile, one that raises, and a name no
registry holds.

Contains:
    test_regression_validate_show_compiles_user_motions: reports UNKNOWN_REF for a registered
        user motion by default and nothing once the registry is passed
    test_regression_path_checks_compile_user_motions: does the same for compile_issues,
        validate_paths, transition_issues and whole_show_checks
    test_regression_revalidate_compiles_user_motions: does the same for revalidate
    test_unregistered_motion_reports_unknown_ref_with_and_without_motions: reports today's
        UNKNOWN_REF, its hint drawn from the passed registry
    test_compile_issues_keep_cast_order_across_motion_kinds: lists a bad-shape motion, an
        unknown one and a clean one in cast order
    test_raising_user_motion_behaves_as_the_engine_compile: reports or raises what the engine's
        per-spot compile does for a motion that raises
    test_revalidate_with_motions_equals_validate_show_over_edits: equals validate_show with the
        same registry after each edit of a sequence that adds, changes and removes custom rows
    test_registry_reaches_one_engine_per_transition: builds one engine per transition, each
        holding the passed registry, and never builds a registry
"""

from collections.abc import Callable, Iterable, Mapping

import pytest

import e8s.show.validate_transition as validate_transition
from e8s.choreo.engine import PathEngine
from e8s.choreo.models import PlacementPatch
from e8s.choreo.motion import (
    DEFAULT_MOTIONS,
    FloatArray,
    MotionFn,
    MotionRegistry,
    register_motion,
    weave,
)
from e8s.choreo.path_models import PathRow, PathStyle
from e8s.core.error_codes import ErrorCode
from e8s.core.errors import E8sError
from e8s.core.ids import SetId, SpotId, TransitionId
from e8s.core.json_types import JsonValue
from e8s.core.types import Point, Points
from e8s.core.validation import ValidationIssue
from e8s.show.manage import add_set, set_counts
from e8s.show.models import Show
from e8s.show.revalidate import revalidate
from e8s.show.validate import (
    compile_issues,
    transition_issues,
    validate_paths,
    validate_show,
    whole_show_checks,
)
from tests.fixtures.generators import seeded_show

SEED = 0
SPOTS = 6
SETS = 4
GLIDE = "glide"
SHORT = "short"
RAISING = "raising"
UNREGISTERED = "ghost"
SHORT_SAMPLES = 9
RAISED = "motion failed"
TID = TransitionId(from_set=SetId("1"), to_set=SetId("2"))
DEFAULT_HINT = "use ['figure_eight', 'spiral', 'weave', 'zigzag']"
USER_HINT = "did you mean short?"
ADDED_SET = "9"
ADDED_SET_COUNTS = 4.0
RETIMED_COUNTS = 6.0
MOVED_X = 3.0

type Report = Callable[[Show, MotionRegistry | None], list[ValidationIssue]]


def _short(u: FloatArray, start: Point, end: Point, params: Mapping[str, JsonValue]) -> Points:
    return weave(u, start, end, params)[:SHORT_SAMPLES]


def _raising(u: FloatArray, start: Point, end: Point, params: Mapping[str, JsonValue]) -> Points:
    if len(u) == SHORT_SAMPLES:
        return weave(u, start, end, params)
    raise RuntimeError(RAISED)


MOTIONS = register_motion(
    register_motion(DEFAULT_MOTIONS, GLIDE, weave), SHORT, _short
).with_motion(RAISING, _raising)


def _with_rows(show: Show, motions: dict[str, str | None], tid: TransitionId = TID) -> Show:
    """Returns the show with each spot's row in one transition set to a custom motion or dropped.

    Args:
        show: The show to edit.
        motions: Spot ID to the motion its custom row names; None drops the spot's row.
        tid: The transition whose rows change.

    Returns:
        edited: The show with the transition's rows changed.
    """
    spec = show.transition(tid)
    rows = {spot: row for spot, row in spec.rows.items() if spot not in motions}
    for spot, motion in motions.items():
        if motion is not None:
            rows[SpotId(spot)] = PathRow(
                entity=SpotId(spot), style=PathStyle.CUSTOM, motion_fn=motion
            )
    others = tuple(t for t in show.transitions if t.id != tid)
    return show.replace(transitions=(*others, spec.replace(rows=rows)))


def _gliding_show() -> Show:
    show = seeded_show(SEED, SPOTS, SETS)
    return _with_rows(show, {show.cast.ids()[0]: GLIDE})


def _whole(show: Show, motions: MotionRegistry | None) -> list[ValidationIssue]:
    report = validate_show(show) if motions is None else validate_show(show, motions=motions)
    return list(report.issues)


def _compiled(show: Show, motions: MotionRegistry | None) -> list[ValidationIssue]:
    spec, cast = show.transition(TID), show.cast.ids()
    if motions is None:
        return compile_issues(show, spec, cast)
    return compile_issues(show, spec, cast, motions=motions)


def _paths(show: Show, motions: MotionRegistry | None) -> list[ValidationIssue]:
    spec = show.transition(TID)
    report = (
        validate_paths(show, spec)
        if motions is None
        else validate_paths(show, spec, motions=motions)
    )
    return list(report.issues)


def _transition(show: Show, motions: MotionRegistry | None) -> list[ValidationIssue]:
    if motions is None:
        return transition_issues(show, TID)
    return transition_issues(show, TID, motions=motions)


def _checks(show: Show, motions: MotionRegistry | None) -> list[ValidationIssue]:
    if motions is None:
        checks = whole_show_checks(show)
    else:
        checks = whole_show_checks(show, motions=motions)
    return list(checks.transition_issues(TID))


def _codes(issues: Iterable[ValidationIssue]) -> list[str]:
    return [str(issue.code) for issue in issues]


def test_regression_validate_show_compiles_user_motions() -> None:
    """Reports UNKNOWN_REF for a registered user motion by default, nothing once it is passed."""
    show = _gliding_show()
    assert ErrorCode.UNKNOWN_REF in _codes(validate_show(show).issues)
    assert validate_show(show, motions=MOTIONS).ok


@pytest.mark.parametrize(
    "report",
    [_compiled, _paths, _transition, _checks],
    ids=["compile_issues", "validate_paths", "transition_issues", "whole_show_checks"],
)
def test_regression_path_checks_compile_user_motions(report: Report) -> None:
    """Reports UNKNOWN_REF for a registered user motion by default, nothing once it is passed."""
    show = _gliding_show()
    assert _codes(report(show, None)) == [ErrorCode.UNKNOWN_REF]
    assert report(show, MOTIONS) == []


def test_regression_revalidate_compiles_user_motions() -> None:
    """Reports UNKNOWN_REF for a registered user motion by default, nothing once it is passed."""
    before = seeded_show(SEED, SPOTS, SETS)
    after = _gliding_show()
    assert ErrorCode.UNKNOWN_REF in _codes(revalidate(validate_show(before), before, after).issues)
    previous = validate_show(before, motions=MOTIONS)
    assert revalidate(previous, before, after, motions=MOTIONS).ok


@pytest.mark.parametrize("report", [_whole, _compiled, _paths, _transition, _checks])
@pytest.mark.parametrize(("motions", "hint"), [(None, DEFAULT_HINT), (MOTIONS, USER_HINT)])
def test_unregistered_motion_reports_unknown_ref_with_and_without_motions(
    report: Report, motions: MotionRegistry | None, hint: str
) -> None:
    """Reports today's UNKNOWN_REF for a name no registry holds, hinting from the registry."""
    show = seeded_show(SEED, SPOTS, SETS)
    spot = show.cast.ids()[0]
    issues = report(_with_rows(show, {spot: UNREGISTERED}), motions)
    assert [(i.code, i.where, i.message, i.hint) for i in issues] == [
        (ErrorCode.UNKNOWN_REF, f"1→2 {spot}", f"unknown motion {UNREGISTERED!r}", hint)
    ]


def test_compile_issues_keep_cast_order_across_motion_kinds() -> None:
    """Lists a bad-shape motion and an unknown one in cast order, around a clean user motion."""
    show = seeded_show(SEED, SPOTS, SETS)
    first, second, third = show.cast.ids()[:3]
    edited = _with_rows(show, {third: SHORT, second: GLIDE, first: UNREGISTERED})
    issues = validate_paths(edited, edited.transition(TID), motions=MOTIONS).issues
    assert [(i.code, i.where) for i in issues] == [
        (ErrorCode.UNKNOWN_REF, f"1→2 {first}"),
        (ErrorCode.PATH, f"1→2 {third}"),
    ]


def _compile_error(show: Show, spot: str) -> E8sError | RuntimeError | None:
    """Returns what the engine's per-spot compile raises for a spot, or None when it compiles."""
    try:
        PathEngine(show, cache=False, motions=MOTIONS).compile_entity(spot, TID)
    except (E8sError, RuntimeError) as error:
        return error
    return None


def test_raising_user_motion_behaves_as_the_engine_compile() -> None:
    """Reports the engine's error as an issue, or raises what the engine's compile raises.

    Today the engine lets the motion's RuntimeError escape, so only that branch runs. Once the
    engine wraps a raising user motion in PathError, the E8sError branch runs instead, by design.
    """
    show = seeded_show(SEED, SPOTS, SETS)
    spot = show.cast.ids()[0]
    edited = _with_rows(show, {spot: RAISING})
    error = _compile_error(edited, spot)
    if isinstance(error, E8sError):
        issues = validate_paths(edited, edited.transition(TID), motions=MOTIONS).issues
        assert _codes(issues) == [error.code]
    else:
        assert isinstance(error, RuntimeError)
        with pytest.raises(RuntimeError, match=RAISED):
            validate_show(edited, motions=MOTIONS)


def _moved(show: Show, spot: str) -> Show:
    moved = show.sets[1].with_placements({spot: PlacementPatch(x=MOVED_X)})
    return show.replace(sets=(show.sets[0], moved, *show.sets[2:]))


def _edits(show: Show) -> list[Callable[[Show], Show]]:
    first, second, third = show.cast.ids()[:3]
    return [
        lambda s: _with_rows(s, {second: SHORT}),
        lambda s: _with_rows(s, {third: UNREGISTERED, first: None}),
        lambda s: _moved(s, second),
        lambda s: _with_rows(s, {first: GLIDE, second: GLIDE}),
        lambda s: set_counts(s, "2", RETIMED_COUNTS, force=True),
        lambda s: _with_rows(s, {third: SHORT}),
        lambda s: add_set(s, ADDED_SET, ADDED_SET_COUNTS),
        lambda s: _with_rows(s, {second: None, third: GLIDE}),
    ]


def test_revalidate_with_motions_equals_validate_show_over_edits() -> None:
    """Equals validate_show with the same registry after each edit, issue order included."""
    before = _gliding_show()
    previous = validate_show(before, motions=MOTIONS)
    for edit in _edits(before):
        after = edit(before)
        expected = validate_show(after, motions=MOTIONS)
        assert revalidate(previous, before, after, motions=MOTIONS) == expected
        before, previous = after, expected


def test_registry_reaches_one_engine_per_transition(monkeypatch: pytest.MonkeyPatch) -> None:
    """Builds one engine per transition, each holding the passed registry, and no registry."""
    show = _gliding_show()
    engines: list[PathEngine] = []
    registries = 0
    built = MotionRegistry.__init__

    def engine(
        trial: Show, *, cache: bool = True, motions: MotionRegistry = DEFAULT_MOTIONS
    ) -> PathEngine:
        made = PathEngine(trial, cache=cache, motions=motions)
        engines.append(made)
        return made

    def registry(self: MotionRegistry, fns: Mapping[str, MotionFn]) -> None:
        nonlocal registries
        registries += 1
        built(self, fns)

    with monkeypatch.context() as patched:
        patched.setattr(validate_transition, "PathEngine", engine)
        patched.setattr(MotionRegistry, "__init__", registry)
        assert validate_show(show, motions=MOTIONS).ok
    assert len(engines) == len(show.transition_ids())
    assert all(made.motions is MOTIONS for made in engines)
    assert registries == 0
