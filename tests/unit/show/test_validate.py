#!/usr/bin/env python3

"""
test_validate.py --- tests structural validation of sets, paths, dependencies and whole shows

Contains:
    test_regression_validate_show_reports_form_members_naming_unknown_spots: reports a form member
        that is not in the cast
    test_regression_validate_show_reports_forms_of_a_missing_set: reports a form whose set does not
        exist
    test_regression_validate_show_reports_sets_declaring_missing_forms: reports a set that lists a
        form that does not exist
    test_regression_validate_show_reports_form_keys_that_differ_from_ids: reports a form stored
        under a key other than its ID
    test_regression_validate_show_reports_members_whose_placements_do_not_point_back: reports a form
        member whose placement names no form
    test_regression_validate_show_reports_pins_naming_missing_items: reports a form pin on a form
        that does not exist
    test_regression_validate_show_reports_pins_on_unparsable_transitions: reports a transition pin
        whose ID does not parse
    test_regression_validate_show_reports_pins_that_disagree_with_placement_flags: reports a pin
        record whose placements are not flagged pinned
    test_regression_notes_document_refuses_duplicate_note_ids: refuses two notes with one ID in
        the notes document, which validate_show reported while notes lived in the show
    test_regression_validate_show_reports_facing_overrides_naming_unknown_spots: reports a facing
        override on a spot that does not exist
    test_regression_validate_show_reports_facing_overrides_past_the_show: reports a facing override
        that starts after the show ends
    test_regression_validate_show_reports_selections_naming_unknown_spots: reports a named selection
        holding a spot that does not exist
    test_regression_validate_show_names_the_selection_and_spot_in_context: puts the selection path
        and the unknown spot in the issue context
    test_regression_validate_show_reports_infinite_set_counts: reports a set whose counts are
        infinite
    test_regression_validate_show_reports_non_finite_tempo: reports a tempo section whose tempo is
        infinite
    test_regression_validate_show_names_the_non_finite_field_path: puts the offending field path and
        value in the issue context
    test_regression_validate_show_reports_non_finite_waypoints: reports a path waypoint with an
        infinite coordinate
    test_regression_validate_show_warns_about_placements_far_off_the_sheet: warns about a placement
        a million meters off the sheet
    test_regression_validate_show_reports_unpinned_sheet_without_a_store: reports an unpinned sheet
        even when no sheet store is passed
    test_regression_validate_show_reports_empty_ids: reports an empty show or form ID, each
        alone; a note refuses an empty ID when built
    test_regression_validate_show_reports_hyphenated_form_and_note_ids: reports an inner hyphen
        in form IDs, which it once accepted; a note refuses one when built
    test_regression_validate_show_names_the_bad_id_path_in_context: puts the path of the bad ID and
        its value in the issue context
    test_regression_validate_show_reports_set_ids_that_cannot_be_stored: reports a set ID that no
        workspace path can hold
    test_regression_validate_show_reports_placements_of_inactive_spots: reports an on-field
        placement of a spot marked inactive
    test_regression_validate_show_reports_a_nonzero_first_set_count: reports a first set that has
        counts
    test_regression_first_set_count_issue_carries_the_set_timing_item: gives the first-set count
        issue the timing item of the first set and skips non-finite counts
    test_regression_validate_show_reports_negative_set_counts_without_raising: reports a later
        set with negative counts as TIME_RANGE instead of raising while checking its paths
    test_regression_negative_infinite_counts_are_reported_once: leaves negative infinite counts to
        NOT_FINITE alone
    test_regression_validate_show_reports_nan_counts_on_the_first_set: reports NaN counts on the
        first set by name
    test_regression_validate_show_reports_nan_waypoints: reports a path waypoint with a NaN
        coordinate
    test_regression_validate_show_reports_comments_anchored_to_missing_items: reports a comment
        anchored to a set that does not exist
    test_regression_validate_show_reports_a_show_longer_than_max_counts: reports a show whose set
        counts add up past MAX_COUNTS
    test_regression_validate_show_reports_counts_whose_sum_overflows: reports set counts whose sum
        overflows a float as SHOW_TOO_LONG instead of raising OverflowError
    test_regression_validate_show_warns_about_stale_forms: warns about a form its set no longer
        lists
    test_validate_show_accepts_a_set_whose_forms_are_all_listed: raises no stale-form warning when
        every form is listed
    test_regression_validate_show_warns_about_a_form_no_spot_stands_on: warns about a form its
        set was re-placed without when no other form took its spots, and about a stored-only form
    test_regression_transition_pin_allows_a_spot_added_after_it: reports nothing when a spot joins
        a transition-pinned pair
    test_regression_transition_pin_reports_an_existing_unlocked_row: reports a transition pin whose
        stored row is not locked
    test_bad_transition_pin_issue_names_the_raw_pin_id: names an unparsable transition pin by its
        raw ID
    test_pin_mismatch_names_every_unflagged_item_of_each_pin: names, per pin, its unflagged
        placements in show order, then its unlocked forms; skips a set named like the pinned spot
        and a stale form of a pinned set
    test_regression_entity_pin_check_visits_only_unflagged_placements: checks each entity pin
        against its unflagged placements alone
    test_regression_validate_show_reports_a_facing_override_selector_that_does_not_resolve: reports
        a facing override whose selector names a spot outside the cast
    test_regression_validate_show_reports_placements_naming_a_form_their_set_does_not_list: reports
        a placement naming a stored form of its set that the set does not list
    test_regression_unlisted_form_hint_names_rebuild_only_where_rebuild_lists_the_form: names
        rebuild, which lists the form on its set whatever else the set lists, or clearing
"""

import math
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

import pytest

from e8s.cast.spots import add_spot
from e8s.choreo.form_models import Form
from e8s.choreo.form_place import place, rebuild
from e8s.choreo.forms import line_form
from e8s.choreo.match_ops import with_set
from e8s.choreo.models import Placement, PlacementPatch, Set
from e8s.choreo.path_models import (
    FacingMode,
    FacingOverride,
    FixedFacing,
    PathRow,
    PathStyle,
    TransitionSpec,
    Waypoint,
)
from e8s.core.caps import MAX_COUNTS
from e8s.core.errors import SchemaError
from e8s.core.ids import FormId, NoteId, SetId, SpotId, make_tid
from e8s.core.validation import ValidationIssue, ValidationReport
from e8s.sheet.templates import InMemorySheetStore
from e8s.show import validate_pins
from e8s.show._notes_document import Note, NotesDocument
from e8s.show.anchors import Anchor
from e8s.show.change_models import ItemKey
from e8s.show.collab_models import Comment
from e8s.show.manage import add_set
from e8s.show.models import Pin, Show
from e8s.show.pin_flags import covers_placement
from e8s.show.pinning import pin
from e8s.show.validate import (
    validate_dependencies,
    validate_paths,
    validate_set,
    validate_show,
)
from tests.fixtures.motion_shows import TID, with_rows, with_targets
from tests.fixtures.recipes import LINE_RECIPE
from tests.fixtures.shows import two_set_show
from tests.helpers import replaced_form_show


def _codes(report: ValidationReport) -> set[str]:
    return {issue.code for issue in report.issues}


def test_valid_show_passes() -> None:
    report = validate_show(two_set_show())
    assert report.ok, str(report)
    assert report.issues == ()


def test_set_missing_and_unknown_spots() -> None:
    show = two_set_show()
    broken = Set(
        id=SetId("2"),
        counts=8.0,
        placements=(*show.set("2").placements[1:], Placement(entity=SpotId("Z9"), x=0, y=0)),
    )
    codes = _codes(validate_set(show, broken))
    assert {"MISSING_SPOT", "UNKNOWN_SPOT"} <= codes


def test_pinned_rows_must_stay_unchanged() -> None:
    show = with_targets({"T1": {"pinned": True}})
    moved = show.set("2").with_placements({"T1": PlacementPatch(x=9.0)}, force=True)
    assert "PINNED_CHANGED" in _codes(validate_set(show, moved))


def test_form_membership_is_checked() -> None:
    show = two_set_show()
    form = Form(id=FormId("f"), set=SetId("1"), recipe=LINE_RECIPE, members=(SpotId("T1"),))
    show = show.replace(forms={"f": form})
    first = show.set("1").with_placements(
        {"T2": PlacementPatch(form=FormId("f"), order=0), "T3": PlacementPatch(form=FormId("zz"))}
    )
    codes = _codes(validate_set(show, first))
    assert {"NOT_IN_FORM", "UNKNOWN_FORM"} <= codes


def test_paths_continuity_and_windows() -> None:
    show = two_set_show()
    spec = TransitionSpec(
        id=TID,
        counts=8.0,
        rows={
            SpotId("T1"): PathRow(entity=SpotId("T1"), style=PathStyle.HOLD),
            SpotId("Z9"): PathRow(entity=SpotId("Z9")),
        },
    )
    codes = _codes(validate_paths(show, spec))
    assert {"CONTINUITY", "UNKNOWN_SPOT"} <= codes


def test_paths_counts_must_match_destination_set() -> None:
    spec = TransitionSpec(id=TID, counts=6.0)
    assert "COUNTS_MISMATCH" in _codes(validate_paths(two_set_show(), spec))


def test_paths_report_bad_window_and_missing_rotate_params() -> None:
    show = with_rows(
        {
            "T1": PathRow(entity=SpotId("T1"), end=12.0),
            "T2": PathRow(entity=SpotId("T2"), style=PathStyle.ROTATE),
        }
    )
    codes = _codes(validate_paths(show, show.transition(TID)))
    assert {"PATH"} <= codes


def test_dependencies_resolve_through_store() -> None:
    show = two_set_show()
    assert "UNKNOWN_SHEET" in _codes(validate_dependencies(show))
    store = InMemorySheetStore()
    store.put(show.sheet, "mine")
    assert validate_dependencies(show, store).ok


def test_dependency_version_must_be_pinned() -> None:
    show = two_set_show().replace(dependencies={})
    assert "UNPINNED_SHEET" in _codes(validate_dependencies(show))


def test_show_flags_stale_transitions_and_zero_counts() -> None:
    show = two_set_show()
    stale = TransitionSpec(id=make_tid("2", "1"), counts=8.0)
    zero = show.set("2").replace(counts=0.0)
    broken = show.replace(transitions=(stale,), sets=(show.sets[0], zero))
    codes = _codes(validate_show(broken))
    assert {"STALE_TRANSITION", "ZERO_COUNTS"} <= codes


NOTE_AT = datetime(2026, 11, 11, tzinfo=UTC)
FAR_OFF_SHEET_M = 1_000_000.0
PAST_SHOW_COUNT = 777.0
HUGE_COUNTS = 1e308
FORM_ID = "f1"
SET_TWO = "2"
GHOST = "GHOST"


def _edited(**fields: object) -> Show:
    return two_set_show()._copied(update=fields)


def _mentions(show: Show, token: str) -> bool:
    return any(token in f"{i.where} {i.message} {i.hint}" for i in validate_show(show).issues)


def _formed(
    key: str = FORM_ID,
    members: tuple[str, ...] = ("T1", "T2"),
    form_set: str = SET_TWO,
    points_back: bool = True,
    declares: bool = True,
    form_id: str = FORM_ID,
) -> Show:
    """Builds a show with one form of set 2 that is valid unless a parameter breaks it."""
    show = two_set_show()
    form = Form(
        id=FormId(form_id),
        set=SetId(form_set),
        recipe=LINE_RECIPE,
        members=tuple(map(SpotId, members)),
    )
    rows = tuple(
        p.replace(form=key, order=members.index(p.entity))
        if points_back and p.entity in members
        else p
        for p in show.sets[1].placements
    )
    second = show.sets[1].replace(placements=rows, forms=(key,) if declares else ())
    return show._copied(update={"sets": (show.sets[0], second), "forms": {key: form}})


def _pinned_entity(entity: str = "T1", flagged: bool = True) -> Show:
    show = two_set_show()
    pinned = tuple(
        s.replace(
            placements=tuple(
                p.replace(pinned=flagged) if p.entity == entity else p for p in s.placements
            )
        )
        for s in show.sets
    )
    return show.replace(sets=pinned)


def _with_pin(show: Show, pin: Pin) -> Show:
    return show.replace(pins=(pin,))


def _set_two_with(**fields: object) -> tuple[Set, ...]:
    show = two_set_show()
    return (show.sets[0], show.sets[1]._copied(update=fields))


@pytest.mark.parametrize(
    "show",
    [
        _formed(),
        _formed(members=()),
        _with_pin(_pinned_entity(), Pin(target="entity", id="T1")),
        _edited(id="show-2"),
    ],
)
def test_valid_validation_fixtures_report_nothing(show: Show) -> None:
    assert validate_show(show).issues == ()


def test_regression_validate_show_reports_form_members_naming_unknown_spots() -> None:
    """Reports a form member that is not in the cast (audit 9.7 validation gaps)."""
    assert _mentions(_formed(members=("T1", "T2", "ZZ")), "ZZ")


def test_regression_validate_show_reports_forms_of_a_missing_set() -> None:
    """Reports a form whose set does not exist (audit 9.7 validation gaps)."""
    show = _formed(members=(), form_set=GHOST, declares=False)
    assert _mentions(show, GHOST)


def test_regression_validate_show_reports_sets_declaring_missing_forms() -> None:
    """Reports a set that lists a form that does not exist (audit 9.7 validation gaps)."""
    assert _mentions(_edited(sets=_set_two_with(forms=("ghost-form",))), "ghost-form")


def test_regression_validate_show_reports_form_keys_that_differ_from_ids() -> None:
    """Reports a form stored under a key other than its ID (audit 9.7 validation gaps)."""
    assert _mentions(_formed(key="zz"), "zz")


def test_regression_validate_show_reports_members_whose_placements_do_not_point_back() -> None:
    """Reports a form member whose placement names no form (audit 9.7 validation gaps)."""
    assert _mentions(_formed(points_back=False), FORM_ID)


def test_regression_validate_show_reports_pins_naming_missing_items() -> None:
    """Reports a form pin on a form that does not exist (audit 9.7 validation gaps)."""
    assert _mentions(_with_pin(two_set_show(), Pin(target="form", id="ghost-form")), "ghost-form")


def test_regression_validate_show_reports_pins_on_unparsable_transitions() -> None:
    """Reports a transition pin whose ID does not parse (audit 9.7 validation gaps)."""
    show = _with_pin(two_set_show(), Pin(target="transition", id="garbage"))
    assert _mentions(show, "garbage")


def test_regression_validate_show_reports_pins_that_disagree_with_placement_flags() -> None:
    """Reports a pin record whose placements are not flagged pinned (audit 9.7 validation gaps)."""
    assert _mentions(_with_pin(two_set_show(), Pin(target="entity", id="T1")), "T1")


def _note(note_id: str = "n", set_id: str = "1") -> Note:
    return Note(
        id=NoteId(note_id), text="t", anchor=Anchor.on_set(set_id), author="d", created_at=NOTE_AT
    )


def test_regression_notes_document_refuses_duplicate_note_ids() -> None:
    """Refuses two notes with one ID (audit 9.7 validation gaps). validate_show reported the pair
    while notes lived in the show; the notes document that holds them now refuses it."""
    with pytest.raises(SchemaError) as caught:
        NotesDocument(show=two_set_show().id, notes=(_note("dup"), _note("dup")))
    assert "dup" in caught.value.message


def _override(entity: str = "T1", start: float = 1.0, end: float = 2.0) -> FacingOverride:
    return FacingOverride(
        entities=(SpotId(entity),),
        mode=FacingMode.FIXED,
        value=FixedFacing(degrees=90.0),
        start=start,
        end=end,
    )


def test_regression_validate_show_reports_facing_overrides_naming_unknown_spots() -> None:
    """Reports a facing override on a spot that does not exist (audit 9.7 validation gaps)."""
    assert _mentions(_edited(facing_overrides=(_override("ZZ"),)), "ZZ")


def test_regression_validate_show_reports_facing_overrides_past_the_show() -> None:
    """Reports a facing override that starts after the show ends (audit 9.7 validation gaps)."""
    late = _override(start=PAST_SHOW_COUNT, end=PAST_SHOW_COUNT + 1)
    assert _mentions(_edited(facing_overrides=(late,)), "777")


def test_regression_validate_show_reports_selections_naming_unknown_spots() -> None:
    """Reports a named selection holding a spot that does not exist (audit 9.7 validation gaps)."""
    cast = two_set_show().cast
    selections = {"front": frozenset({"T1", "ZZ"})}
    assert _mentions(_edited(cast=cast._copied(update={"selections": selections})), "ZZ")


def test_regression_validate_show_names_the_selection_and_spot_in_context() -> None:
    """Puts the selection path and the unknown spot in the issue context."""
    cast = two_set_show().cast
    show = _edited(cast=cast._copied(update={"selections": {"front": ("T1", "ZZ")}}))
    (issue,) = [i for i in validate_show(show).issues if i.code == "UNKNOWN_SPOT"]
    assert dict(issue.context) == {"path": "cast.selections.front", "spot": "ZZ"}


def test_regression_validate_show_reports_infinite_set_counts() -> None:
    """Reports a set whose counts are infinite (audit 9.7 validation gaps)."""
    assert _mentions(_edited(sets=_set_two_with(counts=math.inf)), "inf")


def test_regression_validate_show_reports_non_finite_tempo() -> None:
    """Reports a tempo section whose tempo is infinite (audit 9.7 validation gaps)."""
    timeline = two_set_show().timeline
    tempo = timeline.tempos[0]._copied(update={"counts_per_minute": math.inf})
    show = _edited(timeline=timeline.replace(tempos=(tempo,)))
    assert _mentions(show, "inf")


def test_regression_validate_show_names_the_non_finite_field_path() -> None:
    """Puts the offending field path and value in the issue context."""
    (issue,) = validate_show(_edited(sets=_set_two_with(counts=math.inf))).issues
    assert issue.code == "NOT_FINITE"
    assert dict(issue.context) == {"path": "sets[1].counts", "value": "inf"}


def test_regression_validate_show_reports_non_finite_waypoints() -> None:
    """Reports a path waypoint with an infinite coordinate (audit 9.7 validation gaps)."""
    waypoint = Waypoint(x=1.0, y=1.0)._copied(update={"x": math.inf})
    row = PathRow(entity=SpotId("T1")).replace(waypoints=(waypoint,))
    spec = TransitionSpec(id=make_tid("1", "2"), counts=8.0, rows={SpotId("T1"): row})
    assert _mentions(_edited(transitions=(spec,)), "inf")


def test_regression_validate_show_warns_about_placements_far_off_the_sheet() -> None:
    """Warns about a placement a million meters off the sheet (audit 9.7 validation gaps)."""
    moved = (
        two_set_show()
        .sets[1]
        .with_placements({"T1": PlacementPatch(x=FAR_OFF_SHEET_M)}, force=True)
    )
    assert _mentions(_edited(sets=_set_two_with(placements=moved.placements)), "T1")


@pytest.mark.defect("UP-9.7-80")
@pytest.mark.xfail(strict=True, reason="UP-9.7-80")
def test_regression_validate_show_reports_unpinned_sheet_without_a_store() -> None:
    """Reports an unpinned sheet even when no sheet store is passed (audit 9.7 validation gaps)."""
    assert "UNPINNED_SHEET" in _codes(validate_show(_edited(dependencies={})))


def test_regression_validate_show_reports_empty_ids() -> None:
    """Reports an empty show or form ID, each alone; a note refuses an empty ID when built."""
    empty_form = _formed(key="", form_id="")
    variants = {
        "show": _edited(id=""),
        "form": empty_form,
    }
    silent = [name for name, show in variants.items() if not validate_show(show).issues]
    assert silent == []
    with pytest.raises(SchemaError, match="note"):
        _note(note_id="")


def test_regression_validate_show_reports_hyphenated_form_and_note_ids() -> None:
    """Reports an inner hyphen in form IDs, which validate_show accepted while the library still
    made such IDs; migration now renames every stored one. Notes left the show: a note refuses
    such an ID when it is built."""
    show = _formed(key="form-1", form_id="form-1")
    bad = [dict(i.context) for i in validate_show(show).issues if i.code == "BAD_ID"]
    assert bad == [{"path": "forms.form-1.id", "id": "form-1"}]
    assert validate_show(_formed(key="form_1", form_id="form_1")).issues == ()
    with pytest.raises(SchemaError, match="note-1"):
        _note(note_id="note-1")


def test_regression_validate_show_names_the_bad_id_path_in_context() -> None:
    """Puts the path of the bad ID and its value in the issue context."""
    show = two_set_show()
    renamed = show.sets[1].replace(id="a/b")
    issues = validate_show(_edited(sets=(show.sets[0], renamed))).issues
    (issue,) = [i for i in issues if i.code == "BAD_ID"]
    assert dict(issue.context) == {"path": "sets[1].id", "id": "a/b"}


def test_regression_validate_show_reports_set_ids_that_cannot_be_stored() -> None:
    """Reports a set ID that no workspace path can hold (audit 9.7 validation gaps)."""
    show = two_set_show()
    renamed = show.sets[1].replace(id="a/b")
    assert _mentions(_edited(sets=(show.sets[0], renamed)), "a/b")


def test_regression_validate_show_reports_placements_of_inactive_spots() -> None:
    """Reports an on-field placement of a spot marked inactive (audit 9.7 validation gaps)."""
    cast = two_set_show().cast
    spots = (cast.spots[0].replace(active=False), *cast.spots[1:])
    assert _mentions(_edited(cast=cast.replace(spots=spots)), "T1")


def test_regression_validate_show_reports_a_nonzero_first_set_count() -> None:
    """Reports a first set that has counts (audit 9.7 validation gaps)."""
    show = two_set_show()
    first = show.sets[0].replace(counts=3.5)
    assert _mentions(_edited(sets=(first, show.sets[1])), "3.5")


def test_regression_first_set_count_issue_carries_the_set_timing_item() -> None:
    """Gives the first-set count issue the timing item of the first set; NaN is NOT_FINITE's."""
    show = two_set_show()
    counted = _edited(sets=(show.sets[0].replace(counts=3.5), show.sets[1]))
    (issue,) = [i for i in validate_show(counted).issues if i.code == "TIME_RANGE"]
    assert issue.level == "error"
    assert ItemKey.model_validate(issue.context["item"]) == ItemKey(
        kind="set", path=("1",), role="timing"
    )
    nan_first = _edited(sets=(show.sets[0]._copied(update={"counts": math.nan}), show.sets[1]))
    assert "TIME_RANGE" not in _codes(validate_show(nan_first))


def test_regression_validate_show_reports_negative_set_counts_without_raising() -> None:
    """Reports a later set with negative counts as TIME_RANGE instead of raising."""
    report = validate_show(_edited(sets=_set_two_with(counts=-4.0)))
    (issue,) = [i for i in report.issues if i.code == "TIME_RANGE"]
    assert "-4" in issue.message
    assert ItemKey.model_validate(issue.context["item"]) == ItemKey(
        kind="set", path=("2",), role="timing"
    )


def test_regression_negative_infinite_counts_are_reported_once() -> None:
    """Leaves negative infinite counts to NOT_FINITE alone, never TIME_RANGE as well."""
    codes = [i.code for i in validate_show(_edited(sets=_set_two_with(counts=-math.inf))).issues]
    assert "NOT_FINITE" in codes
    assert "TIME_RANGE" not in codes


def test_regression_validate_show_reports_nan_counts_on_the_first_set() -> None:
    """Reports NaN counts on the first set by name (audit 9.7 validation gaps)."""
    show = two_set_show()
    first = show.sets[0]._copied(update={"counts": math.nan})
    report = validate_show(_edited(sets=(first, show.sets[1])))
    nonzero_first = _edited(sets=(show.sets[0].replace(counts=3.5), show.sets[1]))
    known_codes = _codes(validate_show(nonzero_first))
    assert any(
        "nan" in f"{i.message} {i.hint}".lower() and i.code not in known_codes
        for i in report.issues
    )


def test_regression_validate_show_reports_nan_waypoints() -> None:
    """Reports a path waypoint with a NaN coordinate (audit 9.7 validation gaps)."""
    waypoint = Waypoint(x=1.0, y=1.0)._copied(update={"y": math.nan})
    row = PathRow(entity=SpotId("T1")).replace(waypoints=(waypoint,))
    spec = TransitionSpec(id=make_tid("1", "2"), counts=8.0, rows={SpotId("T1"): row})
    assert _mentions(_edited(transitions=(spec,)), "nan")


def test_regression_validate_show_reports_comments_anchored_to_missing_items() -> None:
    """Reports a comment anchored to a set that does not exist (audit 9.7 validation gaps)."""
    validate: Callable[..., ValidationReport] = validate_show  # comments= is the audit's new API
    comment = Comment(id="c1", anchor=Anchor.on_set(GHOST), text="check")
    report = validate(two_set_show(), comments=(comment,))
    assert any(GHOST in f"{i.where} {i.message}" for i in report.issues)


def test_regression_validate_show_reports_a_show_longer_than_max_counts() -> None:
    """Reports a show whose set counts add up past MAX_COUNTS, and never raises."""
    show = two_set_show()
    long_second = show.sets[1].replace(counts=float(MAX_COUNTS))
    third = long_second.replace(id="3", key=None, counts=1.0)
    report = validate_show(_edited(sets=(show.sets[0], long_second, third)))
    (issue,) = [i for i in report.issues if i.code == "SHOW_TOO_LONG"]
    assert "MAX_COUNTS" in issue.message
    assert f"{MAX_COUNTS:,}" in issue.hint
    assert dict(issue.context) == {"total": MAX_COUNTS + 1.0, "max": MAX_COUNTS}


def test_regression_validate_show_reports_counts_whose_sum_overflows() -> None:
    """Reports set counts whose sum overflows a float as SHOW_TOO_LONG, never OverflowError."""
    show = two_set_show()
    huge = show.sets[1]._copied(update={"counts": HUGE_COUNTS})
    third = huge._copied(update={"id": "3", "key": "3"})
    report = validate_show(show._copied(update={"sets": (show.sets[0], huge, third)}))
    (issue,) = [i for i in report.issues if i.code == "SHOW_TOO_LONG"]
    assert dict(issue.context) == {"total": "inf", "max": MAX_COUNTS}


def test_regression_validate_show_warns_about_stale_forms() -> None:
    """Warns about a form its set was re-placed without, naming the form and set (ruling L-G3)."""
    report = validate_show(replaced_form_show())
    (issue,) = [i for i in report.issues if i.code == "STALE_FORM"]
    assert issue.level == "warning"
    assert "a" in issue.message
    assert "set 2" in issue.where
    assert report.ok


def test_regression_validate_show_warns_about_a_form_no_spot_stands_on() -> None:
    """Warns about a form no spot of its set stands on, however its spots left it."""
    show = two_set_show()
    first, (a,) = place(show, SET_TWO, [line_form("a", ["T1", "T2"], (0, 9), (2, 9))])
    show = with_set(show, first).replace(forms={"a": a})
    second, (c,) = place(show, SET_TWO, [line_form("c", ["T3", "T4"], (0, 5), (2, 5))])
    disjoint = with_set(show, second).replace(forms={"a": a, "c": c})
    stale = [i.where for i in validate_show(disjoint).issues if i.code == "STALE_FORM"]
    assert stale == ["set 2 form a"]
    stored = two_set_show().replace(
        forms={"row": line_form("row", ["T1"], (0, 9), (2, 9), set_id=SET_TWO)}
    )
    (issue,) = [i for i in validate_show(stored).issues if i.code == "STALE_FORM"]
    assert issue.level == "warning"
    assert issue.where == "set 2 form row"


def test_validate_show_accepts_a_set_whose_forms_are_all_listed() -> None:
    """Raises no stale-form warning when every form is listed."""
    show = replaced_form_show()
    clean = show.replace(forms={"b": show.forms[FormId("b")]})
    assert [i for i in validate_show(clean).issues if i.code == "STALE_FORM"] == []


def _item_of(show: Show, code: str) -> ItemKey:
    issue = next(i for i in validate_show(show).issues if i.code == code)
    return ItemKey.model_validate(issue.context["item"])


def test_regression_reference_issues_carry_the_item_key_of_the_item_they_concern() -> None:
    """Gives each reference issue the item key of its form, set or placement."""
    form = ItemKey(kind="form", path=(FORM_ID,))
    assert _item_of(_formed(members=("T1", "T2", "ZZ")), "UNKNOWN_SPOT") == form
    assert _item_of(_formed(form_set=GHOST, declares=False), "UNKNOWN_SET") == form
    declared = _edited(sets=_set_two_with(forms=("ghost-form",)))
    assert _item_of(declared, "UNKNOWN_FORM") == ItemKey(kind="set", path=("2",), role="forms")
    placed = _item_of(_formed(points_back=False), "MEMBER_MISMATCH")
    assert (placed.kind, placed.path[0], placed.role) == ("placement", "2", "drill")


def _renumbered(show: Show) -> Show:
    second = show.sets[1].replace(key="9")
    return show._copied(update={"sets": (show.sets[0], second)})


def test_regression_reference_item_paths_use_set_keys_not_display_ids() -> None:
    """Names the set key, not the display ID, in set and placement item paths."""
    declared = _renumbered(_edited(sets=_set_two_with(forms=("ghost-form",))))
    assert _item_of(declared, "UNKNOWN_FORM") == ItemKey(kind="set", path=("9",), role="forms")
    placed = _item_of(_renumbered(_formed(points_back=False)), "MEMBER_MISMATCH")
    assert placed.path[0] == "9"


def test_regression_reference_issue_names_the_unknown_member() -> None:
    """Puts the unknown spot ID in the issue context."""
    issue = next(
        i
        for i in validate_show(_formed(members=("T1", "T2", "ZZ"))).issues
        if i.code == "UNKNOWN_SPOT"
    )
    assert issue.context["spot"] == "ZZ"


def test_regression_member_check_runs_for_forms_keyed_apart_from_their_id() -> None:
    """Reports a mismatched member of a form stored under a key other than its ID."""
    codes = [i.code for i in validate_show(_formed(key="zz")).issues]
    assert "MEMBER_MISMATCH" in codes


def _issues(show: Show, code: str) -> list[ValidationIssue]:
    return [i for i in validate_show(show).issues if i.code == code]


def test_regression_pin_issues_carry_the_pin_item_key() -> None:
    """Names the pin item in each pin issue, a transition by its stored folder."""
    pins = (Pin(target="form", id="ghost"), Pin(target="transition", id="1->2"))
    show = with_rows({"T1": PathRow(entity=SpotId("T1"), start=2.0)}).replace(pins=pins)
    assert _item_of(show, "UNKNOWN_PIN") == ItemKey(kind="pin", path=("form", "ghost"))
    assert _item_of(show, "PIN_MISMATCH") == ItemKey(kind="pin", path=("transition", "1-2"))


def test_regression_validate_show_reports_a_pin_on_a_missing_transition() -> None:
    """Reports a transition pin that parses but names no consecutive pair."""
    show = two_set_show().replace(pins=(Pin(target="transition", id="2->1"),))
    assert [i.code for i in validate_show(show).issues] == ["UNKNOWN_PIN"]


def test_regression_validate_show_accepts_a_pin_made_by_pin() -> None:
    """Reports nothing for pins that pin() flagged, on every target."""
    show = pin(_formed(), "form", FORM_ID)
    show = pin(pin(pin(show, "entity", "T1"), "set", "2"), "transition", "1->2")
    assert validate_show(show).ok


def test_regression_validate_show_reports_a_dangling_set_pin_colliding_with_a_key() -> None:
    """Reports a set pin on a missing set whose ID is another set's key, without raising."""
    base = two_set_show()
    renumbered = base.sets[1]._copied(update={"key": "9"})
    show = base.replace(
        sets=(base.sets[0], renumbered),
        pins=(Pin(target="set", id="9"), Pin(target="set", id="2")),
    )
    (issue,) = _issues(show, "UNKNOWN_PIN")
    assert issue.context["id"] == "9"


def test_regression_facing_override_issues_carry_the_overrides_item_key() -> None:
    """Names the facing_override item in override issues."""
    show = _edited(facing_overrides=(_override("ZZ", start=PAST_SHOW_COUNT, end=800.0),))
    for code in ("UNKNOWN_SPOT", "PAST_THE_SHOW"):
        assert _item_of(show, code) == ItemKey(kind="facing_override", path=())


def test_regression_transition_pin_allows_a_spot_added_after_it() -> None:
    """Reports nothing when a spot joins a transition-pinned pair, since it has no row yet."""
    show = add_spot(pin(two_set_show(), "transition", "1->2"), (1.0, 2.0), "trumpets", "2")
    assert validate_show(show).ok


def test_regression_transition_pin_reports_an_existing_unlocked_row() -> None:
    """Reports a transition pin whose stored row is not locked."""
    show = with_rows({"T2": PathRow(entity=SpotId("T2"), start=2.0)})
    (issue,) = _issues(show.replace(pins=(Pin(target="transition", id="1->2"),)), "PIN_MISMATCH")
    assert "T2" in issue.message


def test_bad_transition_pin_issue_names_the_raw_pin_id() -> None:
    """Names an unparsable transition pin by its raw ID, since no set keys can be read from it."""
    show = two_set_show().replace(pins=(Pin(target="transition", id="garbage"),))
    assert _item_of(show, "BAD_TRANSITION") == ItemKey(kind="pin", path=("transition", "garbage"))


def _mismatch_messages(show: Show) -> dict[tuple[str, str], str]:
    issues = _issues(show, "PIN_MISMATCH")
    return {(str(i.context["target"]), str(i.context["id"])): i.message for i in issues}


def test_pin_mismatch_names_every_unflagged_item_of_each_pin() -> None:
    """Names, per pin, its unflagged placements in show order, then its unlocked forms.

    An entity pin skips the other spots of a set whose ID equals the spot's, and a set pin skips a
    stale form, one stamped with the set whose spots stand on another form.
    """
    row = line_form("row", ["T1", "T2"], (0, 12), (2, 12), set_id=SET_TWO)
    pins = (
        Pin(target="entity", id="T1"),
        Pin(target="set", id=SET_TWO),
        Pin(target="form", id="row"),
    )
    show = two_set_show().replace(forms={"row": row}, pins=pins)
    assert _mismatch_messages(show) == {
        ("entity", "T1"): "the entity pin on T1 leaves 2 locked item(s) unflagged: 1 T1, 2 T1",
        ("set", SET_TWO): "the set pin on 2 leaves 5 locked item(s) unflagged:"
        " 2 T1, 2 T2, 2 T3, 2 T4, row",
        ("form", "row"): "the form pin on row leaves 1 locked item(s) unflagged: row",
    }
    base = two_set_show()
    named_like_a_spot = base.sets[1]._copied(update={"id": "T1", "key": "T1"})
    collided = base.replace(sets=(base.sets[0], named_like_a_spot), pins=pins[:1])
    assert _mismatch_messages(collided) == {
        ("entity", "T1"): "the entity pin on T1 leaves 2 locked item(s) unflagged: 1 T1, T1 T1",
    }
    stale = row.replace(id=FormId("stale"))
    on_row = {e: PlacementPatch(form=FormId("row"), order=i) for i, e in enumerate(("T1", "T2"))}
    listing = base.sets[1].replace(forms=("row",)).with_placements(on_row)
    with_stale = base.replace(
        sets=(base.sets[0], listing), forms={"row": row, "stale": stale}, pins=pins[1:2]
    )
    assert _mismatch_messages(with_stale) == {
        ("set", SET_TWO): "the set pin on 2 leaves 5 locked item(s) unflagged:"
        " 2 T1, 2 T2, 2 T3, 2 T4, row",
    }


def test_regression_entity_pin_check_visits_only_unflagged_placements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks each entity pin against its unflagged placements alone, not every set's spots."""
    show = two_set_show()
    for number in range(3, 21):
        show = add_set(show, str(number), 8.0)
    for spot in show.cast.ids():
        show = pin(show, "entity", spot)
    first = show.sets[0].replace(
        placements=tuple(p.replace(pinned=False) for p in show.sets[0].placements)
    )
    show = show.replace(sets=(first, *show.sets[1:]))
    calls: list[str] = []

    def counted(held: Sequence[Pin], set_id: str, entity: str) -> bool:
        calls.append(entity)
        return covers_placement(held, set_id, entity)

    monkeypatch.setattr(validate_pins, "covers_placement", counted)
    assert len(_mismatch_messages(show)) == len(show.pins)
    assert sorted(calls) == sorted(show.cast.ids())


def test_regression_validate_show_reports_a_facing_override_selector_that_does_not_resolve() -> (
    None
):
    """Reports a facing override whose selector names a spot outside the cast."""
    override = _override().replace(entities="T1 + ZZ")
    (issue,) = _issues(_edited(facing_overrides=(override,)), "UNKNOWN_SPOT")
    assert issue.context["override"] == 0
    assert "ZZ" in issue.message


def test_regression_validate_show_reports_placements_naming_a_form_their_set_does_not_list() -> (
    None
):
    """Reports a member naming a form its set does not list, as rebuild once left a set."""
    show = two_set_show()
    form = Form(id=FormId("f"), set=SetId("2"), recipe=LINE_RECIPE, members=(SpotId("T1"),))
    placed = show.set("2").with_placements({"T1": PlacementPatch(form=FormId("f"), order=0)})
    unlisted = show._copied(update={"forms": {"f": form}, "sets": (show.sets[0], placed)})
    issues = [i for i in validate_show(unlisted).issues if i.code == "UNLISTED_FORM"]
    assert [(i.level, i.where) for i in issues] == [("error", "set 2 T1")]
    assert "rebuild" in issues[0].hint
    item = _item_of(unlisted, "UNLISTED_FORM")
    assert (item.kind, item.path, item.role) == ("placement", ("2", "T1"), "drill")
    listed = unlisted.replace(sets=(show.sets[0], placed.replace(forms=("f",))))
    assert validate_show(listed).ok


def _unlisted_hint(show: Show) -> str:
    return next(i.hint for i in validate_show(show).issues if i.code == "UNLISTED_FORM")


def test_regression_unlisted_form_hint_names_rebuild_only_where_rebuild_lists_the_form() -> None:
    """Names rebuild, which lists the form whatever else its set lists, or clearing the form."""
    show = two_set_show()
    form = Form(id=FormId("f"), set=SetId("2"), recipe=LINE_RECIPE, members=(SpotId("T1"),))
    placed = show.set("2").with_placements({"T1": PlacementPatch(form=FormId("f"), order=0)})
    unlisted = show._copied(update={"forms": {"f": form}, "sets": (show.sets[0], placed)})
    assert _unlisted_hint(unlisted).startswith("rebuild the form")
    assert "UNLISTED_FORM" not in _codes(validate_show(rebuild(unlisted, "f")))
    other = form.replace(id=FormId("g"), members=(SpotId("T2"),))
    listing = unlisted._copied(
        update={
            "forms": {"f": form, "g": other},
            "sets": (show.sets[0], placed.replace(forms=("g",))),
        }
    )
    hint = _unlisted_hint(listing)
    assert hint.startswith("rebuild the form")
    assert "clear" in hint
    assert rebuild(listing, "f").set("2").forms == ("g", "f")
