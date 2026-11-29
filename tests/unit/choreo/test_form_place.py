#!/usr/bin/env python3

"""
test_form_place.py --- tests building sets from forms, reading members back and rebuilding forms

Contains:
    test_regression_place_clears_references_to_forms_no_longer_placed: leaves no spot pointing at a
        form the set no longer places
    test_regression_filled_forms_accepts_a_pinned_member_slot_left_open: reads a form back when a
        pinned member left its slot open
    test_regression_place_keeps_forms_that_pinned_placements_reference: keeps a form listed while a
        pinned placement still points at it
    test_regression_filled_forms_compacts_a_pinned_member_and_gapped_matches: keeps a pinned member
        in place and each matched spot on its own slot, gaps typed as open slots
    test_regression_filled_forms_accepts_matched_spots_in_nearest_open_slots: reads a form back when
        matched spots took non-lowest open slots
    test_regression_place_returns_the_set_and_the_filled_forms: returns the placed set together with
        its filled forms
    test_regression_rebuild_keeps_path_rows_of_members_that_did_not_move: keeps stored path rows of
        members that stay put
    test_regression_rebuild_ignores_locked_rows_when_nothing_moves: does not raise LockedError for a
        locked row of a member that does not move
    test_regression_rebuild_force_moves_pinned_members: moves a pinned member when the caller passes
        force=True
    test_regression_rebuild_keeps_the_pin_flag_of_a_forced_member: keeps pinned=True on a pinned
        member that a forced rebuild moved
    test_regression_rebuild_raises_for_a_locked_row_of_a_moved_member: still raises LockedError
        without force when the member of a locked row moves
    test_regression_rebuild_regenerates_facing_and_keeps_rows_of_unmoved_members: regenerates
        the facing of a member whose position did not change, and keeps its rows
    test_regression_rebuild_refuses_a_form_the_set_no_longer_places: raises STALE_FORM instead
        of pulling spots back onto a form the set dropped
    test_regression_rebuild_after_place_moves_nobody_on_a_sparse_form: keeps every spot where
        place() put it when the filled sparse form is rebuilt
    test_regression_place_matches_spots_into_the_typed_open_slots_of_a_gapped_form: fills only the
        open slots of a form whose members hold gaps
    test_regression_filled_forms_stores_the_slot_each_spot_stands_on: keeps a gapped slot order as
        open slots instead of compacting it
    test_regression_rebuild_keeps_the_note_of_a_forced_move: keeps a spot's note when a forced
        rebuild moves it
    test_regression_place_rejects_a_text_form_with_fewer_members_than_slots: refuses to match
        unrelated spots into the letters of a text form that lost members
    test_regression_rebuild_rejects_a_text_form_left_short_by_delete_spots: raises
        MEMBER_COUNT_MISMATCH instead of drawing only some of the slots
    test_regression_rebuild_lists_a_stored_form_its_set_owns_without_listing: lists the rebuilt
        form, and every other form the set owned, on a set that listed none
    test_regression_replay_of_a_rebuilt_unlisted_form_equals_head: replays the events of a
        rebuild of a form the set did not list to the saved head show
    test_regression_place_lists_its_forms_by_id_so_a_re_place_replays: lists placed forms by ID,
        so re-placing stored forms in another order replays to the saved head show
"""

from datetime import UTC, datetime, timedelta

import pytest

from e8s.cast.spots import delete_spots
from e8s.choreo.form_models import Form
from e8s.choreo.form_place import filled_forms, place, rebuild
from e8s.choreo.forms import circle_form, line_form, text_form
from e8s.choreo.match_models import MatchOptions
from e8s.choreo.match_ops import with_set
from e8s.choreo.models import PlacementPatch, Set
from e8s.core.errors import (
    E8sError,
    LockedError,
    MatchError,
    SchemaError,
    SpacingError,
    UnknownRefError,
)
from e8s.core.ids import SpotId
from e8s.core.util import approx_equal
from e8s.show.events import apply_event, events_since
from e8s.show.models import Show
from e8s.show.show_io import load_show, save_show
from tests.fixtures.shows import two_set_show
from tests.helpers import open_session, pin_spot, replaced_form_show, with_curve_rows

TID = ("1", "2")
ROW_SPOTS = ("T1", "T3")
AT = datetime(2026, 11, 28, tzinfo=UTC)


def test_place_puts_members_on_their_slots() -> None:
    placed, _ = place(
        two_set_show(), "2", [line_form("f", ["T4", "T3", "T2", "T1"], (0, 9), (6, 9))]
    )
    assert [placed.get(e).x for e in ("T4", "T3", "T2", "T1")] == [0.0, 2.0, 4.0, 6.0]
    assert placed.forms == ("f",)
    assert placed.get("T4").form == "f"


def test_place_matches_unassigned_spots_into_open_slots() -> None:
    form = line_form("f", [], (6, 12), (0, 12), n=4)
    placed, _ = place(two_set_show(), "2", [form])
    assert [placed.get(e).x for e in ("T1", "T2", "T3", "T4")] == [0.0, 2.0, 4.0, 6.0]
    assert [placed.get(e).order for e in ("T1", "T2", "T3", "T4")] == [3, 2, 1, 0]


def test_place_passes_match_options() -> None:
    form = line_form("f", [], (0, 12), (6, 12), n=4)
    placed, _ = place(two_set_show(), "2", [form], MatchOptions(pinned={SpotId("T1"): 3}))
    assert placed.get("T1").x == 6.0


def test_place_leaves_pinned_placements_alone() -> None:
    show = pin_spot(two_set_show(), "2", "T1")
    placed, _ = place(show, "2", [line_form("f", ["T1", "T2"], (0, 15), (2, 15))])
    assert placed.get("T1").point == (0.0, 9.0)
    assert placed.get("T2").point == (2.0, 15.0)


def test_place_rejects_overlapping_forms_and_too_few_slots() -> None:
    show = two_set_show()
    with pytest.raises(SchemaError):
        place(
            show,
            "2",
            [line_form("a", ["T1"], (0, 0), (1, 0)), line_form("b", ["T1"], (0, 1), (1, 1))],
        )
    with pytest.raises(MatchError, match="open slots"):
        place(show, "2", [line_form("a", ["T1"], (0, 9), (6, 9), n=2)])


def test_place_in_first_set_needs_members() -> None:
    with pytest.raises(MatchError, match="first set"):
        place(two_set_show(), "1", [line_form("a", [], (0, 9), (6, 9), n=4)])


def test_place_with_spare_slots_keeps_them_open() -> None:
    form = line_form("f", ["T1"], (0, 12), (12, 12), n=6)
    placed, (filled,) = place(two_set_show(), "2", [form], MatchOptions(pinned={SpotId("T4"): 4}))
    orders = sorted(p.order for p in placed.placements if p.order is not None)
    assert len(orders) == 4
    assert orders == [0, 1, 2, 5]
    assert sorted(filled.spots) == ["T1", "T2", "T3", "T4"]
    assert filled.members[0] == "T1"


def test_filled_forms_reads_members_back_in_slot_order() -> None:
    form = circle_form("c", [], (0, 10), 3.0, n=4)
    placed, _ = place(two_set_show(), "2", [form])
    (filled,) = filled_forms(placed, [form])
    assert filled.set == "2"
    assert sorted(filled.spots) == ["T1", "T2", "T3", "T4"]
    assert [placed.get(m).order for m in filled.spots] == [0, 1, 2, 3]


def test_rebuild_regenerates_and_drops_neighbouring_rows() -> None:
    form = line_form("row", ["T1", "T2", "T3", "T4"], (0, 14), (6, 14), set_id="2")
    show = with_curve_rows(two_set_show(), ROW_SPOTS).replace(forms={"row": form})
    rebuilt = rebuild(show, "row")
    assert approx_equal([rebuilt.set("2").get(e).y for e in ("T1", "T4")], [14.0, 14.0])
    assert rebuilt.transition(TID).rows == {}


def test_rebuild_respects_pins_and_locked_rows() -> None:
    form = line_form("row", ["T1", "T2", "T3", "T4"], (0, 14), (6, 14), set_id="2")
    pinned = pin_spot(with_curve_rows(two_set_show(), ROW_SPOTS), "2", "T1").replace(
        forms={"row": form}
    )
    rebuilt = rebuild(pinned, "row")
    assert rebuilt.set("2").get("T1").point == (0.0, 9.0)
    assert list(rebuilt.transition(TID).rows) == ["T1"]
    locked = with_curve_rows(two_set_show(), ROW_SPOTS, locked=True).replace(forms={"row": form})
    with pytest.raises(LockedError):
        rebuild(locked, "row")
    assert rebuild(locked, "row", force=True).transition(TID).rows == {}


def test_rebuild_unknown_form_suggests_close_id() -> None:
    form = line_form("row", ["T1"], (0, 14), (6, 14), set_id="2")
    show = two_set_show().replace(forms={"row": form})
    with pytest.raises(UnknownRefError) as caught:
        rebuild(show, "rows")
    assert "row" in caught.value.hint


UPSTAGE_ROW_Y = 12.0
SPARSE_SLOTS = 6
FORM_COORD_TOL = 1e-6


def _row_show() -> Show:
    row = line_form("row", ["T1", "T2", "T3", "T4"], (0, 9), (6, 9), set_id="2")
    return two_set_show().replace(forms={"row": row})


def test_regression_place_clears_references_to_forms_no_longer_placed() -> None:
    """Leaves no spot pointing at a form the set no longer places (audit 9.6; P0 #12)."""
    show = two_set_show()
    first, _ = place(show, "2", [line_form("a", ["T1", "T2", "T3", "T4"], (0, 9), (6, 9))])
    again, _ = place(with_set(show, first), "2", [line_form("b", ["T3", "T4"], (0, 12), (2, 12))])
    referenced = {p.form for p in again.placements if p.form is not None}
    assert referenced <= set(again.forms)
    assert "a" not in referenced


def test_regression_filled_forms_accepts_a_pinned_member_slot_left_open() -> None:
    """Reads a form back when a pinned member left its slot open (audit 9.6; P0 #12)."""
    show = pin_spot(two_set_show(), "2", "T1")
    form = line_form("f", ["T1", "T2"], (0, 15), (2, 15))
    placed, _ = place(show, "2", [form])
    assert "T2" in filled_forms(placed, [form])[0].members


def test_regression_filled_forms_accepts_matched_spots_in_nearest_open_slots() -> None:
    """Reads a form back when matched spots took non-lowest open slots (audit 9.6; P0 #12)."""
    form = line_form("f", ["T1"], (10, 9), (0, 9), n=SPARSE_SLOTS)
    placed, _ = place(two_set_show(), "2", [form])
    orders = sorted(p.order for p in placed.placements if p.order is not None)
    assert orders != list(range(len(orders)))
    assert filled_forms(placed, [form])[0].members[0] == "T1"


def test_regression_place_returns_the_set_and_the_filled_forms() -> None:
    """Returns the placed set together with its filled forms (audit 9.6; P0 #12)."""
    form = line_form("f", [], (6, 12), (0, 12), n=4)
    result = place(two_set_show(), "2", [form])
    assert isinstance(result, tuple)
    _, filled = result
    assert filled[0].members == ("T4", "T3", "T2", "T1")


def test_regression_place_keeps_forms_that_pinned_placements_reference() -> None:
    """Keeps a form listed while a pinned placement still points at it (G-R5)."""
    show = two_set_show()
    first, _ = place(show, "2", [line_form("a", ["T1", "T2"], (0, 9), (2, 9), n=2)])
    pinned = pin_spot(with_set(show, first), "2", "T1")
    again, _ = place(pinned, "2", [line_form("b", ["T3", "T4"], (0, 12), (2, 12))])
    assert again.forms == ("a", "b")
    assert again.get("T1").form == "a"
    assert again.get("T2").form is None
    assert again.get("T2").order is None


def test_regression_filled_forms_compacts_a_pinned_member_and_gapped_matches() -> None:
    """Keeps a pinned member in place and each matched spot on its slot, gaps typed (G-R4)."""
    show = pin_spot(two_set_show(), "2", "T1")
    form = line_form("f", ["T1", "T2"], (0, 15), (10, 15), n=SPARSE_SLOTS)
    placed, (filled,) = place(show, "2", [form], MatchOptions(pinned={SpotId("T4"): 3}))
    orders = sorted(p.order for p in placed.placements if p.order is not None)
    assert orders != list(range(len(orders)))
    assert filled.members[:2] == ("T1", "T2")
    assert {m for m in filled.members if m is not None} == {"T1", "T2", "T3", "T4"}
    assert filled.members[-1] == "T4"
    assert filled.members.index("T4") == placed.get("T4").order


def test_filled_forms_rejects_two_spots_on_one_slot() -> None:
    form = line_form("f", [], (0, 12), (6, 12), n=4)
    placed, _ = place(two_set_show(), "2", [form])
    clash = placed.with_placements({"T2": PlacementPatch(order=placed.get("T1").order)})
    with pytest.raises(SchemaError, match="one slot"):
        filled_forms(clash, [form])


def test_regression_rebuild_keeps_path_rows_of_members_that_did_not_move() -> None:
    """Keeps stored path rows of members that stay put (audit 9.6)."""
    show = with_curve_rows(_row_show(), ROW_SPOTS)
    rows = rebuild(show, "row").transition(TID).rows
    assert set(rows) == set(ROW_SPOTS)


def test_regression_rebuild_ignores_locked_rows_when_nothing_moves() -> None:
    """Does not raise LockedError for a locked row of a member that does not move (audit 9.6)."""
    show = with_curve_rows(_row_show(), ROW_SPOTS, locked=True)
    rows = rebuild(show, "row").transition(TID).rows
    assert set(rows) == set(ROW_SPOTS)


def test_regression_rebuild_force_moves_pinned_members() -> None:
    """Moves a pinned member when the caller passes force=True (audit 9.6; P0 #13)."""
    show = pin_spot(_row_show(), "2", "T1")
    moved = line_form("row", ["T1", "T2", "T3", "T4"], (0, UPSTAGE_ROW_Y), (6, UPSTAGE_ROW_Y))
    show = show.replace(forms={"row": moved.replace(set="2")})
    placed = rebuild(show, "row", force=True).set("2")
    assert approx_equal(placed.get("T1").point, (0.0, UPSTAGE_ROW_Y), abs_tol=FORM_COORD_TOL)


def test_regression_rebuild_keeps_the_pin_flag_of_a_forced_member() -> None:
    """Keeps pinned=True on a pinned member that a forced rebuild moved (G-R7)."""
    show = pin_spot(_row_show(), "2", "T1")
    moved = line_form("row", ["T1", "T2", "T3", "T4"], (0, UPSTAGE_ROW_Y), (6, UPSTAGE_ROW_Y))
    show = show.replace(forms={"row": moved.replace(set="2")})
    placed = rebuild(show, "row", force=True).set("2")
    assert placed.get("T1").y == UPSTAGE_ROW_Y
    assert placed.get("T1").pinned


def test_regression_rebuild_raises_for_a_locked_row_of_a_moved_member() -> None:
    """Raises LockedError without force when the member of a locked row moves (G-R6)."""
    show = with_curve_rows(_row_show(), ROW_SPOTS, locked=True)
    moved = line_form("row", ["T1", "T2", "T3", "T4"], (0, UPSTAGE_ROW_Y), (6, UPSTAGE_ROW_Y))
    show = show.replace(forms={"row": moved.replace(set="2")})
    with pytest.raises(LockedError):
        rebuild(show, "row")
    assert set(rebuild(show, "row", force=True).transition(TID).rows) == set()


def test_regression_rebuild_regenerates_facing_and_keeps_rows_of_unmoved_members() -> None:
    """Regenerates facing of members whose position did not change, keeping their rows (G-R11)."""
    base = with_curve_rows(_row_show(), ROW_SPOTS)
    expected = base.set("2").get("T1").facing
    turned = with_set(
        base, base.set("2").with_placements({"T1": PlacementPatch(facing=45.0, note="n")})
    )
    rebuilt = rebuild(turned, "row")
    assert set(rebuilt.transition(TID).rows) == set(ROW_SPOTS)
    assert rebuilt.set("2").get("T1").facing == expected
    assert rebuilt.set("2").get("T1").note == "n"


def test_regression_rebuild_refuses_a_form_the_set_no_longer_places() -> None:
    """Refuses to pull spots back onto a form its set dropped (lane G review)."""
    show = replaced_form_show()
    with pytest.raises(E8sError) as caught:
        rebuild(show, "a")
    assert caught.value.code == "STALE_FORM"
    assert caught.value.context == {"form": "a", "set": "2", "set_forms": ["b"]}


def test_regression_rebuild_after_place_moves_nobody_on_a_sparse_form() -> None:
    """Keeps every spot in place when a filled sparse form is rebuilt (lane G review; G-R4)."""
    show = two_set_show()
    form = line_form("f", ["T1"], (0, UPSTAGE_ROW_Y), (12, UPSTAGE_ROW_Y), n=SPARSE_SLOTS)
    placed, (filled,) = place(show, "2", [form], MatchOptions(pinned={SpotId("T4"): 4}))
    stored = with_set(show, placed).replace(forms={"f": filled})
    rebuilt = rebuild(stored, "f").set("2")
    for before in placed.placements:
        assert approx_equal(rebuilt.get(before.entity).point, before.point, abs_tol=FORM_COORD_TOL)


def test_regression_place_matches_spots_into_the_typed_open_slots_of_a_gapped_form() -> None:
    """Fills only the open slots of a form whose members hold gaps (lane G)."""
    form = line_form("f", ["T1", "T2", "T3"], (0, 12), (10, 12), n=SPARSE_SLOTS)
    gapped = form.replace(members=("T1", None, "T3"))
    placed, (filled,) = place(two_set_show(), "2", [gapped])
    assert placed.get("T1").order == 0
    assert placed.get("T3").order == 2
    assert placed.get("T2").order in (1, 3, 4, 5)
    assert placed.get("T4").order in (1, 3, 4, 5)
    assert filled.members[0] == "T1"
    assert filled.members[2] == "T3"


def test_regression_filled_forms_stores_the_slot_each_spot_stands_on() -> None:
    """Keeps a gapped slot order as open slots instead of compacting it (lane G)."""
    form = line_form("f", ["T1"], (0, 12), (10, 12), n=SPARSE_SLOTS)
    placed, _ = place(two_set_show(), "2", [form], MatchOptions(pinned={SpotId("T4"): 4}))
    (filled,) = filled_forms(placed, [form])
    for index, member in enumerate(filled.members):
        assert member is None or placed.get(member).order == index
    assert None in filled.members
    assert filled.members[placed.get("T4").order or 0] == "T4"


def test_regression_rebuild_keeps_the_note_of_a_forced_move() -> None:
    """Keeps a spot's note when a forced rebuild moves it (plan appendix A row 9)."""
    base = _row_show()
    noted = pin_spot(
        with_set(base, base.set("2").with_placements({"T1": PlacementPatch(note="n")})), "2", "T1"
    )
    moved = line_form("row", ["T1", "T2", "T3", "T4"], (0, UPSTAGE_ROW_Y), (6, UPSTAGE_ROW_Y))
    stored = noted.replace(forms={"row": moved.replace(set="2")})
    rebuilt = rebuild(stored, "row", force=True).set("2")
    assert approx_equal(rebuilt.get("T1").point, (0.0, UPSTAGE_ROW_Y), abs_tol=FORM_COORD_TOL)
    assert rebuilt.get("T1").note == "n"
    assert rebuilt.get("T1").pinned


def test_regression_place_rejects_a_text_form_with_fewer_members_than_slots() -> None:
    """A text form left short by delete_spots never takes spots from the previous set."""
    members = ["T1", "T2", "A", "B", "C", "D"]
    full = text_form("t", members, "L", fonts=["simplex"], height=2.0, at=(0, 9), n=6)
    short = full.replace(members=("T1", "T2"))
    with pytest.raises(SpacingError) as caught:
        place(two_set_show(), "2", [short])
    assert caught.value.code == "MEMBER_COUNT_MISMATCH"
    assert caught.value.context == {"form": "t", "n": 6, "members": 2}
    assert caught.value.hint.startswith("add 4 more spots; ")
    assert "edit_text_count" in caught.value.hint


def test_regression_rebuild_rejects_a_text_form_left_short_by_delete_spots() -> None:
    """A text form that lost a member to delete_spots never rebuilds with a letter missing."""
    show = two_set_show()
    dash = text_form("dash", ["T1", "T2", "T3", "T4"], "-", fonts=["simplex"], height=2.0,
                     at=(0, 9), n=4)  # fmt: skip
    placed, (filled,) = place(show, "2", [dash])
    stored = with_set(show, placed).replace(forms={"dash": filled})
    short = delete_spots(stored, "T4")
    with pytest.raises(SpacingError) as caught:
        rebuild(short, "dash")
    assert caught.value.code == "MEMBER_COUNT_MISMATCH"
    assert caught.value.context == {"form": "dash", "n": 4, "members": 3}
    assert "edit_text_count" in caught.value.hint


def test_regression_rebuild_lists_a_stored_form_its_set_owns_without_listing() -> None:
    """A set that listed no forms lists the rebuilt form and keeps owning its other forms."""
    show = two_set_show()
    row = line_form("row", ["T1", "T2"], (0, 12), (4, 12), set_id="2")
    other = line_form("arc", ["T3"], (0, 6), (4, 6), set_id="2")
    rebuilt = rebuild(show.replace(forms={"row": row, "arc": other}), "row").set("2")
    assert rebuilt.get("T1").form == "row"
    assert rebuilt.forms == ("arc", "row")


def test_regression_replay_of_a_rebuilt_unlisted_form_equals_head() -> None:
    """Events of a rebuild on a set that listed no forms replay to the saved head show."""
    _, agent, designer = open_session(two_set_show(), AT)
    start = designer.revision
    base = load_show(designer)
    row = line_form("row", ["T1", "T2", "T3"], (0, 5), (4, 5), set_id="1")
    save_show(designer, rebuild(base.replace(forms={"row": row}), "row"), AT + timedelta(minutes=1))
    replayed = base
    for event in events_since(agent, start):
        replayed = apply_event(replayed, event)
    head = load_show(designer)
    assert replayed.replace(revision=head.revision) == head
    assert head.set("1").forms == ("row",)


def _stored(show: Show, placed: tuple[Set, list[Form]]) -> Show:
    """Stores a placed set and its filled forms in the show."""
    edited, filled = placed
    return with_set(show, edited).replace(forms={**show.forms, **{f.id: f for f in filled}})


def test_regression_place_lists_its_forms_by_id_so_a_re_place_replays() -> None:
    """Lists placed forms by ID, so re-placing stored forms in another order replays to head."""
    front = line_form("a", ["T1", "T2"], (0, 9), (2, 9))
    back = line_form("b", ["T3", "T4"], (0, 12), (2, 12))
    show = two_set_show()
    assert place(show, "2", [back, front])[0].forms == ("a", "b")
    _, agent, designer = open_session(_stored(show, place(show, "2", [front, back])), AT)
    start = designer.revision
    base = load_show(designer)
    again = [base.forms[back.id], base.forms[front.id]]
    save_show(designer, _stored(base, place(base, "2", again)), AT + timedelta(minutes=1))
    replayed = base
    for event in events_since(agent, start):
        replayed = apply_event(replayed, event)
    head = load_show(designer)
    assert replayed.replace(revision=head.revision) == head
    assert head.set("2").forms == ("a", "b")
