#!/usr/bin/env python3

"""
test_sections.py --- tests splitting shows into movements and joining them back

Contains:
    test_regression_join_after_split_restores_the_show: restores the show exactly when its two split
        sections are joined again
    test_regression_join_after_split_keeps_markers_that_repeat_a_label: keeps a marker whose label
        repeats at another count across split and join
    test_regression_join_after_split_keeps_one_facing_override_across_the_split: rejoins a facing
        override cut by a split into one override
    test_regression_split_does_not_leave_a_ramp_longer_than_its_section: clips a tempo ramp to the
        length of the section it ends up in
    test_regression_split_drops_audio_whose_section_starts_after_the_half_ends: keeps an audio track
        out of a half that ends before the track's section
    test_regression_split_puts_a_cue_in_one_half_only: keeps cue c1 in a single half of a split
    test_split_then_join_keeps_a_stale_form: carries a stale form into its section so a rejoin
        restores the show
    test_regression_join_keeps_one_pin_per_target: keeps the first half's pin when both halves pin
        one spot or the shared set, so the joined show can be stored
    test_regression_join_never_brings_a_stale_transition_to_life: drops a stale spec with locked
        rows and its pin on the pair a join makes adjacent
"""

from datetime import UTC, datetime

import pytest

from e8s.cast.spots import delete_spots
from e8s.choreo.form_models import Form
from e8s.choreo.models import PlacementPatch
from e8s.choreo.path_models import FacingMode, FacingOverride, FixedFacing, TransitionSpec
from e8s.core.errors import SchemaError, TimelineError
from e8s.core.ids import FormId, SetId, SpotId, make_tid
from e8s.core.util import approx_equal
from e8s.show.documents import encode_show
from e8s.show.manage import add_set, remove_set
from e8s.show.models import Pin, PinTarget, Show
from e8s.show.pinning import pin
from e8s.show.renumber import renumber
from e8s.show.sections import join_sections, split_section
from e8s.show.set_queries import index
from e8s.time.clock import count_to_seconds, tempo_at
from e8s.time.models import (
    AudioTrack,
    Cue,
    Hold,
    Marker,
    MeasureSetting,
    TempoSection,
)
from tests.fixtures.recipes import LINE_RECIPE
from tests.fixtures.shows import two_set_show
from tests.golden.opener import opener_show
from tests.helpers import replaced_form_show

AT = datetime(2026, 11, 11, tzinfo=UTC)
TOL = 1e-9


def _four_sets() -> Show:
    show = add_set(add_set(two_set_show(), "3", 4.0), "4", 8.0)
    timeline = show.timeline._copied(
        update={
            "tempos": (
                TempoSection(at_count=0.0, counts_per_minute=120.0, ramp_to=60.0, ramp_counts=16.0),
            ),
            "holds": (Hold(at_count=12.0, seconds=2.0), Hold(at_count=4.0, seconds=1.0)),
            "markers": (Marker(label="hit", at_count=14.0),),
            "measures": MeasureSetting(counts_per_measure=4.0),
            "audio": (AudioTrack(file="a.wav", label="music", sync_offset_s=1.0),),
        }
    )
    override = FacingOverride(
        entities=(SpotId("T1"),),
        mode=FacingMode.FIXED,
        value=FixedFacing(degrees=90.0),
        start=10,
        end=14,
    )
    form = Form(id=FormId("f3"), set=SetId("3"), recipe=LINE_RECIPE, members=(SpotId("T1"),))
    return show._copied(
        update={
            "timeline": timeline,
            "facing_overrides": (override,),
            "forms": {"f3": form},
            "sets": (*show.sets[:2], show.sets[2].replace(forms=(form.id,)), show.sets[3]),
            "transitions": (TransitionSpec(id=make_tid("3", "4"), counts=8.0),),
            "pins": (Pin(target="set", id="4"), Pin(target="entity", id="T2")),
        }
    )


def test_split_shares_boundary_and_shifts_clock() -> None:
    show = _four_sets()
    first, second = split_section(show, "3")
    assert first.set_ids() == ["1", "2", "3"]
    assert second.set_ids() == ["3", "4"]
    assert second.sets[0].counts == 0.0
    assert second.forms == {"f3": show.forms[FormId("f3")]}
    assert second.transitions == show.transitions
    assert [p.id for p in second.pins] == ["4", "T2"]
    assert second.facing_overrides[0].start == 0.0
    assert first.facing_overrides[0].end == 12.0
    assert [h.at_count for h in second.timeline.holds] == [0.0]
    assert second.timeline.markers[0].at_count == 2.0
    assert second.timeline.measures == MeasureSetting(counts_per_measure=4.0, start_measure=4)


def test_split_keeps_seconds_of_later_counts() -> None:
    show = _four_sets()
    _, second = split_section(show, "3")
    for local in (0.5, 2.0, 7.0):
        whole = count_to_seconds(show.timeline, 12.0 + local) - count_to_seconds(
            show.timeline, 12.0
        )
        assert approx_equal(count_to_seconds(second.timeline, local), whole, abs_tol=1e-6)
    track = second.timeline.audio[0]
    assert approx_equal(
        track.sync_offset_s, 1.0 + count_to_seconds(show.timeline, 12.0), abs_tol=1e-9
    )


def test_split_mid_measure_raises() -> None:
    show = add_set(two_set_show(), "3", 3.0)
    timeline = show.timeline.replace(measures=MeasureSetting(counts_per_measure=4.0))
    with pytest.raises(TimelineError):
        split_section(show._copied(update={"timeline": timeline}), "3")


def test_join_inverts_split() -> None:
    show = _four_sets()
    joined = join_sections(*split_section(show, "3"))
    assert joined.sets == show.sets
    assert joined.transitions == show.transitions
    assert joined.forms == show.forms
    assert [e.start_count for e in index(joined).entries] == [0.0, 8.0, 12.0, 20.0]
    assert [h.at_count for h in joined.timeline.holds] == [4.0, 12.0]


def test_join_disjoint_sections_and_clashes() -> None:
    first = two_set_show()
    second, _ = renumber(add_set(two_set_show(), "3", 4.0))
    with pytest.raises(SchemaError):
        join_sections(first, second)
    relabelled = second.replace(sets=tuple(s.replace(id=f"B{s.id}") for s in second.sets))
    joined = join_sections(first, relabelled)
    assert joined.set_ids() == ["1", "2", "B1", "B2", "B3"]
    other_cast = delete_spots(relabelled, "T4")
    with pytest.raises(SchemaError) as differ:
        join_sections(first, other_cast)
    assert differ.value.context["differ"] == ["cast"]
    moved = relabelled.sets[0].with_placements({"T1": PlacementPatch(x=9.0)})
    bad_boundary = second._copied(
        update={
            "sets": (
                second.sets[0].replace(id="2", placements=moved.placements),
                *second.sets[1:],
            )
        }
    )
    with pytest.raises(SchemaError):
        join_sections(first, bad_boundary)
    assert approx_equal(index(joined).total_counts, 20.0, abs_tol=TOL)


def test_regression_join_after_split_restores_the_show() -> None:
    """Restores the show exactly when its two split sections are joined again."""
    show = opener_show()
    assert join_sections(*split_section(show, "2")) == show


SPLIT_SET = "3"
SPLIT_COUNT = 12.0
WINDOW_ACROSS_SPLIT = (4.0, 16.0)
RAMP_COUNTS = 16.0


def _round_trip(show: Show) -> Show:
    return join_sections(*split_section(show, SPLIT_SET))


def _three_sets_with(**timeline_fields: object) -> Show:
    show = add_set(add_set(two_set_show(), "3", 4.0), "4", 8.0)
    return show.replace(timeline=show.timeline.replace(**timeline_fields))


def test_regression_join_after_split_keeps_markers_that_repeat_a_label() -> None:
    """Keeps a marker whose label repeats at another count across split and join (audit 9.7)."""
    markers = (Marker(label="hit", at_count=4.0), Marker(label="hit", at_count=14.0))
    show = _three_sets_with(markers=markers)
    assert _round_trip(show).timeline.markers == markers


def test_join_after_split_keeps_a_marker_on_the_boundary_once() -> None:
    """Keeps a marker that sits on the split count once, not once per half."""
    markers = (Marker(label="hit", at_count=4.0), Marker(label="hit", at_count=12.0))
    assert _round_trip(_three_sets_with(markers=markers)).timeline.markers == markers


def test_regression_join_after_split_keeps_one_facing_override_across_the_split() -> None:
    """Rejoins a facing override cut by a split into one override (audit 9.7 sections)."""
    show = _three_sets_with()
    override = FacingOverride(
        entities=(SpotId("T1"),),
        mode=FacingMode.FIXED,
        value=FixedFacing(degrees=90.0),
        start=WINDOW_ACROSS_SPLIT[0],
        end=WINDOW_ACROSS_SPLIT[1],
    )
    show = show.replace(facing_overrides=(override,))
    assert _round_trip(show).facing_overrides == (override,)


def test_join_keeps_adjacent_facing_overrides_that_differ() -> None:
    """Keeps two overrides apart when one turns to another angle where the first ends."""
    show = _three_sets_with()
    overrides = tuple(
        FacingOverride(
            entities=(SpotId("T1"),),
            mode=FacingMode.FIXED,
            value=FixedFacing(degrees=degrees),
            start=start,
            end=end,
        )
        for degrees, start, end in ((90.0, 4.0, 12.0), (45.0, 12.0, 16.0))
    )
    assert _round_trip(show.replace(facing_overrides=overrides)).facing_overrides == overrides


def test_regression_split_does_not_leave_a_ramp_longer_than_its_section() -> None:
    """Clips a tempo ramp to the length of the section it ends up in (audit 9.7 sections)."""
    ramp = TempoSection(
        at_count=0.0, counts_per_minute=120.0, ramp_to=60.0, ramp_counts=RAMP_COUNTS
    )
    first, _ = split_section(_three_sets_with(tempos=(ramp,)), SPLIT_SET)
    longest = max(t.at_count + (t.ramp_counts or 0.0) for t in first.timeline.tempos)
    assert longest <= index(first).total_counts + TOL


def test_split_ends_a_ramp_at_the_tempo_reached_on_the_split_count() -> None:
    """Ends the first half's ramp at the split with the tempo the whole show has there."""
    ramp = TempoSection(
        at_count=0.0, counts_per_minute=120.0, ramp_to=60.0, ramp_counts=RAMP_COUNTS
    )
    show = _three_sets_with(tempos=(ramp,))
    first, _ = split_section(show, SPLIT_SET)
    clipped = first.timeline.tempos[0]
    assert clipped.ramp_counts == index(first).total_counts
    assert approx_equal(clipped.ramp_to or 0.0, tempo_at(show.timeline, SPLIT_COUNT), abs_tol=TOL)
    assert approx_equal(
        count_to_seconds(first.timeline, SPLIT_COUNT),
        count_to_seconds(show.timeline, SPLIT_COUNT),
        abs_tol=TOL,
    )


def test_regression_split_drops_audio_whose_section_starts_after_the_half_ends() -> None:
    """Keeps an audio track out of a half that ends before the track's section (audit 9.7)."""
    late_track = AudioTrack(file="late.wav", label="late", section=(14.0, 20.0))
    first, _ = split_section(_three_sets_with(audio=(late_track,)), SPLIT_SET)
    length = index(first).total_counts
    stranded = [t.label for t in first.timeline.audio if t.section and t.section[0] >= length]
    assert stranded == []


def test_split_gives_an_audio_track_to_every_half_its_section_overlaps() -> None:
    """Clips a track's section to each half, and leaves a track with no section in both."""
    across = AudioTrack(file="x.wav", label="across", sync_offset_s=1.0, section=(4.0, 16.0))
    whole = AudioTrack(file="w.wav", label="whole")
    show = _three_sets_with(audio=(across, whole))
    first, second = split_section(show, SPLIT_SET)
    assert [(t.label, t.section) for t in first.timeline.audio] == [
        ("across", (4.0, SPLIT_COUNT)),
        ("whole", None),
    ]
    assert [(t.label, t.section) for t in second.timeline.audio] == [
        ("across", (0.0, 4.0)),
        ("whole", None),
    ]


@pytest.mark.parametrize(
    "section", [None, (4.0, 16.0), (14.0, 20.0), (0.0, 6.0), (12.0, 20.0), (2.0, 12.0)]
)
def test_regression_join_after_split_restores_audio_tracks(
    section: tuple[float, float] | None,
) -> None:
    """Restores each audio track, section and sync offset, after a split and a join."""
    track = AudioTrack(file="a.wav", label="music", sync_offset_s=1.0, section=section)
    show = _three_sets_with(audio=(track,))
    assert _round_trip(show).timeline.audio == (track,)


def test_regression_split_puts_a_cue_in_one_half_only() -> None:
    """Keeps cue c1 in a single half of a split (audit 9.7 sections)."""
    cue = Cue(label="c1", order=1, estimated_seconds=2.0)
    first, second = split_section(_three_sets_with(cues=(cue,)), SPLIT_SET)
    in_first = "c1" in {c.label for c in first.timeline.cues}
    in_second = "c1" in {c.label for c in second.timeline.cues}
    assert in_first != in_second


def test_split_then_join_keeps_a_stale_form() -> None:
    """Carries a stale form into its section so a rejoin restores the show (ruling L-G3)."""
    show = add_set(replaced_form_show(), "3", 4.0)
    first, second = split_section(show, "2")
    assert "a" in first.forms
    assert "a" in second.forms
    assert join_sections(first, second).forms == show.forms


@pytest.mark.parametrize(("target", "pin_id"), [("entity", "T1"), ("set", "2")])
def test_regression_join_keeps_one_pin_per_target(target: PinTarget, pin_id: str) -> None:
    whole = pin(add_set(two_set_show(), "3", 4.0), target, pin_id, reason="first")
    a, b = split_section(whole, "2")
    joined = join_sections(a, pin(b, target, pin_id, reason="second"))
    assert [(p.target, p.id, p.reason) for p in joined.pins] == [(target, pin_id, "first")]
    assert encode_show(joined)


def _cue_show(*cues: Cue) -> Show:
    return _three_sets_with(cues=cues)


def _relabelled(show: Show) -> Show:
    return show.replace(sets=tuple(s.replace(id=f"B{s.id}") for s in show.sets))


def test_split_sends_each_cue_to_the_half_its_start_falls_in() -> None:
    """Splits cues at the boundary time: an early cue stays first, a later one goes second."""
    early = Cue(label="early", order=1, estimated_seconds=8.0)
    late = Cue(label="late", order=2, estimated_seconds=2.0)
    first, second = split_section(_cue_show(early, late), SPLIT_SET)
    assert [c.label for c in first.timeline.cues] == ["early"]
    assert [c.label for c in second.timeline.cues] == ["late"]
    assert second.timeline.cues[0].order == late.order


def test_regression_join_after_split_restores_cues() -> None:
    """Restores every cue once, in order, after a split and a join."""
    cues = (
        Cue(label="early", order=1, estimated_seconds=8.0),
        Cue(label="late", order=2, estimated_seconds=2.0),
    )
    assert _round_trip(_cue_show(*cues)).timeline.cues == cues


def test_join_moves_cue_orders_after_the_first_section_on_an_order_clash() -> None:
    """Shifts the second section's cue orders after the first's, keeping their relative order."""
    one = _cue_show(Cue(label="a", order=1, estimated_seconds=1.0))
    two = _cue_show(
        Cue(label="b", order=1, estimated_seconds=1.0),
        Cue(label="c", order=3, estimated_seconds=1.0),
    )
    joined = join_sections(one, _relabelled(two))
    assert [(c.label, c.order) for c in joined.timeline.cues] == [("a", 1), ("b", 2), ("c", 4)]


def test_join_rejects_a_cue_label_both_sections_hold() -> None:
    """Raises SchemaError when both sections hold a cue with one label."""
    cue = Cue(label="a", order=1, estimated_seconds=1.0)
    with pytest.raises(SchemaError):
        join_sections(_cue_show(cue), _relabelled(_cue_show(cue.replace(order=2))))


def test_regression_join_after_split_restores_second_half_audio_within_tolerance() -> None:
    """Restores a track only the second half holds within 1e-9, other fields exactly."""
    ramp = TempoSection(at_count=0.0, counts_per_minute=123.0, ramp_to=71.0, ramp_counts=18.0)
    track = AudioTrack(
        file="late.wav", label="late", sync_offset_s=0.1, gain=0.3, section=(14.3, 19.7)
    )
    show = _three_sets_with(tempos=(ramp,), audio=(track,))
    (restored,) = _round_trip(show).timeline.audio
    assert (restored.file, restored.label, restored.gain) == (track.file, track.label, 0.3)
    assert approx_equal(restored.sync_offset_s, track.sync_offset_s, abs_tol=TOL)
    assert track.section is not None
    assert restored.section is not None
    assert approx_equal(restored.section[0], track.section[0], abs_tol=TOL)
    assert approx_equal(restored.section[1], track.section[1], abs_tol=TOL)


def test_regression_join_never_brings_a_stale_transition_to_life() -> None:
    """Drops a stale 2→3 spec with locked rows and its pin when the join makes 2 and 3 adjacent."""
    whole = add_set(two_set_show(), "3", 4.0)
    first, second = split_section(whole, "3")
    first = remove_set(first, "3")
    locked = pin(whole, "transition", "1→2").transition(("1", "2"))
    stale = first.replace(
        transitions=(*first.transitions, locked.replace(id=("2", "3"))),
        pins=(*first.pins, Pin(target="transition", id="2→3")),
    )
    joined = join_sections(stale, second)
    assert joined == join_sections(first, second)
    assert not any(row.locked for row in joined.transition(("2", "3")).rows.values())
