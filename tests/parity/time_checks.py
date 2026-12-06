#!/usr/bin/env python3

"""
time_checks.py --- parity cases for measure labels and timeline checks on seeded inputs

Inputs come from `e8s.seeded_rng` on the side under test, so the oracle and the working tree
build the same settings, timelines and queries. Floats are drawn through tests.parity.draws, or
picked from fixed tuples, so every CI cell builds the same bits. Timelines for the checks are
built with `model_construct`, which skips the models' own checks, so every finding can occur.

Contains:
    outcome(): runs one call and records its value, or its error class, text and context
    measure_labels_on_seeded_settings(): labels counts with measures and finds them back
    measure_refusals(): records the errors of measure lookups that v0.4.0 already refused
    measures_before_a_change_past_64_bits(): records lookups before a change whose measure
        numbers pass 64 bits
    measure_inputs_v040_mishandled(): records measure lookups v0.4.0 answered or failed on
    unchecked_timeline(): builds one timeline with seeded defects, skipping the models' checks
    timeline_findings_on_seeded_timelines(): records every finding of seeded timelines in order
    timeline_findings_on_nan_hold_counts(): records findings of timelines with NaN hold counts
"""

import math
from collections.abc import Callable, Mapping, Sequence
from types import ModuleType
from typing import Any

import numpy as np
from pydantic import JsonValue

from tests.parity.cases import Output
from tests.parity.draws import uniform

MEASURE_SEED = 20261204
SETTINGS = 300
MAX_CHANGES = 5
MEASURE_LENGTHS = (2.0, 3.0, 4.0, 5.0, 6.0, 12.0, 2.5, 1.5, 0.75, 1.0 / 3.0, 7.0 / 3.0)
RANDOM_LENGTH = (0.1, 9.0)
RANDOM_LENGTH_SHARE = 0.2
START_MEASURES = (-2, 4)
CHANGE_STEPS = (1.0, 2.0, 3.0, 0.5, 1.0 / 3.0)
FIRST_CHANGE_AT_ZERO_SHARE = 0.1
RANDOM_QUERIES = 10
LOOKUPS = 12
MEASURE_REACH = 3
COUNTS_IN_MEASURE = (1.0, 0.5, 1.5, 2.0, 3.5, 4.0, 4.999999999, 5.0, 13.0, 7.0 / 3.0)
END_MARGIN = 1.5
END_PAD_COUNTS = 8.0
NUDGED = 3
FINDINGS_SEED = 20261205
TIMELINES = 400
NAN = float("nan")
INF = float("inf")
TEMPO_STARTS = (0.0, 0.0, 0.0, 0.0, -0.0, 4.0, 1e-5, NAN)
TEMPO_STEPS = (8.0, 8.0, 4.0, 16.0, 0.0, -2.0, 1e-5, 1e16, 2.5)
TEMPOS = (120.0, 120.0, 90.5, 0.0, -5.0, 1e7, 2.5e-5, INF, NAN, 123456.75)
RAMP_TARGETS = (140.0, None, -1.0, 0.0, NAN, 60.0)
RAMP_LENGTHS = (8.0, None, 0.0, 16.0, -2.0, 1234567.0, 1e-7, INF)
HOLD_COUNTS = (8.0, 8.0, -1.0, 0.0, -0.0, 12.5, 1e-7, 64.0, 70.0, 0.1 + 0.2)
HOLD_SECONDS = (1.0, -1.0, 0.0, 2.5, -0.0)
LABELS = ("hit", "hit", "letter B", "it's", 'say "go"', "both '\"", "é", "tab\t", "", "Z")
MARKER_COUNTS = (0.0, 64.0, 65.0, -1.0, 1e6, 3.25, 1e-5, -0.0, NAN, INF)
CUE_SECONDS = (1.0, -1.0, 0.0, -0.0, NAN, 1e300)
SECTIONS = (None, (0.0, 64.0), (32.0, 16.0), (0.0, 80.0), (-1.0, 4.0), (4.0, 4.0), (NAN, 8.0))
MEASURE_SETTINGS = (
    None,
    (4.0, ()),
    (4.0, ((8.0, 3.0),)),
    (0.0, ()),
    (-1.0, ()),
    (NAN, ()),
    (4.0, ((8.0, 0.0),)),
    (4.0, ((-2.0, 4.0),)),
)
TOTALS = (None, None, 64.0, 32.5, 0.0, 1e20, -5.0, NAN)
MAX_ITEMS = 4
SLIVER = 1e-13
FAR_CHANGE = 1e6
LAST_I64 = 2**63 - 1


# Any: functions and values come from the e8s module under test, which has no static type here.
def outcome(function: Callable[..., Any], *args: Any) -> JsonValue:
    """Runs one call and records its value, or its error class, text and context.

    Args:
        function: The function to call.
        args: Its arguments.

    Returns:
        record: `{"value": repr}` on success, else the error's class name, its text and, for an
            e8s error, its context's repr.
    """
    try:
        found = function(*args)
    except Exception as error:
        context = getattr(error, "context", None)
        return {"error": type(error).__name__, "text": str(error), "context": repr(context)}
    return {"value": repr(found)}


def _pick[T](rng: np.random.Generator, options: Sequence[T]) -> T:
    return options[int(rng.integers(len(options)))]


def _length(rng: np.random.Generator) -> float:
    if rng.random() < RANDOM_LENGTH_SHARE:
        return uniform(rng, *RANDOM_LENGTH)
    return _pick(rng, MEASURE_LENGTHS)


# Any: the setting class comes from the e8s module under test.
def _setting(e8s: ModuleType, rng: np.random.Generator) -> Any:
    length = _length(rng)
    at, changes = 0.0, []
    for index in range(int(rng.integers(0, MAX_CHANGES))):
        if index == 0 and rng.random() < FIRST_CHANGE_AT_ZERO_SHARE:
            at = 0.0
        elif rng.random() < 1.0 / 2.0:
            at += length * float(rng.integers(1, 5))
        else:
            at += _pick(rng, CHANGE_STEPS) * float(rng.integers(1, 9))
        length = _length(rng)
        changes.append((at, length))
    start = int(rng.integers(*START_MEASURES))
    return e8s.MeasureSetting(
        counts_per_measure=_length(rng) if not changes else _pick(rng, MEASURE_LENGTHS),
        start_measure=start,
        changes=tuple(changes),
    )


def _counts(rng: np.random.Generator, setting: Any) -> list[float]:
    marks = [0.0, *(at for at, _ in setting.changes)]
    end = max(marks) * END_MARGIN + END_PAD_COUNTS
    nudged = [float(np.nextafter(mark, -np.inf)) for mark in marks[1 : NUDGED + 1]]
    nudged += [float(np.nextafter(mark, np.inf)) for mark in marks[:NUDGED]]
    randoms = [uniform(rng, 0.0, end) for _ in range(RANDOM_QUERIES)]
    return [*marks, *nudged, *randoms, -0.0, -1.0]


def measure_labels_on_seeded_settings(e8s: ModuleType) -> Mapping[str, Output]:
    """Labels counts with measures and finds the labels back, on 300 seeded settings.

    Each setting is read through a seconds-mode timeline. Every count's label is looked up
    again with measure_to_count, and seeded measure and count pairs are looked up as well.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `val:` count in measure of each label, the label measures, and one outcome
            record per label round trip and per seeded lookup, in order.
    """
    rng = e8s.seeded_rng(MEASURE_SEED)
    measures: list[int] = []
    in_measure: list[float] = []
    lookups: list[JsonValue] = []
    for _ in range(SETTINGS):
        setting = _setting(e8s, rng)
        timeline = e8s.Timeline(mode=e8s.TimelineMode.SECONDS, measures=setting)
        last = setting.start_measure
        for count in _counts(rng, setting):
            label = outcome(e8s.count_to_measure, timeline, count)
            if isinstance(label, dict) and "error" in label:
                lookups.append(label)
                continue
            found = e8s.count_to_measure(timeline, count)
            measures.append(found.measure)
            in_measure.append(found.count_in_measure)
            last = max(last, found.measure)
            back = (found.measure, found.count_in_measure)
            lookups.append(outcome(e8s.measure_to_count, timeline, *back))
        for _ in range(LOOKUPS):
            measure = int(rng.integers(setting.start_measure - 2, last + MEASURE_REACH))
            at = _pick(rng, COUNTS_IN_MEASURE)
            lookups.append(outcome(e8s.measure_to_count, timeline, measure, at))
    return {
        "measures": np.array(measures, dtype=np.int64),
        "val:count_in_measure": np.array(in_measure, dtype=np.float64),
        "lookups": lookups,
    }


# Any: the timeline class comes from the e8s module under test.
def _unchecked_measures(e8s: ModuleType, length: float, changes: object) -> Any:
    setting = e8s.MeasureSetting.model_construct(
        counts_per_measure=length, start_measure=1, changes=changes
    )
    return e8s.Timeline.model_construct(mode=e8s.TimelineMode.SECONDS, measures=setting)


def measure_refusals(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the errors of measure lookups that v0.4.0 already refused with an e8s error.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One outcome record per refused lookup.
    """
    off = e8s.Timeline(mode=e8s.TimelineMode.SECONDS)
    four = e8s.Timeline(
        mode=e8s.TimelineMode.SECONDS, measures=e8s.MeasureSetting(counts_per_measure=4.0)
    )
    short = e8s.Timeline(
        mode=e8s.TimelineMode.SECONDS,
        measures=e8s.MeasureSetting(counts_per_measure=4.0, changes=((18.0, 3.0),)),
    )
    unchecked = [
        _unchecked_measures(e8s, length, changes)
        for length, changes in (
            (0.0, ()),
            (-4.0, ()),
            (NAN, ()),
            (INF, ()),
            (4.0, ((8.0, 3.0), (4.0, 5.0))),
            (4.0, ((8.0, 3.0), (8.0, 5.0))),
            (4.0, ((-1.0, 3.0),)),
            (4.0, ((4.0, 0.0),)),
            (4.0, ((NAN, 3.0),)),
            (4.0, ((INF, 3.0),)),
        )
    ]
    calls: list[tuple[Callable[..., Any], tuple[Any, ...]]] = [
        (e8s.measure_to_count, (off, 2)),
        (e8s.measure_to_count, (off, "x")),
        (e8s.measure_to_count, (off, True)),
        (e8s.measure_to_count, (four, True)),
        (e8s.measure_to_count, (four, 2.0)),
        (e8s.measure_to_count, (four, "2")),
        (e8s.measure_to_count, (four, None)),
        (e8s.measure_to_count, (four, 0)),
        (e8s.measure_to_count, (four, -7)),
        (e8s.measure_to_count, (four, 2, 0.5)),
        (e8s.measure_to_count, (four, 2, 5.0)),
        (e8s.measure_to_count, (four, 2, INF)),
        (e8s.measure_to_count, (four, 2, -INF)),
        (e8s.measure_to_count, (four, 2, 1e-300)),
        (e8s.measure_to_count, (short, 5, 4.0)),
        (e8s.measure_to_count, (short, 5, 3.0)),
        (e8s.count_to_measure, (four, -1.0)),
        (e8s.count_to_measure, (four, -1e-300)),
        (e8s.count_to_measure, (four, -INF)),
        (e8s.count_to_measure, (off, -2.5)),
        (e8s.count_to_measure, (off, INF)),
        (e8s.count_to_measure, (off, 8.0)),
    ]
    for timeline in unchecked:
        calls.append((e8s.count_to_measure, (timeline, 4.0)))
        calls.append((e8s.measure_to_count, (timeline, 2)))
        calls.append((e8s.measure_to_count, (timeline, 0)))
    return {"refusals": [outcome(function, *args) for function, args in calls]}


# Any: the timeline class comes from the e8s module under test.
def _seconds_with(e8s: ModuleType, length: float, start: int = 1, changes: object = ()) -> Any:
    setting = e8s.MeasureSetting(counts_per_measure=length, start_measure=start, changes=changes)
    return e8s.Timeline(mode=e8s.TimelineMode.SECONDS, measures=setting)


def measures_before_a_change_past_64_bits(e8s: ModuleType) -> Mapping[str, Output]:
    """Records lookups before a measure change whose measure numbers pass 64 bits.

    Each lookup lands where the measure numbers still fit, so both sides answer it.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One outcome record per lookup.
    """
    sliver = _seconds_with(e8s, SLIVER, changes=((FAR_CHANGE, 4.0),))
    endless = _seconds_with(e8s, 1e-300, changes=((1.0, 4.0),))
    last = _seconds_with(e8s, 1.0, start=LAST_I64 - 10, changes=((20.0, 4.0),))
    calls: list[tuple[Callable[..., Any], tuple[Any, ...]]] = [
        (e8s.count_to_measure, (sliver, 0.0)),
        (e8s.count_to_measure, (sliver, 3.5 * SLIVER)),
        (e8s.measure_to_count, (sliver, 1)),
        (e8s.measure_to_count, (sliver, 2)),
        (e8s.measure_to_count, (sliver, 3, 1.0)),
        (e8s.count_to_measure, (endless, 0.0)),
        (e8s.count_to_measure, (last, 0.0)),
        (e8s.count_to_measure, (last, 10.0)),
        (e8s.count_to_measure, (last, 10.5)),
        (e8s.measure_to_count, (last, LAST_I64)),
        (e8s.measure_to_count, (last, LAST_I64, 1.5)),
        (e8s.measure_to_count, (last, LAST_I64 - 10)),
    ]
    return {"lookups": [outcome(function, *args) for function, args in calls]}


def measure_inputs_v040_mishandled(e8s: ModuleType) -> Mapping[str, Output]:
    """Records measure lookups that v0.4.0 answered oddly or failed on without an e8s error.

    NaN counts; counts whose measure number is not finite or passes 64 bits, at or after a
    change whose numbers pass 64 bits, or before a change v0.4.0 could not number; measure
    numbers, first measures included, beyond 64 bits; and the findings of a timeline whose
    first measure passes 64 bits, which v0.4.0 reported as ok.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One outcome record per lookup, and the findings of that timeline.
    """
    off = e8s.Timeline(mode=e8s.TimelineMode.SECONDS)
    four = _seconds_with(e8s, 4.0)
    tiny = _seconds_with(e8s, 1e-300)
    tenths = _seconds_with(e8s, 1e-10)
    sliver = _seconds_with(e8s, SLIVER, changes=((FAR_CHANGE, 4.0),))
    unnumbered = _seconds_with(e8s, 1e-305, changes=((FAR_CHANGE, 4.0),))
    late = e8s.set_measures(
        e8s.new_timeline(e8s.TimelineMode.COUNTS, counts_per_minute=120.0),
        e8s.MeasureSetting(counts_per_measure=4.0, start_measure=2**70),
    )
    calls: list[tuple[Callable[..., Any], tuple[Any, ...]]] = [
        (e8s.count_to_measure, (off, NAN)),
        (e8s.count_to_measure, (four, NAN)),
        (e8s.count_to_measure, (four, INF)),
        (e8s.count_to_measure, (tiny, 1e10)),
        (e8s.count_to_measure, (tiny, 1e300)),
        (e8s.measure_to_count, (off, 2, NAN)),
        (e8s.measure_to_count, (four, 2, NAN)),
        (e8s.measure_to_count, (four, 2**70)),
        (e8s.measure_to_count, (four, -(2**70))),
        (e8s.count_to_measure, (tenths, 1e10)),
        (e8s.count_to_measure, (sliver, FAR_CHANGE)),
        (e8s.count_to_measure, (unnumbered, 0.0)),
        (e8s.count_to_measure, (late, 8.0)),
        (e8s.measure_to_count, (late, 2**70)),
        (e8s.describe_count, (late, 8.0)),
    ]
    return {
        "lookups": [outcome(function, *args) for function, args in calls],
        "findings": [_findings(e8s.validate_timeline(late))],
    }


# Any: the models come from the e8s module under test.
def _tempos(e8s: ModuleType, rng: np.random.Generator) -> tuple[Any, ...]:
    at = _pick(rng, TEMPO_STARTS)
    tempos = []
    for _ in range(int(rng.integers(0, MAX_ITEMS))):
        has_ramp = rng.random() < 1.0 / 2.0
        tempos.append(
            e8s.TempoSection.model_construct(
                at_count=at,
                counts_per_minute=_pick(rng, TEMPOS),
                ramp_to=_pick(rng, RAMP_TARGETS) if has_ramp else None,
                ramp_counts=_pick(rng, RAMP_LENGTHS) if has_ramp else None,
            )
        )
        at += _pick(rng, TEMPO_STEPS)
    return tuple(tempos)


def _items[T](rng: np.random.Generator, build: Callable[[int], T]) -> tuple[T, ...]:
    return tuple(build(index) for index in range(int(rng.integers(0, MAX_ITEMS))))


# Any: the timeline class comes from the e8s module under test.
def unchecked_timeline(e8s: ModuleType, rng: np.random.Generator) -> Any:
    """Builds one timeline with seeded defects through `model_construct`, skipping checks.

    Args:
        e8s: The e8s module under test.
        rng: The seeded generator both sides draw from in the same order.

    Returns:
        timeline: An e8s Timeline whose fields may break any rule validate_timeline checks.
    """
    mode = _pick(rng, tuple(e8s.TimelineMode))
    tempos = _tempos(e8s, rng)
    holds = _items(
        rng,
        lambda _: e8s.Hold.model_construct(
            at_count=_pick(rng, HOLD_COUNTS), seconds=_pick(rng, HOLD_SECONDS), note=None
        ),
    )
    markers = _items(
        rng,
        lambda _: e8s.Marker.model_construct(
            label=_pick(rng, LABELS), at_count=_pick(rng, MARKER_COUNTS)
        ),
    )
    cues = _items(
        rng,
        lambda index: e8s.Cue.model_construct(
            label=_pick(rng, LABELS), order=index, estimated_seconds=_pick(rng, CUE_SECONDS)
        ),
    )
    audio = _items(
        rng,
        lambda _: e8s.AudioTrack.model_construct(
            file="a.wav", label=_pick(rng, LABELS), section=_pick(rng, SECTIONS)
        ),
    )
    measures = _pick(rng, MEASURE_SETTINGS)
    setting = (
        None
        if measures is None
        else e8s.MeasureSetting.model_construct(
            counts_per_measure=measures[0], start_measure=1, changes=measures[1]
        )
    )
    return e8s.Timeline.model_construct(
        mode=mode,
        tempos=tempos,
        holds=holds,
        markers=markers,
        measures=setting,
        cues=cues,
        audio=audio,
        total_counts=_pick(rng, TOTALS),
    )


# Any: the report comes from the e8s module under test.
def _findings(report: Any) -> JsonValue:
    issues: list[JsonValue] = [
        [str(issue.level), str(issue.code), str(issue.where), str(issue.message), str(issue.hint)]
        for issue in report.issues
    ]
    return {"ok": bool(report.ok), "issues": issues}


def timeline_findings_on_seeded_timelines(e8s: ModuleType) -> Mapping[str, Output]:
    """Records every finding of 400 seeded timelines, with level, code, place, message and hint.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per timeline, whether its report is ok and its findings in order.
    """
    rng = e8s.seeded_rng(FINDINGS_SEED)
    timelines = [unchecked_timeline(e8s, rng) for _ in range(TIMELINES)]
    return {"findings": [_findings(e8s.validate_timeline(timeline)) for timeline in timelines]}


def timeline_findings_on_nan_hold_counts(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the findings of timelines whose holds fall at NaN counts.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per timeline, whether its report is ok and its findings in order.
    """
    tempo = e8s.TempoSection(at_count=0.0, counts_per_minute=120.0)
    shared, other = math.nan, float("nan")
    layouts = (
        (shared, shared),
        (shared, other),
        (2.0, shared, 1.0, 1.0, 2.0),
        (other, 3.0, 3.0),
    )
    timelines = [
        e8s.Timeline.model_construct(
            mode=e8s.TimelineMode.COUNTS,
            tempos=(tempo,),
            holds=tuple(
                e8s.Hold.model_construct(at_count=at, seconds=1.0, note=None) for at in layout
            ),
        )
        for layout in layouts
    ]
    return {"findings": [_findings(e8s.validate_timeline(timeline)) for timeline in timelines]}
