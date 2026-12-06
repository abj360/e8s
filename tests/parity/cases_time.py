#!/usr/bin/env python3

"""
cases_time.py --- parity cases for the time area: the clock, measure labels and timeline checks

Inputs come from `e8s.seeded_rng(SEED)` on the side under test, so the oracle and the working
tree build the same timelines and query counts. The time area's outputs are gated across CI
cells, so every float is drawn through tests.parity.draws: unfused uniform draws, and extreme
values as a drawn mantissa times a correctly rounded power of ten, never the C library's pow.

Contains:
    random_timeline(): builds one valid timeline with tempo changes, ramps and holds
    query_counts(): picks the counts to convert: boundaries, nudges past them and random counts
    has_ramp(): tells whether any tempo section of a timeline ramps
    seeded_timelines(): builds the seeded timelines and their query counts, in draw order
    clock_on_200_seeded_timelines(): converts counts to seconds and back, and reads the tempo
    clock_on_10000_seeded_timelines(): the same on 10,000 timelines, round trips without ramps
    clock_ramp_round_trips_on_10000_seeded_timelines(): pins the round trip through ramps
    compiled_clock_objects(): records a clock's own methods on NaN and infinities, and equality
    count_to_seconds_timed(): converts the counts of a few timelines many times over
    CASES: the time area's cases, with those of time_checks and time_arguments
"""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
from pydantic import JsonValue

from tests.parity.cases import Case, Output
from tests.parity.draws import power_of_ten, uniform
from tests.parity.time_arguments import time_arguments_v040_mishandled
from tests.parity.time_checks import (
    measure_inputs_v040_mishandled,
    measure_labels_on_seeded_settings,
    measure_refusals,
    measures_before_a_change_past_64_bits,
    timeline_findings_on_nan_hold_counts,
    timeline_findings_on_seeded_timelines,
)

SEED = 20261123
TIMELINES = 200
QUERIES = 24
EXTREME_SHARE = 0.1
SECONDS_MODE_SHARE = 0.02
RAMP_SHARE = 0.5
MAX_SECTIONS = 9
TEMPO_RANGE = (40.0, 240.0)
MANTISSA_RANGE = (1.0, 10.0)
EXTREME_TEMPO_EXPONENTS = (-3, 6)
EXTREME_COUNT_EXPONENTS = (-6, 5)
COUNT_LENGTHS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
COUNT_SPLITS = (1.0, 0.5, 0.25, 1.0 / 3.0)
RAMP_SCALES = (0.5, 1.0, 3.0)
HOLD_SECONDS = (0.0, 0.5, 1.0, 2.0)
MAX_RANDOM_HOLD_S = 30.0
HOLD_REACH = 1.2
END_MARGIN = 1.3
END_PAD_COUNTS = 8.0
NUDGED_MARKS = 4
MANY_TIMELINES = 10_000
TIMED_TIMELINES = 20
TIMED_ROUNDS = 100
LITTLE_ENDIAN_F64 = "<f8"
CLOCK_METHODS = ("tempo_at", "seconds_at", "count_at")
NON_FINITE = (float("nan"), float("inf"), float("-inf"))


def _extreme(rng: np.random.Generator, exponents: tuple[int, int]) -> float:
    """Draws a mantissa in [1, 10) times 10 to an exponent drawn from [low, high)."""
    mantissa = uniform(rng, *MANTISSA_RANGE)
    return mantissa * power_of_ten(int(rng.integers(*exponents)))


def _tempo(rng: np.random.Generator, *, extreme: bool) -> float:
    if extreme:
        return _extreme(rng, EXTREME_TEMPO_EXPONENTS)
    return float(np.round(uniform(rng, *TEMPO_RANGE), int(rng.integers(0, 4))))


def _count(rng: np.random.Generator, *, extreme: bool) -> float:
    if extreme:
        return _extreme(rng, EXTREME_COUNT_EXPONENTS)
    return float(rng.choice(COUNT_LENGTHS)) * float(rng.choice(COUNT_SPLITS))


# Any: the timeline class comes from the e8s module under test, which has no static type here.
def random_timeline(e8s: ModuleType, rng: np.random.Generator) -> Any:
    """Builds one valid timeline; a tenth use extreme tempos and lengths.

    Args:
        e8s: The e8s module under test.
        rng: The seeded generator both sides draw from in the same order.

    Returns:
        timeline: An e8s Timeline in counts mode, or rarely an empty seconds-mode one.
    """
    extreme = rng.random() < EXTREME_SHARE
    if rng.random() < SECONDS_MODE_SHARE:
        return e8s.Timeline(mode=e8s.TimelineMode.SECONDS)
    at, tempos = 0.0, []
    for _ in range(int(rng.integers(1, MAX_SECTIONS))):
        cpm = _tempo(rng, extreme=extreme)
        ramp_to = ramp_counts = None
        if rng.random() < RAMP_SHARE:
            ramp_to = _tempo(rng, extreme=extreme)
            ramp_counts = _count(rng, extreme=extreme) * float(rng.choice(RAMP_SCALES))
        tempos.append(
            e8s.TempoSection(
                at_count=at, counts_per_minute=cpm, ramp_to=ramp_to, ramp_counts=ramp_counts
            )
        )
        at += _count(rng, extreme=extreme) * float(rng.integers(1, 6))
    hold_at = sorted(
        {
            float(rng.choice([uniform(rng, 0.0, at * HOLD_REACH), section.at_count]))
            for section in tempos
            for _ in range(int(rng.integers(0, 2)))
        }
    )
    holds = tuple(
        e8s.Hold(
            at_count=count,
            seconds=float(rng.choice([*HOLD_SECONDS, uniform(rng, 0.0, MAX_RANDOM_HOLD_S)])),
        )
        for count in hold_at
    )
    return e8s.Timeline(mode=e8s.TimelineMode.COUNTS, tempos=tuple(tempos), holds=holds)


# Any: as above, the timeline is the e8s module's own model.
def query_counts(rng: np.random.Generator, timeline: Any) -> list[float]:
    """Returns 0, every boundary, nudges just past the first marks and random counts.

    Args:
        rng: The seeded generator both sides draw from in the same order.
        timeline: The timeline the counts are for.

    Returns:
        counts: At least QUERIES counts, all non-negative and finite.
    """
    marks = [0.0, *(section.at_count for section in timeline.tempos)]
    marks += [s.at_count + s.ramp_counts for s in timeline.tempos if s.ramp_counts]
    marks += [hold.at_count for hold in timeline.holds]
    end = max(marks) * END_MARGIN + END_PAD_COUNTS
    picks = [*marks, *(float(np.nextafter(mark, np.inf)) for mark in marks[:NUDGED_MARKS])]
    picks += [uniform(rng, 0.0, end) for _ in range(QUERIES - len(picks) % QUERIES)]
    return picks[: max(QUERIES, len(marks) + NUDGED_MARKS)]


# Any: as above, the timeline is the e8s module's own model.
def has_ramp(timeline: Any) -> bool:
    """Tells whether any tempo section of a timeline ramps.

    Args:
        timeline: The timeline to read.

    Returns:
        ramps: True when a section has a ramp target.
    """
    return any(section.ramp_to is not None for section in timeline.tempos)


# Any: as above, the timelines are the e8s module's own models.
def seeded_timelines(e8s: ModuleType, count: int) -> list[tuple[Any, list[float]]]:
    """Builds `count` seeded timelines with their query counts, drawn in one fixed order.

    Args:
        e8s: The e8s module under test.
        count: How many timelines to build.

    Returns:
        timelines: (timeline, query counts) pairs, the same on both sides.
    """
    rng = e8s.seeded_rng(SEED)
    pairs = []
    for _ in range(count):
        timeline = random_timeline(e8s, rng)
        pairs.append((timeline, query_counts(rng, timeline)))
    return pairs


@dataclass(frozen=True)
class _Conversions:
    seconds: npt.NDArray[np.float64]
    counts_back: npt.NDArray[np.float64]
    tempos: npt.NDArray[np.float64]
    queries: npt.NDArray[np.int64]
    ramps: npt.NDArray[np.int64]


def _conversions(e8s: ModuleType, count: int) -> _Conversions:
    seconds: list[float] = []
    counts_back: list[float] = []
    tempos: list[float] = []
    queries: list[int] = []
    ramps: list[int] = []
    for timeline, counts in seeded_timelines(e8s, count):
        queries.append(len(counts))
        ramps.append(int(has_ramp(timeline)))
        for count_at in counts:
            at = float(e8s.count_to_seconds(timeline, count_at))
            seconds.append(at)
            counts_back.append(float(e8s.seconds_to_count(timeline, at)))
            tempos.append(float(e8s.tempo_at(timeline, count_at)))
    return _Conversions(
        seconds=np.array(seconds, dtype=np.float64),
        counts_back=np.array(counts_back, dtype=np.float64),
        tempos=np.array(tempos, dtype=np.float64),
        queries=np.array(queries, dtype=np.int64),
        ramps=np.array(ramps, dtype=np.int64),
    )


def clock_on_200_seeded_timelines(e8s: ModuleType) -> Mapping[str, Output]:
    """Converts counts to seconds and back, and reads the tempo, on 200 seeded timelines.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `val:` seconds, round-tripped counts and tempos, and the query count of each
            timeline.
    """
    found = _conversions(e8s, TIMELINES)
    return {
        "val:seconds": found.seconds,
        "val:counts_back": found.counts_back,
        "val:tempo": found.tempos,
        "queries": found.queries,
    }


def clock_on_10000_seeded_timelines(e8s: ModuleType) -> Mapping[str, Output]:
    """Converts counts to seconds, and back where no section ramps, on 10,000 timelines.

    The round trip is gated only on timelines without a ramp, where it involves no logarithm or
    exponential. Through a ramp, a 1-ulp libm difference in the running seconds can move a
    value across a piece boundary, so the inverse picks the neighbouring piece: fed identical
    seconds, v0.4.0's own inverse lands up to 68,792 ulp from the core's on 3 of 240,102
    queries. The steep inverse of a fast ramp adds a few ulp more. That round trip is pinned on
    its own in clock_ramp_round_trips_on_10000_seeded_timelines.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `val:` seconds and tempos at every query, `val:` round-tripped counts of the
            timelines without a ramp, and per timeline its query count and whether it ramps (1)
            or not (0).
    """
    found = _conversions(e8s, MANY_TIMELINES)
    steady = np.repeat(found.ramps, found.queries) == 0
    return {
        "val:seconds": found.seconds,
        "val:tempo": found.tempos,
        "val:counts_back_steady": found.counts_back[steady],
        "queries": found.queries,
        "ramps": found.ramps,
    }


def clock_ramp_round_trips_on_10000_seeded_timelines(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the count round trip of the 10,000 timelines' queries in timelines with a ramp.

    The round trip is ill-conditioned there, so the core's result is pinned instead of
    compared with v0.4.0: a last-bit libm difference in the running seconds can move a value
    across a piece boundary, so the inverse selects the neighbouring piece.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: How many queries fall in timelines with a ramp, the SHA-256 of their
            round-tripped counts as little-endian float64, and `val:` the largest distance of a
            round trip from its count.
    """
    found = _conversions(e8s, MANY_TIMELINES)
    ramped = np.repeat(found.ramps, found.queries) == 1
    counts = np.array(
        [count for _, counts in seeded_timelines(e8s, MANY_TIMELINES) for count in counts],
        dtype=np.float64,
    )
    back = found.counts_back[ramped]
    return {
        "ramp_queries": int(ramped.sum()),
        "round_trip_sha256": hashlib.sha256(back.astype(LITTLE_ENDIAN_F64).tobytes()).hexdigest(),
        "val:max_round_trip_error": np.array(
            [float(np.max(np.abs(back - counts[ramped])))], dtype=np.float64
        ),
    }


# Any: the clock comes from the e8s module under test, which has no static type here.
def _attempt(clock: Any, method: str, value: float) -> JsonValue:
    try:
        return {"value": repr(float(getattr(clock, method)(value)))}
    except Exception as error:
        return {"error": type(error).__name__}


def compiled_clock_objects(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what a compiled clock's own methods give for NaN and infinities, and whether two
    clocks of equal timelines compare equal.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One record per method and input, a value or an error class, and whether the
            clocks of a timeline and its equal copy compare equal.
    """
    ramp = e8s.TempoSection(at_count=0.0, counts_per_minute=60.0, ramp_to=120.0, ramp_counts=16.0)
    timeline = e8s.Timeline(mode=e8s.TimelineMode.COUNTS, tempos=(ramp,))
    clock = timeline.clock
    records = [_attempt(clock, method, value) for method in CLOCK_METHODS for value in NON_FINITE]
    return {"non_finite_inputs": records, "equal_by_value": timeline.replace().clock == clock}


def count_to_seconds_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Converts the query counts of 20 seeded timelines to seconds, 100 times over.

    Each timeline's clock compiles on its first conversion, so the rounds after the first time
    the conversion alone.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `val:` seconds of the last round, and the number of conversions made.
    """
    pairs = seeded_timelines(e8s, TIMED_TIMELINES)
    count_to_seconds = e8s.count_to_seconds
    seconds: list[float] = []
    for _ in range(TIMED_ROUNDS):
        seconds = [count_to_seconds(timeline, at) for timeline, counts in pairs for at in counts]
    return {
        "val:seconds": np.array(seconds, dtype=np.float64),
        "calls": np.array([TIMED_ROUNDS * len(seconds)], dtype=np.int64),
    }


CASES = (
    Case(
        area="time",
        name="clock_on_200_seeded_timelines",
        run=clock_on_200_seeded_timelines,
        timed=True,
    ),
    Case(area="time", name="clock_on_10000_seeded_timelines", run=clock_on_10000_seeded_timelines),
    Case(
        area="time",
        name="clock_ramp_round_trips_on_10000_seeded_timelines",
        run=clock_ramp_round_trips_on_10000_seeded_timelines,
    ),
    Case(area="time", name="compiled_clock_objects", run=compiled_clock_objects),
    Case(area="time", name="count_to_seconds_timed", run=count_to_seconds_timed, timed=True),
    Case(
        area="time",
        name="measure_labels_on_seeded_settings",
        run=measure_labels_on_seeded_settings,
        timed=True,
    ),
    Case(area="time", name="measure_refusals", run=measure_refusals),
    Case(
        area="time",
        name="measures_before_a_change_past_64_bits",
        run=measures_before_a_change_past_64_bits,
    ),
    Case(area="time", name="measure_inputs_v040_mishandled", run=measure_inputs_v040_mishandled),
    Case(area="time", name="time_arguments_v040_mishandled", run=time_arguments_v040_mishandled),
    Case(
        area="time",
        name="timeline_findings_on_seeded_timelines",
        run=timeline_findings_on_seeded_timelines,
        timed=True,
    ),
    Case(
        area="time",
        name="timeline_findings_on_nan_hold_counts",
        run=timeline_findings_on_nan_hold_counts,
    ),
)
