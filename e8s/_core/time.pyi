"""
time.pyi --- typing stub of e8s._core.time, the compiled counterpart of e8s.time

Contains:
    CompiledClock: answers count and second lookups by binary search over a timeline's pieces
    compile_clock(): compiles a timeline into its clock, refusing data that cannot convert
    tempo_at(): returns the tempo at a count, including ramps
    count_to_seconds(): converts a count to show seconds
    seconds_to_count(): converts show seconds to a count; during a hold returns its count
    seconds_per_count(): returns the length of one count at a count, for speed checks
    describe_count(): renders a count as readable time for the canvas and agent
    count_to_measure(): labels a count with its measure and count in measure
    measure_to_count(): finds the count where a measure label falls
    validate_timeline(): checks tempos, ramps, holds, markers, cues, measures and audio
    count_to_seconds_batch(), seconds_to_count_batch(): convert arrays of values in order
    _clock_from_flat(): compiles a clock from a flat timeline, to unpickle a CompiledClock
    SECONDS_PER_MINUTE, SECONDS_MODE_CPM, LOG1P_RATIO: the clock's constants
    TENTHS_PER_SECOND, TENTHS_PER_MINUTE, TEMPO_DISPLAY_DIGITS: describe_count's constants
    MEASURE_TOL: the slack that keeps a count a hair short of a measure line on that line
"""

from collections.abc import Callable, Sequence
from typing import Self, final

import numpy as np
import numpy.typing as npt

from e8s.core.types import Count, CountsPerMinute, Seconds
from e8s.core.validation import ValidationReport
from e8s.time.models import MeasureLabel, Timeline

SECONDS_PER_MINUTE: float
SECONDS_MODE_CPM: float
LOG1P_RATIO: float
TENTHS_PER_SECOND: int
TENTHS_PER_MINUTE: int
TEMPO_DISPLAY_DIGITS: int
MEASURE_TOL: float

__all__ = [
    "LOG1P_RATIO",
    "MEASURE_TOL",
    "SECONDS_MODE_CPM",
    "SECONDS_PER_MINUTE",
    "TEMPO_DISPLAY_DIGITS",
    "TENTHS_PER_MINUTE",
    "TENTHS_PER_SECOND",
    "CompiledClock",
    "compile_clock",
    "count_to_measure",
    "count_to_seconds",
    "count_to_seconds_batch",
    "describe_count",
    "measure_to_count",
    "seconds_per_count",
    "seconds_to_count",
    "seconds_to_count_batch",
    "tempo_at",
    "validate_timeline",
]

@final
class CompiledClock:
    def tempo_at(self, c: Count) -> CountsPerMinute: ...
    def seconds_at(self, c: Count) -> Seconds: ...
    def count_at(self, s: Seconds) -> Count: ...
    def __copy__(self) -> Self: ...
    def __deepcopy__(self, memo: object, /) -> Self: ...
    def __reduce__(self) -> tuple[Callable[[list[float]], CompiledClock], tuple[list[float]]]: ...

def _cache_stats() -> dict[str, int]: ...
def _clock_from_flat(flat: Sequence[float]) -> CompiledClock: ...
def compile_clock(tl: Timeline) -> CompiledClock: ...
def tempo_at(tl: Timeline, c: Count) -> CountsPerMinute: ...
def count_to_seconds(tl: Timeline, c: Count) -> Seconds: ...
def seconds_to_count(tl: Timeline, s: Seconds) -> Count: ...
def seconds_per_count(tl: Timeline, c: Count) -> Seconds: ...
def describe_count(tl: Timeline, c: Count) -> str: ...
def count_to_seconds_batch(
    tl: Timeline, counts: npt.NDArray[np.float64] | Sequence[float]
) -> npt.NDArray[np.float64]: ...
def seconds_to_count_batch(
    tl: Timeline, seconds: npt.NDArray[np.float64] | Sequence[float]
) -> npt.NDArray[np.float64]: ...
def count_to_measure(tl: Timeline, c: Count) -> MeasureLabel | None: ...
def measure_to_count(tl: Timeline, measure: int, count_in_measure: float = 1.0) -> Count: ...
def validate_timeline(tl: Timeline) -> ValidationReport: ...
