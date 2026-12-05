"""
clock.py --- converts counts to seconds and back through tempo sections, linear ramps and holds

The clock runs in the compiled core; this module names its functions, class and constants.

Contains:
    SECONDS_PER_MINUTE: the seconds of one minute
    SECONDS_MODE_CPM: the tempo of a seconds-mode timeline with no tempo section
    TENTHS_PER_SECOND, TENTHS_PER_MINUTE: the tenths of a second and of a minute
    TEMPO_DISPLAY_DIGITS: the decimals a described tempo keeps
    LOG1P_RATIO: below this relative tempo change a ramp's logarithm goes through log1p
    CompiledClock: answers count and second lookups by binary search over a timeline's pieces
    compile_clock(): compiles a timeline into its clock, refusing data that cannot convert
    tempo_at(): returns the tempo at a count, including ramps
    count_to_seconds(): converts a count to show seconds
    seconds_to_count(): converts show seconds to a count; during a hold returns its count
    seconds_per_count(): returns the length of one count at a count, for speed checks
    describe_count(): renders a count as readable time for the canvas and agent
"""

from e8s._core.time import LOG1P_RATIO as LOG1P_RATIO
from e8s._core.time import SECONDS_MODE_CPM as SECONDS_MODE_CPM
from e8s._core.time import SECONDS_PER_MINUTE as SECONDS_PER_MINUTE
from e8s._core.time import TEMPO_DISPLAY_DIGITS as TEMPO_DISPLAY_DIGITS
from e8s._core.time import TENTHS_PER_MINUTE as TENTHS_PER_MINUTE
from e8s._core.time import TENTHS_PER_SECOND as TENTHS_PER_SECOND
from e8s._core.time import CompiledClock as CompiledClock
from e8s._core.time import compile_clock as compile_clock
from e8s._core.time import count_to_seconds as count_to_seconds
from e8s._core.time import describe_count as describe_count
from e8s._core.time import seconds_per_count as seconds_per_count
from e8s._core.time import seconds_to_count as seconds_to_count
from e8s._core.time import tempo_at as tempo_at
