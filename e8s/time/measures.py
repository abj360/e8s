"""
measures.py --- converts counts to 1-based measure labels and back, honouring length changes

Measures run in the compiled core; this module names its functions and constant.

Contains:
    MEASURE_TOL: the slack that keeps a count a hair short of a measure line on that line
    count_to_measure(): labels a count with its measure and count in measure
    measure_to_count(): finds the count where a measure label falls
"""

from e8s._core.time import MEASURE_TOL as MEASURE_TOL
from e8s._core.time import count_to_measure as count_to_measure
from e8s._core.time import measure_to_count as measure_to_count
