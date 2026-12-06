#!/usr/bin/env python3

"""
cases_geo_scatter.py --- the parity area that compares every Bridson sample of seeds 0 to 99
with v0.4.0's

The case is geo_spacing.py's; it runs as an area of its own because the oracle spends about 20
seconds on it, which would take the geo area near pytest's 60-second hang dump.

Contains:
    CASES: the geo_scatter area's case
"""

from tests.parity.cases import Case
from tests.parity.geo_spacing import scatter_samples_seeds_0_to_99

CASES = (
    Case(
        area="geo_scatter",
        name="scatter_samples_seeds_0_to_99",
        run=scatter_samples_seeds_0_to_99,
    ),
)
