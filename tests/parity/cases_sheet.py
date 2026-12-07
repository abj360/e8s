#!/usr/bin/env python3

"""
cases_sheet.py --- parity cases for the sheet area: through sheet_bounds.py the bounds tests,
and through sheet_fits.py the similarity fit

Contains:
    CASES: the sheet area's cases
"""

from tests.parity.cases import Case
from tests.parity.sheet_bounds import (
    bounds_container_inputs_v040_mishandled,
    bounds_on_and_off_every_template,
    bounds_point_inputs,
    bounds_point_inputs_v040_mishandled,
    bounds_zero_d_inputs_v040_mishandled,
)
from tests.parity.sheet_fits import (
    similarity_fit_array_layouts,
    similarity_fit_on_seeded_landmarks,
    similarity_fit_refusals,
    similarity_fit_ties,
)

CASES = (
    Case(
        area="sheet",
        name="bounds_on_and_off_every_template",
        run=bounds_on_and_off_every_template,
        timed=True,
    ),
    Case(area="sheet", name="bounds_point_inputs", run=bounds_point_inputs),
    Case(
        area="sheet",
        name="bounds_point_inputs_v040_mishandled",
        run=bounds_point_inputs_v040_mishandled,
    ),
    Case(
        area="sheet",
        name="bounds_container_inputs_v040_mishandled",
        run=bounds_container_inputs_v040_mishandled,
    ),
    Case(
        area="sheet",
        name="bounds_zero_d_inputs_v040_mishandled",
        run=bounds_zero_d_inputs_v040_mishandled,
    ),
    Case(
        area="sheet",
        name="similarity_fit_on_seeded_landmarks",
        run=similarity_fit_on_seeded_landmarks,
        timed=True,
    ),
    Case(area="sheet", name="similarity_fit_ties", run=similarity_fit_ties),
    Case(area="sheet", name="similarity_fit_array_layouts", run=similarity_fit_array_layouts),
    Case(area="sheet", name="similarity_fit_refusals", run=similarity_fit_refusals),
)
