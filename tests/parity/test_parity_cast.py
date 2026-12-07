#!/usr/bin/env python3

"""
test_parity_cast.py --- gates the compiled selection language and spatial picks against v0.4.0

Contains:
    test_selection_results_and_errors_match_v040: every expression of the select tests, the
        fuzz corpus and the edge forms selects, parses and refuses as v0.4.0 did, error field
        by field, from shows, sets and casts
    test_hostile_selections_match_v040: text at the character cap, past it and nested 100,000
        deep gives v0.4.0's results and refusals
    test_listed_selections_and_spatial_picks_match_v040: ID lists, Selections, near and
        in_region pick and refuse as v0.4.0 did, at radii exactly on a spot's distance
    test_timed_cases_match_v040: the timed selections and picks give v0.4.0's IDs
"""

from collections.abc import Callable

from e8s._core import cast as core_cast
from e8s.cast import select
from tests.parity.run import AreaRun

PREFIX = "cast."


def _passed(run: AreaRun, case: str) -> None:
    report = run.reports[f"{PREFIX}{case}"]
    assert report.discrete_mismatches == ()
    assert report.past_gate == ()


def test_selection_results_and_errors_match_v040(parity_area: Callable[[str], AreaRun]) -> None:
    assert select.normalize_v1_selector("T1+T2&T2") == core_cast.normalize_v1_selector("T1+T2&T2")
    run = parity_area("cast")
    for case in ("selection_results_and_errors", "selection_parsing"):
        _passed(run, case)
    _passed(run, "selection_with_lone_surrogates")
    selected = run.core[f"{PREFIX}selection_results_and_errors"]["selected"]
    assert isinstance(selected, list)
    assert any("error" in record for record in selected if isinstance(record, dict))
    assert any("ok" in record for record in selected if isinstance(record, dict))


def test_hostile_selections_match_v040(parity_area: Callable[[str], AreaRun]) -> None:
    _passed(parity_area("cast"), "selection_hostile_sizes")


def test_listed_selections_and_spatial_picks_match_v040(
    parity_area: Callable[[str], AreaRun],
) -> None:
    run = parity_area("cast")
    _passed(run, "listed_selections")
    _passed(run, "spatial_picks")


def test_timed_cases_match_v040(parity_area: Callable[[str], AreaRun]) -> None:
    run = parity_area("cast")
    for case in ("select_on_5000_spots_timed", "parse_selector_timed", "near_timed"):
        _passed(run, case)
    _passed(run, "in_region_timed")
