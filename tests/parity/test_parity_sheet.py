#!/usr/bin/env python3

"""
test_parity_sheet.py --- gates the compiled bounds tests and similarity fit against the v0.4.0
oracle

Contains:
    test_bounds_match_v040_on_and_off_every_template: tells on-surface and walkable points as
        v0.4.0 did on and beside every ring of every template and of sheets with holes and
        slanted, concave outlines; points on an outline are covered, a hair outside are not
    test_similarity_fit_matches_v040_including_the_reflection_guard: fits seeded, tied and
        differently laid out landmark sets within 1e-9 m of v0.4.0, and refuses what v0.4.0
        refused, mirrored sets included, with the same codes, messages, hints and contexts
"""

from collections.abc import Callable

import numpy as np

import e8s
from e8s._core import sheet as core_sheet
from tests.parity.run import AreaRun
from tests.parity.sheet_bounds import INSIDE, ON, OUTSIDE

PREFIX = "sheet."
BOUNDS_CASE = "bounds_on_and_off_every_template"
BOUNDS_INPUTS = "bounds_point_inputs"
FIT_CASES = (
    "similarity_fit_on_seeded_landmarks",
    "similarity_fit_ties",
    "similarity_fit_array_layouts",
)
FIT_REFUSALS = "similarity_fit_refusals"
SEEDED_FITS = "similarity_fit_on_seeded_landmarks"
REFLECTION = "REFLECTION: "


def _passed(run: AreaRun, case: str) -> None:
    report = run.reports[f"{PREFIX}{case}"]
    assert report.discrete_mismatches == ()
    assert report.past_gate == ()


def _served_by_the_core(names: tuple[str, ...]) -> None:
    for name in names:
        assert getattr(e8s, name) is getattr(core_sheet, name), name


def test_bounds_match_v040_on_and_off_every_template(parity_area: Callable[[str], AreaRun]) -> None:
    _served_by_the_core(("on_surface", "walkable"))
    run = parity_area("sheet")
    _passed(run, BOUNDS_CASE)
    _passed(run, BOUNDS_INPUTS)
    oracle, core = run.oracle[f"{PREFIX}{BOUNDS_CASE}"], run.core[f"{PREFIX}{BOUNDS_CASE}"]
    for key in ("on_surface", "walkable", "labels", "points_per_sheet"):
        assert np.array_equal(np.asarray(oracle[key]), np.asarray(core[key])), key
    labels = np.asarray(core["labels"])
    surface = np.asarray(core["on_surface"])
    walk = np.asarray(core["walkable"])
    assert surface[labels == ON].all()
    assert surface[labels == INSIDE].all()
    assert not surface[labels == OUTSIDE].any()
    assert 0 < int(walk.sum()) < int(surface.sum())


def test_similarity_fit_matches_v040_including_the_reflection_guard(
    parity_area: Callable[[str], AreaRun],
) -> None:
    _served_by_the_core(("similarity_fit",))
    run = parity_area("sheet")
    for case in (*FIT_CASES, FIT_REFUSALS):
        _passed(run, case)
        oracle, core = run.oracle[f"{PREFIX}{case}"], run.core[f"{PREFIX}{case}"]
        for key, value in oracle.items():
            if not key.startswith("pos:"):
                assert core[key] == value, (case, key)
    seeded = run.core[f"{PREFIX}{SEEDED_FITS}"]["outcomes"]
    assert isinstance(seeded, list)
    refused = [record for record in seeded if isinstance(record, dict)]
    assert refused
    assert all(str(record["text"]).startswith(REFLECTION) for record in refused)
    assert len(refused) < len(seeded)
