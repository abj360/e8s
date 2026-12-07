#!/usr/bin/env python3

"""
test_parity_geo.py --- gates the compiled core's curves, arc-length tables and projection
against the v0.4.0 oracle

Contains:
    test_curve_points_match_v040_for_every_kind: samples the same points, tangents, lengths and
        breaks at 1,001 arc lengths per curve, and flattens every curve to the same vertices
    test_curve_inverse_keeps_np_interp_edge_rules: maps arc lengths on table nodes, plateaus and
        both ends to the same points as `np.interp` did
    test_projection_matches_v040_with_its_scan_and_golden_section: projects targets on every
        curve and behind the ends of open ones to the same arc lengths, and targets off every
        curve to points at the same distance
    test_svg_pieces_match_v040_on_the_fuzz_corpus: parses the seeded SVG corpus into the same
        pieces, points and errors, and bundled font strokes as fast or faster
    test_text_outline_matches_v040_for_every_bundled_font: lays out every glyph of every
        bundled font into the same strokes, and text as fast or faster
    test_fonts_load_as_v040: loads bundled and broken fonts to the same fonts and errors, as
        fast or faster
    test_simplex_glyphs_come_from_the_core: serves the simplex table and lookups from the core,
        a lone surrogate shown as U+FFFD
    test_regression_off_curve_arc_lengths_stay_within_their_v040_bound: projects each target
        off a curve to an arc length within WINDOW_MARGIN of its flat window of v0.4.0's,
        recorded as intended
    test_transforms_match_v040_on_points_curves_and_sets: builds the same matrices and moves
        points, curves and sets to the same places, as fast or faster, with the same errors
    test_snap_reports_match_v040: snaps, aligns and distributes to the same points with the same
        snap reports, as fast or faster
    test_region_validity_matches_v040: accepts and refuses the seeded outlines as region() and
        Region did, with the same messages, as fast or faster
    test_region_rings_keep_v040_orientation_and_start: keeps the caller's start vertex and
        direction in every ring region() returns and Region stores
    test_region_area_and_covers_match_v040: measures areas within the value gate and locates
        points on edges, vertices and in holes as Shapely does, as fast or faster
    test_scatter_matches_v040_point_for_point: keeps every Bridson sample of seeds 0 to 99 in
        the same order with identical counts and decisions, positions within 3.55e-15 m (the
        geo_scatter area), and picks the same spots, as fast or faster
    test_fill_and_space_along_match_v040: fills, spaces, blocks and rings the same spots as
        v0.4.0, as fast or faster
    test_neighbours_match_v040_including_ties: finds the same nearest-neighbour and mirror gaps
        among duplicates, grids, lattices and mirror pairs, and the same lengths, extents,
        distance matrices and curvatures, with the same errors, as fast or faster
    test_symmetry_minimizer_matches_v040: evaluates the same mirror axes in the same order as
        scipy's bounded search and finds the same symmetry errors, as fast or faster
"""

from collections.abc import Callable

import numpy as np

import e8s
from e8s._core import geo
from e8s.geo import (
    affine,
    checks,
    curve_base,
    font_strokes,
    fonts,
    measure,
    regions,
    snapping,
    spacing,
    svg,
    text,
    text_layout,
    transforms,
)
from tests.parity.cases_geo import (
    SMALL_BATCH,
    SMALL_BATCHES,
    TIMED_BATCH,
    WINDOW_FLOOR_ULPS,
    off_curve_windows,
)
from tests.parity.run import AreaRun

PREFIX = "geo."
KINDS = 23
COORDINATES = 2
TIMED_POINTS_PER_CURVE = {
    "point_at_batches_timed": TIMED_BATCH,
    "point_at_small_batches_timed": SMALL_BATCHES * SMALL_BATCH,
}
# Off the curve the distance is flat at its minimum. Golden-section search stops anywhere f(s)
# is within its rounding of the minimum, so any last-bit difference (libm, numpy's SIMD loops,
# BLAS, np.interp's arm64 FMA, or one ulp of an SVG arc's sweep from libm's atan2) moves the
# projected arc length within that flat window. The window is off_curve_windows(); on macOS
# arm64 every difference from v0.4.0 is at most 2.84 windows (measured 2026-11-29).
WINDOW_MARGIN = 8.0
OFF_CURVE_CASE = "geo.curve_projection_off_curve_arc_length"
OFF_CURVE_KEY = "pos:arc_length"
SERVED = (
    "curve_length",
    "curve_point_at",
    "curve_tangent_at",
    "curve_points",
    "curve_breaks",
    "curve_chord_error",
    "curve_project",
    "curve_to_polyline",
)

AFFINE_SERVED = (
    "translation_matrix",
    "rotation_matrix",
    "scale_matrix",
    "mirror_matrix",
    "skew_matrix",
    "is_similarity",
    "transform_points",
    "transform_facing",
)
TRANSFORM_CASES = (
    "transforms_on_points",
    "matrices_and_facings",
    "transforms_on_curves",
    "transforms_on_sets",
    "transforms_timed",
    "set_transforms_timed",
)
SNAP_CASES = ("snap_reports", "snapping_timed")
SPACING_SERVED = (
    "along_stations",
    "interval_stations",
    "gap_stations",
    "block_points",
    "ring_points",
    "require_lattice_size",
    "fill_points",
    "nearest_points",
    "require_sample_bound",
    "bridson_samples",
    "farthest_points",
    "random_points",
)
MEASURE_SERVED = (
    "polyline_length",
    "mean_point",
    "weighted_centroid",
    "point_bounds",
    "interval_gaps",
    "curvature_range",
    "symmetry_search",
)
CORE_MAPS = {
    transforms: ("push_radially", "respace_points", "blend_points", "linear_det"),
    snapping: ("snap_to_grid", "align_points", "distribute_points"),
}


def _passed(run: AreaRun, case: str) -> None:
    report = run.reports[f"{PREFIX}{case}"]
    assert report.discrete_mismatches == ()
    assert report.past_gate == ()
    assert report.values > 0


def test_curve_points_match_v040_for_every_kind(parity_area: Callable[[str], AreaRun]) -> None:
    for name in SERVED:
        assert vars(curve_base)[name] is getattr(geo, name)
    run = parity_area("geo")
    for case in (
        "curve_points_for_every_kind",
        "curve_polylines_for_every_kind",
        "point_at_batches_timed",
        "point_at_small_batches_timed",
    ):
        _passed(run, case)
    for case, per_curve in TIMED_POINTS_PER_CURVE.items():
        assert run.reports[f"{PREFIX}{case}"].values == KINDS * per_curve * COORDINATES


def test_curve_inverse_keeps_np_interp_edge_rules(parity_area: Callable[[str], AreaRun]) -> None:
    _passed(parity_area("geo"), "curve_inverse_edge_rules")


def test_projection_matches_v040_with_its_scan_and_golden_section(
    parity_area: Callable[[str], AreaRun],
) -> None:
    assert vars(curve_base)["curve_project"] is geo.curve_project
    run = parity_area("geo")
    _passed(run, "curve_projection_scan_and_golden_section")
    _passed(run, "curve_projection_off_curve")


def test_regression_off_curve_arc_lengths_stay_within_their_v040_bound(
    parity_area: Callable[[str], AreaRun],
) -> None:
    run = parity_area("geo")
    assert run.reports[OFF_CURVE_CASE].past_gate == ()
    core = np.asarray(run.core[OFF_CURVE_CASE][OFF_CURVE_KEY])
    oracle = np.asarray(run.oracle[OFF_CURVE_CASE][OFF_CURVE_KEY])
    windows = off_curve_windows(e8s)
    assert core.shape == oracle.shape == windows.shape
    assert bool((windows >= WINDOW_FLOOR_ULPS * np.spacing(np.abs(core))).all())
    assert bool((np.abs(core - oracle) <= WINDOW_MARGIN * windows).all())


def test_svg_pieces_match_v040_on_the_fuzz_corpus(parity_area: Callable[[str], AreaRun]) -> None:
    assert vars(svg)["svg_subpaths"] is geo.svg_subpaths
    run = parity_area("geo")
    for case in ("svg_pieces_on_the_fuzz_corpus", "svg_parse_timed"):
        _passed(run, case)


def test_fonts_load_as_v040(parity_area: Callable[[str], AreaRun]) -> None:
    assert vars(font_strokes)["sample_subpaths"] is geo.sample_subpaths
    assert vars(fonts)["check_font_strokes"] is geo.check_font_strokes
    run = parity_area("geo")
    for case in ("font_errors", "font_loads_timed"):
        _passed(run, case)


def test_simplex_glyphs_come_from_the_core(parity_area: Callable[[str], AreaRun]) -> None:
    assert vars(text)["glyph_strokes"] is geo.glyph_strokes
    assert vars(text)["SIMPLEX"] is geo.SIMPLEX
    run = parity_area("geo")
    assert run.reports[f"{PREFIX}text_with_lone_surrogates"].discrete_mismatches == ()


def test_text_outline_matches_v040_for_every_bundled_font(
    parity_area: Callable[[str], AreaRun],
) -> None:
    assert vars(text_layout)["lay_out_strokes"] is geo.lay_out_strokes
    run = parity_area("geo")
    for case in ("text_outline_for_every_bundled_font", "text_layout_timed"):
        _passed(run, case)


def _matched(run: AreaRun, case: str) -> None:
    report = run.reports[f"{PREFIX}{case}"]
    assert report.discrete_mismatches == ()
    assert report.past_gate == ()


def test_transforms_match_v040_on_points_curves_and_sets(
    parity_area: Callable[[str], AreaRun],
) -> None:
    for name in AFFINE_SERVED:
        assert vars(affine)[name] is getattr(geo, name)
    assert vars(checks)["pick"] is geo.pick
    for name in CORE_MAPS[transforms]:
        assert vars(transforms)[name] is getattr(geo, name)
    run = parity_area("geo")
    for case in TRANSFORM_CASES:
        _passed(run, case)
    _matched(run, "transform_errors")


def test_snap_reports_match_v040(parity_area: Callable[[str], AreaRun]) -> None:
    for name in CORE_MAPS[snapping]:
        assert vars(snapping)[name] is getattr(geo, name)
    run = parity_area("geo")
    for case in SNAP_CASES:
        _passed(run, case)


def test_region_validity_matches_v040(parity_area: Callable[[str], AreaRun]) -> None:
    assert vars(regions)["polygon_defect"] is geo.polygon_defect
    run = parity_area("geo")
    _passed(run, "region_verdicts")
    for case in (
        "region_model_verdicts",
        "region_validity_timed",
        "region_model_timed",
        "region_spiky_stars_timed",
        "region_combs_timed",
        "region_crenellations_timed",
        "region_spirals_timed",
        "region_fans_timed",
        "region_staircases_timed",
        "region_snapped_circles_timed",
        "region_many_holes_timed",
        "region_framed_holes_timed",
    ):
        _matched(run, case)


def test_region_rings_keep_v040_orientation_and_start(
    parity_area: Callable[[str], AreaRun],
) -> None:
    _passed(parity_area("geo"), "region_rings_keep_v040_orientation_and_start")


def test_region_area_and_covers_match_v040(parity_area: Callable[[str], AreaRun]) -> None:
    run = parity_area("geo")
    for case in ("region_area", "region_area_timed"):
        _passed(run, case)
    for case in ("region_covers", "region_covers_timed"):
        _matched(run, case)


def test_scatter_matches_v040_point_for_point(parity_area: Callable[[str], AreaRun]) -> None:
    for name in ("require_sample_bound", "bridson_samples", "farthest_points", "random_points"):
        assert vars(spacing)[name] is getattr(geo, name)
    seeds = parity_area("geo_scatter").reports["geo_scatter.scatter_samples_seeds_0_to_99"]
    assert seeds.discrete_mismatches == ()
    assert seeds.past_gate == ()
    assert seeds.values > 0
    run = parity_area("geo")
    for case in (
        "scatter_picks",
        "scatter_timed",
        "farthest_timed",
    ):
        _passed(run, case)


def test_fill_and_space_along_match_v040(parity_area: Callable[[str], AreaRun]) -> None:
    for name in SPACING_SERVED:
        assert vars(spacing)[name] is getattr(geo, name)
    run = parity_area("geo")
    for case in (
        "fill_lattices",
        "space_along_curves",
        "blocks_and_rings",
        "space_along_timed",
        "fill_timed",
    ):
        _passed(run, case)


def test_neighbours_match_v040_including_ties(parity_area: Callable[[str], AreaRun]) -> None:
    for name in MEASURE_SERVED:
        assert vars(measure)[name] is getattr(geo, name)
    assert vars(measure)["core_mirror_gaps"] is geo.mirror_gaps
    assert vars(measure)["core_distance_matrix"] is geo.distance_matrix
    run = parity_area("geo")
    for case in (
        "measure_values",
        "neighbour_gaps_with_ties",
        "neighbours_timed",
        "distance_matrix_timed",
        "measures_timed",
    ):
        _passed(run, case)
    _matched(run, "measure_input_types")
    _matched(run, "measure_work_caps")


def test_symmetry_minimizer_matches_v040(parity_area: Callable[[str], AreaRun]) -> None:
    assert vars(measure)["symmetry_search"] is geo.symmetry_search
    assert not hasattr(measure, "minimize_scalar")
    run = parity_area("geo")
    for case in ("symmetry_minimizer_sequences", "symmetry_timed"):
        _passed(run, case)
    counts = run.core[f"{PREFIX}symmetry_minimizer_sequences"]["evaluations"]
    assert isinstance(counts, list)
    assert any(count != 0 for count in counts)
