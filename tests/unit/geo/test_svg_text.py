#!/usr/bin/env python3

"""
test_svg_text.py --- tests SVG path import and the built-in stroke font

Contains:
    test_regression_parse_path_accepts_packed_arc_flags: parses packed arc flags the same as spaced
        ones
    test_regression_parse_path_scales_linearly_with_arc_count: parses one piece per arc, in under
        3x the CPU time per doubling of the arcs; a quadratic parser takes about 4x
    test_scaling_check_fails_on_a_quadratic_parser: proves the scaling check refuses a parser
        whose work grows with the square of the arcs
    test_regression_svg_outline_stretches_a_degenerate_span: fits a flat line across the full 20 m
        box width instead of leaving it 5 m
    test_regression_svg_outline_ignores_data_d_attributes: reads only the d attribute, not data-d,
        so one path gives one curve
    test_regression_svg_outline_applies_the_transform_attribute: applies transform="scale(4 1)" so a
        unit triangle fits as 8 x 2 m
    test_regression_svg_outline_honours_the_viewbox: maps a shape at 10..20 of a 100-unit viewBox to
        1..2 m in a 10 m box
    test_regression_svg_outline_expands_use_elements: draws one curve per <use> and none for the
        <defs> template
    test_regression_svg_outline_reads_basic_shapes: outlines a <rect> element as one closed curve
    test_regression_parse_path_rejects_closepath_with_missing_arguments: raises SchemaError for "M0
        0 L1 Z" instead of leaking ValueError
    test_regression_parse_path_accepts_packed_flags_before_a_fraction: parses "a1 1 0 01.5.5" as
        flags 0 and 1 then the point (0.5, 0.5)
    test_regression_parse_path_rejects_arc_flag_two: rejects the arc flag 2, which SVG allows only
        as 0 or 1
    test_regression_parse_path_rejects_fractional_arc_flag: rejects the arc flag 0.5, which SVG
        allows only as 0 or 1
    test_regression_parse_path_rejects_overflowing_numbers: rejects 1e400 instead of turning it into
        infinity
    test_regression_parse_path_rejects_unicode_digits: rejects the Arabic-Indic digit three instead
        of reading it as 3
    test_regression_parse_path_requires_a_leading_move: rejects path data that does not start with M
    test_regression_parse_path_rejects_oversized_data: raises SchemaError for path data over
        MAX_TEXT_CHARS before tokenizing
    test_regression_parse_path_rejects_a_command_where_a_number_belongs: raises SchemaError for "MM"
        instead of leaking ValueError
    test_regression_parse_path_rejects_arcs_that_overflow: raises SchemaError for an arc with a
        1e300 endpoint instead of leaking OverflowError
    test_regression_svg_outline_rejects_empty_data: raises an E8sError for empty data instead of
        leaking ValueError
    test_regression_svg_outline_rejects_bad_path_index: raises an E8sError for an out-of-range
        path_index instead of leaking IndexError
    test_regression_parse_path_rejects_arcs_with_non_finite_geometry: raises SchemaError for 1e80
        radii instead of returning NaN angles
    test_regression_svg_outline_rejects_arcs_with_non_finite_geometry: raises SchemaError for 1e80
        radii instead of leaking IndexError
    test_regression_arc_hint_names_only_the_finite_requirement: words the arc error hint around
        finiteness, not a one-sided size range
    test_regression_svg_outline_rejects_a_path_with_too_many_pieces: raises an E8sError for
        50,000 pieces
    test_regression_simplex_tables_are_read_only: refuses item assignment on SIMPLEX and FONTS
    test_regression_svg_arc_with_scaled_radii_round_trips: re-parses the written path data of an
        arc whose radii were scaled to reach its end into the same arc
    test_regression_scaled_arc_center_is_the_chord_midpoint: centers an arc whose radii were scaled
        to reach its end exactly on the chord midpoint
"""

import math
import sys
import time
from collections.abc import Callable

import numpy as np
import pytest

from e8s.core.caps import MAX_TEXT_CHARS
from e8s.core.errors import E8sError, SchemaError, UnknownRefError
from e8s.core.types import Box2
from e8s.core.util import approx_equal
from e8s.geo.curves import SvgCurve
from e8s.geo.shapes import svg_outline, text_outline
from e8s.geo.svg import ArcPiece, parse_path
from e8s.geo.text import FONTS, SIMPLEX
from tests.helpers import fails_after

BOX = Box2(min=(0.0, 0.0), max=(10.0, 10.0))
WIDE_BOX = Box2(min=(0.0, 0.0), max=(20.0, 2.0))
SCALED_BOX = Box2(min=(0.0, 0.0), max=(8.0, 8.0))
SIGNAL_TIMEOUT_S = 5
# 5 500 arcs parse in about 10 ms (measured 2026-12-01). The scaling check times them and
# 2**DOUBLINGS times as many, and keeps the fastest of TIMING_RUNS runs of each.
ARC_COUNT = 5_500
DOUBLINGS = 2
TIMING_RUNS = 9
# The quadratic stand-in parses every prefix in steps of this many arcs: 4 times the arcs is
# 22 times the work, about 4.7 per doubling.
QUADRATIC_STEP_ARCS = 2_000
SCALING_TIMEOUT_S = 10
MAX_SCALING_RATIO = 3.0
FIT_TOL_M = 1e-6
ROUND_TRIP_ABS_TOL = 1e-6
ROUND_TRIP_REL_TOL = 1e-9
SCALED_ARC_PATH = "M 0 0 M 0 0 A 0.4 -2E-1 1 0 0 2 -12"
SHORT_RADII_ARC_PATH = "M 0 0 A 6.1 3 1 0 0 2 -12"
FLATTEN_TOL_M = 0.001
BAD_PATH_INDEX = 5
VIEWBOX_SVG = '<svg viewBox="0 0 100 100"><path d="M10 10 L20 10 L20 20"/></svg>'
USE_SVG = (
    '<svg><defs><path id="a" d="M0 0 L1 0"/></defs><use href="#a"/><use href="#a" x="5"/></svg>'
)


def test_parse_path_absolute_and_relative_lines() -> None:
    subpaths = parse_path("M0 0 L10 0 l0 10 h-10 z")
    assert len(subpaths) == 1
    assert subpaths[0].closed
    assert approx_equal(subpaths[0].pieces[0].end, (10.0, 0.0))


def test_parse_path_splits_subpaths() -> None:
    assert len(parse_path("M0 0 L1 0 M5 5 L6 5")) == 2


def test_parse_path_rejects_unknown_command() -> None:
    with pytest.raises(SchemaError):
        parse_path("M0 0 X4 4")


def test_svg_outline_fits_box_and_keeps_aspect() -> None:
    curves = svg_outline("M0 0 L20 0 L20 10 Z", BOX)
    pts = np.vstack([c.to_polyline(0.01) for c in curves])
    assert approx_equal(pts[:, 0].min(), 0.0)
    assert approx_equal(pts[:, 0].max(), 10.0)
    assert approx_equal(pts[:, 1].max() - pts[:, 1].min(), 5.0)


def test_svg_outline_flips_y_so_top_is_upstage() -> None:
    curve = svg_outline("M0 0 L0 10", BOX)[0]
    assert curve.point_at(0.0)[1] > curve.point_at(curve.length())[1]


def test_svg_cubic_and_arc_commands() -> None:
    cubic = svg_outline("M0 0 C0 10 10 10 10 0", BOX, keep_aspect=False)[0]
    assert cubic.length() > 10.0
    wide = Box2(min=(0.0, 0.0), max=(10.0, 5.0))
    half = svg_outline("M0 0 A5 5 0 0 1 10 0", wide, flip_y=False)[0]
    assert approx_equal(half.length(), math.pi * 5, abs_tol=1e-3)


def test_svg_outline_selects_path_index() -> None:
    assert len(svg_outline("M0 0 L1 0 M0 1 L1 1", BOX, path_index=1)) == 1


def test_text_outline_height_and_position() -> None:
    curves = text_outline("HI", "simplex", 2.0, (0.0, 0.0))
    pts = np.vstack([c.to_polyline(0.01) for c in curves])
    assert approx_equal(pts[:, 1].max() - pts[:, 1].min(), 2.0)
    assert approx_equal(pts[:, 0].min(), 0.0)


def test_text_outline_unknown_font_or_glyph() -> None:
    with pytest.raises(UnknownRefError):
        text_outline("A", "comic", 1.0, (0, 0))
    with pytest.raises(UnknownRefError):
        text_outline("~", "simplex", 1.0, (0, 0))


def test_regression_parse_path_accepts_packed_arc_flags() -> None:
    packed = parse_path("M0 0 a1 1 0 011 1")
    spaced = parse_path("M0 0 a1 1 0 0 1 1 1")
    assert len(packed[0].pieces) == 1
    assert packed[0].pieces[0] == spaced[0].pieces[0]
    assert approx_equal(packed[0].pieces[0].end, (1.0, 1.0))


def _bounds(curves: list[SvgCurve]) -> tuple[float, float, float, float]:
    pts = np.vstack([curve.to_polyline(FLATTEN_TOL_M) for curve in curves])
    return (
        float(pts[:, 0].min()),
        float(pts[:, 1].min()),
        float(pts[:, 0].max()),
        float(pts[:, 1].max()),
    )


def _arc_path(arc_count: int) -> str:
    return "M0 0 " + "a1 1 0 011 1 " * arc_count


def _scaling_per_doubling(parse: Callable[[int], object], arc_count: int) -> float:
    """Returns how many times longer `parse` takes per doubling of the arcs, from `arc_count`
    to `arc_count * 2**DOUBLINGS`: the geometric mean over the doublings.

    Each size keeps the fastest of TIMING_RUNS runs, the sizes interleaved, in this thread's CPU
    time, so other processes' load and waits for a core add nothing to a run.
    """
    sizes = (arc_count, arc_count * 2**DOUBLINGS)
    fastest = dict.fromkeys(sizes, math.inf)
    for _ in range(TIMING_RUNS):
        for count in sizes:
            started = time.thread_time()
            parse(count)
            fastest[count] = min(fastest[count], time.thread_time() - started)
    return float((fastest[sizes[1]] / fastest[sizes[0]]) ** (1 / DOUBLINGS))


@pytest.mark.slow
@pytest.mark.timing
@fails_after(SCALING_TIMEOUT_S)
@pytest.mark.skipif(sys.platform == "win32", reason="signal timeout")
def test_regression_parse_path_scales_linearly_with_arc_count() -> None:
    """Parses exactly one piece per arc and takes under 3x the time per doubling (P0 #8).

    The piece counts check the work exactly; the timing guard compares the fastest CPU time of
    each size, and a quadratic parser takes about 4x per doubling.
    """
    sizes = (ARC_COUNT, ARC_COUNT * 2**DOUBLINGS)
    paths = {count: _arc_path(count) for count in sizes}
    pieces = {count: [len(sub.pieces) for sub in parse_path(path)] for count, path in paths.items()}
    assert pieces == {count: [count] for count in sizes}
    per_doubling = _scaling_per_doubling(lambda count: parse_path(paths[count]), ARC_COUNT)
    assert per_doubling < MAX_SCALING_RATIO


@pytest.mark.slow
@pytest.mark.timing
@fails_after(SCALING_TIMEOUT_S)
@pytest.mark.skipif(sys.platform == "win32", reason="signal timeout")
def test_scaling_check_fails_on_a_quadratic_parser() -> None:
    """Measures 3x or more per doubling for a parser that re-reads every prefix of the arcs."""
    prefixes = {
        count: [
            _arc_path(arcs) for arcs in range(QUADRATIC_STEP_ARCS, count + 1, QUADRATIC_STEP_ARCS)
        ]
        for count in (ARC_COUNT, ARC_COUNT * 2**DOUBLINGS)
    }

    def quadratic_parse(count: int) -> None:
        for prefix in prefixes[count]:
            parse_path(prefix)

    assert _scaling_per_doubling(quadratic_parse, ARC_COUNT) >= MAX_SCALING_RATIO


@pytest.mark.defect("UP-9.1-37")
@pytest.mark.xfail(strict=True, reason="UP-9.1-37")
def test_regression_svg_outline_stretches_a_degenerate_span() -> None:
    """Fits a flat line across the full 20 m box width instead of leaving it 5 m (audit 9.1)."""
    min_x, _, max_x, _ = _bounds(svg_outline("M0 0 L5 0", WIDE_BOX))
    assert approx_equal(max_x - min_x, 20.0, abs_tol=FIT_TOL_M)


@pytest.mark.defect("UP-9.1-38")
@pytest.mark.xfail(strict=True, reason="UP-9.1-38")
def test_regression_svg_outline_ignores_data_d_attributes() -> None:
    """Reads only the d attribute, not data-d, so one path gives one curve (audit 9.1)."""
    markup = '<path data-d="M0 0 L9 9" d="M0 0 L1 0"/>'
    assert len(svg_outline(markup, BOX)) == 1


@pytest.mark.defect("UP-9.1-39")
@pytest.mark.xfail(strict=True, reason="UP-9.1-39")
def test_regression_svg_outline_applies_the_transform_attribute() -> None:
    """Applies transform="scale(4 1)" so a unit triangle fits as 8 x 2 m (audit 9.1)."""
    markup = '<path d="M0 0 L1 0 L1 1 Z" transform="scale(4 1)"/>'
    min_x, min_y, max_x, max_y = _bounds(svg_outline(markup, SCALED_BOX))
    assert approx_equal((max_x - min_x, max_y - min_y), (8.0, 2.0), abs_tol=FIT_TOL_M)


@pytest.mark.defect("UP-9.1-40")
@pytest.mark.xfail(strict=True, reason="UP-9.1-40")
def test_regression_svg_outline_honours_the_viewbox() -> None:
    """Maps a shape at 10..20 of a 100-unit viewBox to 1..2 m in a 10 m box (audit 9.1)."""
    min_x, _, max_x, _ = _bounds(svg_outline(VIEWBOX_SVG, BOX))
    assert approx_equal((min_x, max_x), (1.0, 2.0), abs_tol=FIT_TOL_M)


@pytest.mark.defect("UP-9.1-41")
@pytest.mark.xfail(strict=True, reason="UP-9.1-41")
def test_regression_svg_outline_expands_use_elements() -> None:
    """Draws one curve per <use> and none for the <defs> template (audit 9.1)."""
    assert len(svg_outline(USE_SVG, BOX)) == 2


@pytest.mark.defect("UP-9.1-42")
@pytest.mark.xfail(strict=True, reason="UP-9.1-42")
def test_regression_svg_outline_reads_basic_shapes() -> None:
    """Outlines a <rect> element as one closed curve (audit 9.1)."""
    curves = svg_outline('<svg><rect width="2" height="1"/></svg>', BOX)
    assert len(curves) == 1
    assert curves[0].closed


def test_regression_parse_path_rejects_closepath_with_missing_arguments() -> None:
    """Raises SchemaError for "M0 0 L1 Z" instead of leaking ValueError (audit 9.1)."""
    with pytest.raises(SchemaError):
        parse_path("M0 0 L1 Z")


def test_regression_parse_path_rejects_oversized_data() -> None:
    """Raises SchemaError for path data over MAX_TEXT_CHARS before tokenizing it."""
    with pytest.raises(SchemaError):
        parse_path("M0 0" + " " * MAX_TEXT_CHARS)


def test_regression_parse_path_rejects_a_command_where_a_number_belongs() -> None:
    """Raises SchemaError for "MM" instead of leaking ValueError from float("M")."""
    with pytest.raises(SchemaError):
        parse_path("MM")


def test_regression_parse_path_rejects_arcs_that_overflow() -> None:
    """Raises SchemaError for an arc ending at 1e300 instead of leaking OverflowError."""
    with pytest.raises(SchemaError):
        parse_path("M0 0 A.1 .1 0 0 1 .1e300 .1")


NAN_ARC_PATH = "M0 0 A1e80 1e80 0 0 1 1 1"


def test_regression_parse_path_rejects_arcs_with_non_finite_geometry() -> None:
    """Raises SchemaError for 1e80 radii instead of returning an arc with NaN angles."""
    with pytest.raises(SchemaError):
        parse_path(NAN_ARC_PATH)


def test_regression_svg_outline_rejects_arcs_with_non_finite_geometry() -> None:
    """Raises SchemaError for 1e80 radii instead of leaking IndexError and a RuntimeWarning."""
    with pytest.raises(SchemaError):
        svg_outline(NAN_ARC_PATH + " L2 0", BOX)


def test_regression_arc_hint_names_only_the_finite_requirement() -> None:
    """Keeps "smaller" out of the hint, since radii that are too small fail the same check."""
    with pytest.raises(SchemaError) as caught:
        svg_outline(NAN_ARC_PATH + " L2 0", BOX)
    assert "finite" in caught.value.hint
    assert "smaller" not in caught.value.hint


def test_regression_svg_outline_rejects_a_path_with_too_many_pieces() -> None:
    """Raises an E8sError for 50,000 pieces instead of building a 12.8-million-sample table."""
    with pytest.raises(E8sError):
        svg_outline("M0 0" + "h1" * 50_000, BOX)


def test_regression_parse_path_accepts_packed_flags_before_a_fraction() -> None:
    """Parses "a1 1 0 01.5.5" as flags 0 and 1 then the point (0.5, 0.5) (audit 9.1)."""
    piece = parse_path("M0 0 a1 1 0 01.5.5")[0].pieces[0]
    assert approx_equal(piece.end, (0.5, 0.5), abs_tol=FIT_TOL_M)


def test_regression_parse_path_rejects_arc_flag_two() -> None:
    """Rejects the arc flag 2, which SVG allows only as 0 or 1 (audit 9.1)."""
    with pytest.raises(SchemaError):
        parse_path("M0 0 a1 1 0 2 0 1 1")


def test_regression_parse_path_rejects_fractional_arc_flag() -> None:
    """Rejects the arc flag 0.5, which SVG allows only as 0 or 1 (audit 9.1)."""
    with pytest.raises(SchemaError):
        parse_path("M0 0 a1 1 0 0.5 0 1 1")


def test_regression_parse_path_rejects_overflowing_numbers() -> None:
    """Rejects 1e400 instead of turning it into infinity (audit 9.1)."""
    with pytest.raises(SchemaError):
        parse_path("M0 0 L1e400 1")


def test_regression_parse_path_rejects_unicode_digits() -> None:
    """Rejects the Arabic-Indic digit three instead of reading it as 3 (audit 9.1)."""
    with pytest.raises(SchemaError):
        parse_path("M0 0 L٣ 1")


def test_regression_parse_path_requires_a_leading_move() -> None:
    """Rejects path data that does not start with M (audit 9.1)."""
    with pytest.raises(SchemaError):
        parse_path("L1 1")


def test_regression_svg_outline_rejects_empty_data() -> None:
    """Raises an E8sError for empty data instead of leaking ValueError (audit 9.1)."""
    with pytest.raises(E8sError):
        svg_outline("", BOX)


def test_regression_svg_outline_rejects_bad_path_index() -> None:
    """Raises an E8sError for an out-of-range path_index instead of leaking IndexError."""
    with pytest.raises(E8sError):
        svg_outline("M0 0 L1 1", BOX, path_index=BAD_PATH_INDEX)


def test_regression_simplex_tables_are_read_only() -> None:
    with pytest.raises(TypeError):
        FONTS["other"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        SIMPLEX["?"] = ()  # type: ignore[index]


def test_regression_parse_path_names_the_bad_flag_in_context() -> None:
    """Reports the position and token of a bad arc flag and says flags are 0 or 1."""
    with pytest.raises(SchemaError) as caught:
        parse_path("M0 0 a1 1 0 2 0 1 1")
    assert caught.value.context["position"] == 12
    assert str(caught.value.context["token"]).startswith("2")
    assert "0 or 1" in caught.value.hint


def test_regression_parse_path_names_the_leading_token_in_context() -> None:
    """Reports the first token of path data that does not open with a move."""
    with pytest.raises(SchemaError) as caught:
        parse_path("L1 1")
    assert caught.value.context == {"position": 0, "token": "L"}
    assert "M" in caught.value.hint


def test_regression_parse_path_rejects_non_ascii_whitespace() -> None:
    """Rejects a no-break space between numbers; SVG separators are ASCII only."""
    with pytest.raises(SchemaError):
        parse_path("M0\u00a00 L1 1")


def test_regression_parse_path_numbers_after_close_name_the_token() -> None:
    """Rejects numbers after Z with a message that names the token, not a missing M."""
    with pytest.raises(SchemaError) as caught:
        parse_path("M0 0 L1 1 Z 1 1")
    assert "start with M" not in caught.value.message
    assert caught.value.context == {"token": "1", "token_index": 7}
    assert "command letter" in caught.value.hint


def test_regression_svg_arc_with_scaled_radii_round_trips() -> None:
    """Re-parses an arc whose too-small radii were scaled up into the same arc."""
    subpath = parse_path(SCALED_ARC_PATH)[0]
    first = subpath.pieces[0]
    second = parse_path(subpath.to_d())[0].pieces[0]
    assert isinstance(first, ArcPiece)
    assert isinstance(second, ArcPiece)
    assert approx_equal(
        (*first.center, first.rx, first.ry, first.theta1_deg, first.dtheta_deg),
        (*second.center, second.rx, second.ry, second.theta1_deg, second.dtheta_deg),
        abs_tol=ROUND_TRIP_ABS_TOL,
        rel_tol=ROUND_TRIP_REL_TOL,
    )


def test_regression_scaled_arc_center_is_the_chord_midpoint() -> None:
    """Centers an arc on the chord midpoint once its too-small radii are scaled to fit."""
    piece = parse_path(SHORT_RADII_ARC_PATH)[0].pieces[0]
    assert isinstance(piece, ArcPiece)
    assert piece.center == (1.0, -6.0)
