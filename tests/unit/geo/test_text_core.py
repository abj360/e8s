#!/usr/bin/env python3

"""
test_text_core.py --- tests the core boundary of SVG parsing, font checks and text layout: caps
checked before allocating, and hostile input raised as e8s errors

Contains:
    test_regression_layout_caps_raise_before_allocating: refuses text over a layout cap before
        allocating for it, through layout_text and the core layout alike
    test_regression_svg_parse_refuses_hostile_data_with_e8s_errors: refuses oversized, overflowing
        and junk path data with SchemaError, the size before reading the text
    test_regression_core_font_check_raises_what_load_font_raises: names the same font, glyph and
        stroke for a bad stroke as load_font does
    test_regression_core_layout_refuses_non_finite_frames: raises GeometryError for a layout
        whose matrix overflows, never a panic
    test_regression_piece_evaluate_takes_any_real_parameter_array: evaluates every piece kind
        at a 1-D array of any real dtype or a sequence of numbers, refusing other shapes
    test_regression_core_layout_refuses_nan_with_schema_error: refuses a NaN frame number at the
        core boundary, and raises a NaN derived from overflow as the overflow
    test_regression_sample_subpaths_takes_only_parsed_pieces: refuses a piece of another class,
        even one with an evaluate method or a subclass, with GeometryError
    test_regression_overflowing_stroke_raises_font_error_without_a_warning: refuses a stroke
        that overflows while sampled with FontError, never a numpy RuntimeWarning first
    test_regression_piece_evaluate_refuses_non_numeric_parameters: refuses text, None, complex
        and other non-real parameters, and lets an error raised while reading them through
    test_regression_lone_surrogates_show_as_replacement_characters: names a lone surrogate in
        path data or a simplex lookup as U+FFFD, at its own position
"""

import tracemalloc
import warnings
from collections.abc import Callable
from decimal import Decimal

import numpy as np
import pytest

from e8s._core import geo
from e8s.core.caps import MAX_TEXT_CHARS
from e8s.core.errors import E8sError, FontError, GeometryError, SchemaError, UnknownRefError
from e8s.geo.font_strokes import sample_subpaths
from e8s.geo.fonts import MAX_GLYPH_PIECES, load_font
from e8s.geo.svg import (
    ArcPiece,
    CubicPiece,
    LinePiece,
    Piece,
    QuadPiece,
    Subpath,
    parse_path,
)
from e8s.geo.text import glyph_strokes
from e8s.geo.text_layout import MAX_LAYOUT_CHARS, MAX_LAYOUT_PIECES, layout_text
from tests.fixtures.fonts import tiny_bytes

ALLOCATION_BUDGET_BYTES = 1_000_000
FRAME = {"height": 1.0, "letter_spacing": 0.0, "line_spacing": 1.2}


def _peak_bytes_of_refusal(call: Callable[[], object], error: type[E8sError]) -> int:
    tracemalloc.start()
    try:
        with pytest.raises(error):
            call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def _zigzag(pieces: int) -> str:
    return "M0 0 " + " ".join(f"L{i % 2} {i + 1}" for i in range(pieces))


def test_regression_layout_caps_raise_before_allocating() -> None:
    """A 1,001-character text, and placed glyphs over the piece cap, raise within 1 MB.

    tracemalloc sees Python's allocations only, not the core's: the Rust test
    layout_caps_are_checked_before_any_stroke_is_laid pins that the core checks both piece caps
    before it lays out a stroke.
    """
    long_text = "H" * (MAX_LAYOUT_CHARS + 1)
    peak = _peak_bytes_of_refusal(
        lambda: layout_text(long_text, ["simplex"], 1.0, (0.0, 0.0)), SchemaError
    )
    assert peak < ALLOCATION_BUDGET_BYTES
    heavy = ("I", "tiny", 1.0, [_zigzag(MAX_GLYPH_PIECES)])
    copies = MAX_LAYOUT_PIECES // MAX_GLYPH_PIECES + 1
    placed = [(0, 0, float(index)) for index in range(copies)]
    peak = _peak_bytes_of_refusal(
        lambda: geo.lay_out_strokes([heavy], placed, [(0.0, 0.0)], (0.0, 0.0), 0.0, **FRAME),
        SchemaError,
    )
    assert peak < ALLOCATION_BUDGET_BYTES


def test_regression_svg_parse_refuses_hostile_data_with_e8s_errors() -> None:
    oversized = "M0 0" + " " * MAX_TEXT_CHARS
    peak = _peak_bytes_of_refusal(lambda: geo.svg_subpaths(oversized), SchemaError)
    assert peak < ALLOCATION_BUDGET_BYTES
    for d in ("M0 0 L1e308 0 l1e308 0 A1 1 0 0 1 5 5", "M0 0 A1e300 1e-300 0 0 1 1e300 1", "é٣"):
        with pytest.raises(SchemaError):
            geo.svg_subpaths(d)
    assert geo.svg_subpaths("M0 0 L1e308 0 l1e308 0")[0][1][1][2] == (float("inf"), 0.0)


def test_regression_core_font_check_raises_what_load_font_raises() -> None:
    strokes = ["M0 0 L1 1 M2 2 L3 3"]
    with pytest.raises(FontError) as loaded:
        load_font(tiny_bytes(glyphs={"é": {"advance": 4, "strokes": strokes}}))
    with pytest.raises(FontError) as checked:
        geo.check_font_strokes("tiny", [("é", strokes)])
    assert checked.value.to_dict() == loaded.value.to_dict()
    assert loaded.value.message == "glyph 'é' stroke 0 has 2 subpaths"


def test_regression_core_layout_refuses_non_finite_frames() -> None:
    glyph = ("I", "tiny", 1.0, ["M0 0 L0 10"])
    with pytest.raises(GeometryError) as caught:
        geo.lay_out_strokes([glyph], [(0, 0, 1e308)], [(1e308, 0.0)], (0.0, 0.0), 0.0, **FRAME)
    assert caught.value.message == "laid-out text overflows the float range"
    assert caught.value.context["at"] == [0.0, 0.0]
    with pytest.raises(SchemaError):
        geo.lay_out_strokes([glyph], [(1, 0, 0.0)], [(0.0, 0.0)], (0.0, 0.0), 0.0, **FRAME)


NAN = float("nan")


def test_regression_core_layout_refuses_nan_with_schema_error() -> None:
    """A NaN frame number is a SchemaError; a NaN scale, cursor or origin, which layout_text
    derives from the frame, is the float overflow it comes from, a GeometryError."""
    glyph = ("I", "tiny", 1.0, ["M0 0 L0 10"])
    frames: tuple[tuple[tuple[float, float], float, dict[str, float]], ...] = (
        ((0.0, NAN), 0.0, {}),
        ((0.0, 0.0), NAN, {}),
        ((0.0, 0.0), 0.0, {"height": NAN}),
        ((0.0, 0.0), 0.0, {"letter_spacing": NAN}),
        ((0.0, 0.0), 0.0, {"line_spacing": NAN}),
    )
    for at, rotation, changes in frames:
        with pytest.raises(SchemaError):
            geo.lay_out_strokes(
                [glyph], [(0, 0, 0.0)], [(0.0, 0.0)], at, rotation, **{**FRAME, **changes}
            )
    derived = (
        ([("I", "tiny", NAN, ["M0 0 L0 10"])], [(0, 0, 0.0)], [(0.0, 0.0)]),
        ([glyph], [(0, 0, NAN)], [(0.0, 0.0)]),
        ([glyph], [(0, 0, 0.0)], [(NAN, 0.0)]),
    )
    for glyphs, placed, origins in derived:
        with pytest.raises(GeometryError):
            geo.lay_out_strokes(glyphs, placed, origins, (0.0, 0.0), 0.0, **FRAME)
    with pytest.raises(GeometryError):
        layout_text("I", ["simplex"], NAN, (0.0, 0.0))


REAL_OBJECTS = (
    np.array([0.0, 1.0], dtype=object),
    np.array([0, 1], dtype=np.float16),
    np.array([0, 1], dtype=np.uint8),
)
NON_REAL_PARAMETERS = (
    ["0", "1"],
    np.array(["0", "1"]),
    [None, 1.0],
    np.array([None, 1.0], dtype=object),
    np.array([0j, 1 + 0j]),
    [0j, 1 + 0j],
    [Decimal(0), Decimal(1)],
)


class _Unreadable:
    """An array-like whose conversion runs out of memory."""

    def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
        """Raises MemoryError, as a huge conversion would."""
        raise MemoryError


def test_regression_piece_evaluate_refuses_non_numeric_parameters() -> None:
    for piece in PIECES:
        expected = piece.evaluate(np.array([0.0, 1.0]))
        for u in REAL_OBJECTS:
            np.testing.assert_array_equal(piece.evaluate(u), expected)
        for refused in NON_REAL_PARAMETERS:
            with pytest.raises(SchemaError):
                piece.evaluate(refused)  # type: ignore[arg-type]  # refused types on purpose
        with pytest.raises(MemoryError):
            piece.evaluate(_Unreadable())


class _DuckPiece:
    """A piece by its fields and evaluate method alone, of no class parse_path makes."""

    start = (0.0, 0.0)
    end = (1.0, 0.0)

    def evaluate(self, u: np.ndarray) -> np.ndarray:
        """Returns points along the x axis at parameters 0..1."""
        return np.stack([u, np.zeros_like(u)], axis=1)


class _NamedLine(LinePiece):
    """A subclass of LinePiece."""


def test_regression_sample_subpaths_takes_only_parsed_pieces() -> None:
    for piece in (_DuckPiece(), _NamedLine((0.0, 0.0), (1.0, 0.0))):
        pieces: tuple[Piece, ...] = (piece,)  # type: ignore[assignment]  # not a Piece on purpose
        subpath = Subpath((0.0, 0.0), pieces, closed=False)
        with pytest.raises(GeometryError) as caught:
            sample_subpaths([subpath])
        assert caught.value.context == {"piece": type(piece).__name__}


OVERFLOWING_STROKE = "M2 0 L1e308 0 L-1e308 0"


def test_regression_overflowing_stroke_raises_font_error_without_a_warning() -> None:
    glyphs = {"I": {"advance": 4, "strokes": [OVERFLOWING_STROKE]}}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(FontError) as caught:
            load_font(tiny_bytes(glyphs=glyphs))
    assert caught.value.message == "glyph 'I' stroke 0 has no finite positive length"


def test_regression_lone_surrogates_show_as_replacement_characters() -> None:
    with pytest.raises(SchemaError) as caught:
        parse_path("M0 0 L\ud800 1")
    assert caught.value.message == "bad path data near '\ufffd 1'"
    assert caught.value.context == {"position": 6, "token": "\ufffd 1"}
    with pytest.raises(UnknownRefError) as missing:
        glyph_strokes("\ud800", "simplex")
    assert missing.value.context == {"char": "\ufffd"}


PIECES: tuple[Piece, ...] = (
    LinePiece((0.0, 0.0), (2.0, 1.0)),
    QuadPiece((0.0, 0.0), (1.0, 2.0), (2.0, 0.0)),
    CubicPiece((0.0, 0.0), (1.0, 2.0), (2.0, -1.0), (3.0, 0.0)),
    ArcPiece((1.0, 0.0), (-1.0, 0.0), (0.0, 0.0), 1.0, 1.0, 0.0, 0.0, 180.0),
)
REAL_PARAMETERS = (
    np.array([0, 1]),
    np.array([0.0, 1.0], dtype=np.float32),
    np.array([False, True]),
    [0.0, 1.0],
    (0, 1),
)
REFUSED_PARAMETERS = (np.array(0.5), np.array([[0.0, 1.0]]), 0.5, "01")


def test_regression_piece_evaluate_takes_any_real_parameter_array() -> None:
    for piece in PIECES:
        expected = piece.evaluate(np.array([0.0, 1.0]))
        for u in REAL_PARAMETERS:
            points = piece.evaluate(u)
            assert points.dtype == np.float64
            np.testing.assert_array_equal(points, expected)
        for refused in REFUSED_PARAMETERS:
            with pytest.raises(SchemaError):
                piece.evaluate(refused)
