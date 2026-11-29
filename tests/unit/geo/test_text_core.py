#!/usr/bin/env python3

"""
test_text_core.py --- tests the core boundary of SVG parsing, font checks and text layout: caps
checked before allocating, and hostile input raised as e8s errors

Contains:
    test_regression_svg_parse_refuses_hostile_data_with_e8s_errors: refuses oversized, overflowing
        and junk path data with SchemaError, the size before reading the text
    test_regression_core_font_check_raises_what_load_font_raises: names the same font, glyph and
        stroke for a bad stroke as load_font does
    test_regression_lone_surrogates_show_as_replacement_characters: names a lone surrogate in
        path data or a simplex lookup as U+FFFD, at its own position
"""

import tracemalloc
from collections.abc import Callable

import pytest

from e8s._core import geo
from e8s.core.caps import MAX_TEXT_CHARS
from e8s.core.errors import E8sError, FontError, SchemaError, UnknownRefError
from e8s.geo.fonts import load_font
from e8s.geo.svg import parse_path
from e8s.geo.text import glyph_strokes
from tests.fixtures.fonts import tiny_bytes

ALLOCATION_BUDGET_BYTES = 1_000_000


def _peak_bytes_of_refusal(call: Callable[[], object], error: type[E8sError]) -> int:
    tracemalloc.start()
    try:
        with pytest.raises(error):
            call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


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


def test_regression_lone_surrogates_show_as_replacement_characters() -> None:
    with pytest.raises(SchemaError) as caught:
        parse_path("M0 0 L\ud800 1")
    assert caught.value.message == "bad path data near '� 1'"
    assert caught.value.context == {"position": 6, "token": "� 1"}
    with pytest.raises(UnknownRefError) as missing:
        glyph_strokes("\ud800", "simplex")
    assert missing.value.context == {"char": "\ufffd"}
