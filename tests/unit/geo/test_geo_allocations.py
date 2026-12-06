#!/usr/bin/env python3

"""
test_geo_allocations.py --- tests that curve, SVG and stroke bindings never ask Rust for a
buffer that may not fit without a way to refuse it

Contains:
    test_regression_an_evaluation_output_past_isize_max_raises_memory_error: points, tangents
        and raw points for 2**59 arc lengths reserve their 2**63-byte output fallibly and raise
        MemoryError, with no copy of a strided input first
    test_regression_a_model_sequence_too_long_to_copy_raises_memory_error: a polyline's points,
        a spline's points, a join's parts and an SVG curve's pieces claiming 2**62 items are
        reserved fallibly and raise MemoryError instead of a panic
    test_regression_piece_points_past_isize_max_raise_memory_error: an SVG piece's points at
        2**59 parameters reserve their output fallibly and raise MemoryError
    test_regression_subpaths_too_long_to_copy_raise_memory_error: sampling subpaths, or a
        subpath's pieces, claiming 2**62 items reserves the copy fallibly and raises MemoryError
    test_regression_argument_lists_too_long_to_copy_raise_memory_error: an SVG curve's transform
        rows and the glyph, stroke, placement and origin lists of the font check and of text
        layout, claiming 2**62 items, are read fallibly and raise MemoryError
    test_argument_lists_refuse_text_as_a_list: a str passed where one of those lists belongs
        raises TypeError
    test_regression_a_join_past_the_break_cap_raises_geometry_error: a join that reuses one part
        at each of 23 levels is refused before its break list is built
"""

from collections.abc import Callable, Iterator, Sequence
from typing import NamedTuple, cast, overload

import numpy as np
import numpy.typing as npt
import pytest

from e8s._core import geo
from e8s.core.errors import E8sError, GeometryError
from e8s.geo.curve_base import CurveBase
from e8s.geo.curves import CompositeCurve, Polyline, Segment
from e8s.geo.svg import LinePiece
from e8s.geo.svg import Subpath as ParsedSubpath

# One more arc length than an (N, 2) float64 output within isize::MAX bytes holds, so reserving
# the output overflows on every platform; a broadcast array of this size holds one float.
PAST_ISIZE_MAX_POINTS = 2**59
CLAIMED_ITEMS = 2**62
EVALUATIONS: dict[str, Callable[[CurveBase, npt.NDArray[np.float64]], object]] = {
    "curve_point_at": geo.curve_point_at,
    "curve_tangent_at": geo.curve_tangent_at,
    "curve_points": geo.curve_points,
}


class LongSequence(Sequence[object]):
    """Claims CLAIMED_ITEMS items but holds `items`, like a sequence too long to copy."""

    def __init__(self, items: tuple[object, ...]) -> None:
        self.items = items

    def __len__(self) -> int:
        return CLAIMED_ITEMS

    def __iter__(self) -> Iterator[object]:
        return iter(self.items)

    @overload
    def __getitem__(self, index: int) -> object: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[object]: ...

    def __getitem__(self, index: int | slice) -> object | Sequence[object]:
        return self.items[index]


class Subpath(NamedTuple):
    """Holds an SVG curve's pieces, as the parsed subpath does."""

    pieces: Sequence[object]


class SampledSubpath(NamedTuple):
    """Holds a parsed subpath's fields, as `sample_subpaths` reads them."""

    start: tuple[float, float]
    pieces: Sequence[object]
    closed: bool


class DuckCurve:
    """Carries a curve model's fields, with one sequence that claims CLAIMED_ITEMS items."""

    def __init__(self, kind: str, **fields: object) -> None:
        self.kind = kind
        for name, value in fields.items():
            setattr(self, name, value)


PAIRS = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0))
MODELS: dict[str, Callable[[], DuckCurve]] = {
    "polyline": lambda: DuckCurve("polyline", points=LongSequence(PAIRS), closed=False),
    "spline": lambda: DuckCurve("spline", points=LongSequence(PAIRS), alpha=0.5, closed=False),
    "composite": lambda: DuckCurve(
        "composite", parts=LongSequence((Segment(a=(0, 0), b=(1, 0)),)), closed=False
    ),
    "svg": lambda: DuckCurve(
        "svg",
        _subpath=Subpath(LongSequence(())),
        transform=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        closed=False,
    ),
}


@pytest.mark.parametrize("name", EVALUATIONS)
def test_regression_an_evaluation_output_past_isize_max_raises_memory_error(name: str) -> None:
    """Raises MemoryError, not an e8s error; the port aborted the process copying `s`."""
    s = np.broadcast_to(np.float64(0.5), (PAST_ISIZE_MAX_POINTS,))
    with pytest.raises(MemoryError) as raised:
        EVALUATIONS[name](Segment(a=(0, 0), b=(1, 0)), s)
    assert not isinstance(raised.value, E8sError)
    assert "points" in str(raised.value) or "tangents" in str(raised.value)


@pytest.mark.parametrize("kind", MODELS)
def test_regression_a_model_sequence_too_long_to_copy_raises_memory_error(kind: str) -> None:
    """Raises MemoryError; a point list used to panic with a capacity overflow."""
    with pytest.raises(MemoryError):
        geo.curve_length(cast("CurveBase", MODELS[kind]()))


def test_regression_piece_points_past_isize_max_raise_memory_error() -> None:
    """Raises MemoryError; the output used to panic with a capacity overflow."""
    u = np.broadcast_to(np.float64(0.5), (PAST_ISIZE_MAX_POINTS,))
    with pytest.raises(MemoryError) as raised:
        geo.svg_piece_points(LinePiece((0.0, 0.0), (1.0, 0.0)), u)
    assert not isinstance(raised.value, E8sError)


LINE = LinePiece((0.0, 0.0), (1.0, 0.0))
SUBPATHS: dict[str, Callable[[], object]] = {
    "subpaths": lambda: LongSequence((SampledSubpath((0.0, 0.0), (LINE,), closed=False),)),
    "pieces": lambda: [SampledSubpath((0.0, 0.0), LongSequence((LINE,)), closed=False)],
}


@pytest.mark.parametrize("claimed", SUBPATHS)
def test_regression_subpaths_too_long_to_copy_raise_memory_error(claimed: str) -> None:
    """Raises MemoryError; both copies used to grow as read, with no way to refuse."""
    with pytest.raises(MemoryError):
        geo.sample_subpaths(cast("Sequence[ParsedSubpath]", SUBPATHS[claimed]()))


def _layout(
    glyphs: object = (("I", "f", 2.0, ("M0 0 L0 1",)),),
    placed: object = ((0, 0, 0.0),),
    origins: object = ((0.0, 0.0),),
) -> object:
    return LAY_OUT_STROKES(
        glyphs,
        placed,
        origins,
        (0.0, 0.0),
        0.0,
        height=2.0,
        letter_spacing=0.0,
        line_spacing=1.2,
    )


# The bindings are called with duck lists their stubs do not describe.
LAY_OUT_STROKES = cast("Callable[..., object]", geo.lay_out_strokes)
CHECK_FONT_STROKES = cast("Callable[..., object]", geo.check_font_strokes)
LINE_RECORD = LinePiece((0.0, 0.0), (1.0, 0.0))
ARGUMENT_LISTS: dict[str, Callable[[], object]] = {
    "svg_transform": lambda: geo.curve_length(
        cast(
            "CurveBase",
            DuckCurve(
                "svg",
                _subpath=Subpath((LINE_RECORD,)),
                transform=LongSequence(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))),
                closed=False,
            ),
        )
    ),
    "font_glyphs": lambda: CHECK_FONT_STROKES("demo", LongSequence((("I", ["M0 0 L0 6"]),))),
    "font_strokes": lambda: CHECK_FONT_STROKES("demo", [("I", LongSequence(("M0 0 L0 6",)))]),
    "layout_glyphs": lambda: _layout(glyphs=LongSequence((("I", "f", 2.0, ("M0 0 L0 1",)),))),
    "layout_strokes": lambda: _layout(glyphs=(("I", "f", 2.0, LongSequence(("M0 0 L0 1",))),)),
    "layout_placed": lambda: _layout(placed=LongSequence(((0, 0, 0.0),))),
    "layout_origins": lambda: _layout(origins=LongSequence(((0.0, 0.0),))),
}


@pytest.mark.parametrize("argument", ARGUMENT_LISTS)
def test_regression_argument_lists_too_long_to_copy_raise_memory_error(argument: str) -> None:
    """Raises MemoryError; pyo3's list extraction reserved the claimed length and panicked."""
    with pytest.raises(MemoryError) as raised:
        ARGUMENT_LISTS[argument]()
    assert not isinstance(raised.value, E8sError)


TEXT_ARGUMENTS: dict[str, Callable[[], object]] = {
    "font_glyphs": lambda: CHECK_FONT_STROKES("demo", "I"),
    "font_strokes": lambda: CHECK_FONT_STROKES("demo", [("I", "M0 0 L0 6")]),
    "layout_placed": lambda: _layout(placed="0"),
}


@pytest.mark.parametrize("argument", TEXT_ARGUMENTS)
def test_argument_lists_refuse_text_as_a_list(argument: str) -> None:
    """Refuses a str where a list belongs with TypeError, as the extraction before did."""
    with pytest.raises(TypeError, match="str"):
        TEXT_ARGUMENTS[argument]()


BREAK_CAP_DOUBLINGS = 23


def test_regression_a_join_past_the_break_cap_raises_geometry_error() -> None:
    """Refuses at once a join whose breaks would gather 25,165,829 arc lengths, over the cap.

    It reuses one ring at each of 23 levels; the count is exact for it. Before the cap, 22
    levels took 3.4 s and 240 MiB, and then the stations failed the polyline point cap.
    """
    ring = Polyline(points=((0, 0), (1, 0), (1, 1)), closed=True)
    root: Polyline | CompositeCurve = ring
    for _ in range(BREAK_CAP_DOUBLINGS):
        root = CompositeCurve.model_construct(parts=(root, root), closed=False)
    with pytest.raises(GeometryError) as raised:
        root.to_polyline(0.01)
    assert raised.value.context["what"] == "break arc lengths"
    assert raised.value.context["cap"] == geo.MAX_CURVE_BREAKS
