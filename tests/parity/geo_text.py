#!/usr/bin/env python3

"""
geo_text.py --- parity cases for SVG path data, stroke fonts and text layout

The SVG corpus is generated with `random.Random(SEED)` from the alphabets of
tests/fuzz/test_fuzz_svg.py: loose token soup that mostly fails, and well-formed paths of every
command written in varied notations. Both sides parse the same strings.

An arc whose radii exactly reach its endpoint, or were scaled up to reach it, has its center
on the chord midpoint by a rule v0.4.0 lacks: v0.4.0 took the general formula, whose rounding
residue moved the center by up to about 1.2e-7 of the radius. In the corpus such an arc is
recognized from its own fields (radii, rotation and endpoints, identical on both sides) and
gates only those fields and its count; `svg_arcs_that_fit_their_chord` records its center and
angles as an intended difference.

Contains:
    corpus(): builds the seeded SVG path data corpus
    svg_pieces_on_the_fuzz_corpus(): parses the corpus into piece kinds, points and errors
    svg_arcs_that_fit_their_chord(): records the center and angles of arcs that fit exactly
    text_with_lone_surrogates(): records the errors of text holding a lone surrogate
    svg_piece_parameter_types(): records what evaluate does with parameters of each type
    svg_pieces_of_other_classes(): records what sampling does with pieces parse_path never makes
    svg_parse_timed(): parses every stroke of every bundled font, timed
    text_outline_for_every_bundled_font(): lays out every glyph of every bundled font
    text_layout_timed(): lays out lines of curved and straight text, timed
    font_errors(): loads malformed fonts and records each error
    font_stroke_overflow_warnings(): records what an overflowing stroke raises, warnings as errors
    font_loads_timed(): loads every bundled font from its bytes, timed
    TEXT_CASES: the cases above
"""

import importlib
import json
import math
import random
import warnings
from collections.abc import Callable, Mapping
from decimal import Decimal
from functools import partial
from types import ModuleType
from typing import Any

import numpy as np
from pydantic import JsonValue

from tests.parity.cases import Case, Output

SEED = 20261129
SOUP_PATHS = 2_500
WELL_FORMED_PATHS = 1_500
MAX_TOKENS = 40
MAX_SEGMENTS = 12
EVALUATE_AT = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
FIT_MARGIN = 1e-9
MODERATE_M = 1e4
CONTROLS = ("control", "c1", "c2")
COMMANDS = "MmLlHhVvCcSsQqTtAaZz"
JUNK = "xX#%;()[]{}<>é٣ \t\n"
EXPONENTS = ("", "e2", "E-3", "e+1", "e400", "e-400", "e300", "e154", "e80", "e100", "e")
FLAGS = ("0", "1", "2", "01", "10", "11", "00", "011", "01.5", "0.5", "1e1")
SEPARATORS = ("", " ", ",", " , ", "  ", "\n")
GAPS = (" ", ",", " , ", "\n", "\t")
ARITY = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7, "Z": 0}
FIT_PATHS = (
    "M 0 0 A 6.1 3 1 0 0 2 -12",
    "M 0 0 M 0 0 A 0.4 -2E-1 1 0 0 2 -12",
    "M0 0 A1 1 0 0 1 2 0",
    "M0 0 A0.5 0.5 0 1 0 2 0",
    "M3 4 A2 1 30 0 1 -1 -2",
    "M0 0 A1.0000000000000002 1 0 0 1 2 0",
    "M0 0 A0.9999999999999999 1 0 1 1 2 0",
    "M1.5 -2.25 a0.75 0.75 0 0 0 1.5 0",
)
LAYOUT_ROW = 40
LINE_BREAKS = "\r\n"
LAYOUT_HEIGHT_M = 1.3
LAYOUT_AT = (2.0, -1.5)
LAYOUT_ROTATION_DEG = 17.0
TIMED_TEXT = "Equipe 2026! GO TEAM, the quick brown fox jumps over the lazy dog."
TIMED_LINES = 3
TIMED_FONTS = ("relief-singleline", "hershey-script", "simplex")


def _plain(value: object) -> JsonValue:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, float):
        return repr(value)
    if value is None or isinstance(value, bool | int | str):
        return value
    return repr(value)


def describe(error: Exception) -> JsonValue:
    """Records an error: an e8s error's every field, else its class name."""
    to_dict = getattr(error, "to_dict", None)
    if callable(to_dict):
        return {"error": _plain(to_dict())}
    return {"raised": type(error).__name__}


def _number(rng: random.Random) -> str:
    sign = rng.choice(("", "-", "+"))
    shape = rng.randrange(3)
    whole = str(rng.randrange(10_000))
    fraction = str(rng.randrange(10_000))
    body = (f"{whole}.{fraction}", f".{fraction}", f"{whole[:3]}.")[shape]
    if rng.random() < 0.5:
        body = whole
    return sign + body + rng.choice(EXPONENTS)


def _soup_token(rng: random.Random) -> str:
    kind = rng.randrange(6)
    if kind == 0:
        return rng.choice(COMMANDS)
    if kind == 1:
        return _number(rng)
    if kind == 2:
        return _number(rng) + "." + str(rng.randrange(1_000))
    if kind == 3:
        return rng.choice(FLAGS)
    if kind == 4:
        return "".join(rng.choice(JUNK) for _ in range(rng.randint(1, 3)))
    arguments = [
        _number(rng) if rng.random() < 0.5 else rng.choice(FLAGS) for _ in range(rng.randint(0, 9))
    ]
    return rng.choice("Aa") + " ".join(arguments)


def _coordinate(rng: random.Random) -> str:
    kind = rng.randrange(3)
    if kind == 0:
        return str(rng.randint(-50, 50))
    if kind == 1:
        return f"{rng.choice(('', '-'))}{rng.randint(0, 99)}.{rng.randint(0, 999)}"
    return rng.choice(("1e1", "-2E-1", "3e+0", ".5e1", "+4"))


def _well_formed(rng: random.Random) -> str:
    parts = [rng.choice("Mm"), "0", "0"]
    for _ in range(rng.randint(0, MAX_SEGMENTS)):
        letter = rng.choice("MLHVCSQTAZmlhvcsqtaz")
        parts.append(letter)
        for repeat in range(rng.randint(1, 3) if ARITY[letter.upper()] else 1):
            for slot in range(ARITY[letter.upper()]):
                is_flag = letter in "Aa" and slot in (3, 4)
                parts.append(rng.choice("01") if is_flag else _coordinate(rng))
            if repeat and rng.random() < 0.3:
                break
    return "".join(part + rng.choice(GAPS) for part in parts)


def corpus() -> list[str]:
    """Builds the seeded SVG path data corpus: token soup, then well-formed paths.

    Returns:
        paths: SOUP_PATHS soup strings and WELL_FORMED_PATHS well-formed ones, in a fixed order.
    """
    rng = random.Random(SEED)
    soup = [
        "".join(
            _soup_token(rng) + rng.choice(SEPARATORS) for _ in range(rng.randint(0, MAX_TOKENS))
        )
        for _ in range(SOUP_PATHS)
    ]
    return soup + [_well_formed(rng) for _ in range(WELL_FORMED_PATHS)]


# Any: pieces are the dataclasses of the e8s module under test.
def fits_its_chord(piece: Any) -> bool:
    """Tells whether an arc's radii reach its endpoint to within FIT_MARGIN, from its fields."""
    phi = math.radians(piece.phi_deg)
    dx = (piece.start[0] - piece.end[0]) / 2
    dy = (piece.start[1] - piece.end[1]) / 2
    x1 = math.cos(phi) * dx + math.sin(phi) * dy
    y1 = -math.sin(phi) * dx + math.cos(phi) * dy
    scale = (x1 / piece.rx) ** 2 + (y1 / piece.ry) ** 2
    return bool(abs(scale - 1.0) <= FIT_MARGIN)


def _is_moderate(values: list[float]) -> bool:
    return all(abs(value) <= MODERATE_M for value in values)


def _piece_values(piece: Any, outputs: Mapping[str, list[float]]) -> int:
    """Adds a piece's fields to `outputs`, returning 1 for an arc that fits its chord.

    Parsed coordinates and radii go to `val:` (up to 4 ulp); centers, angles and sampled
    points go to `pos:` and `deg:` only for a piece within MODERATE_M of the origin, where the
    1e-9 m gate is wider than a last-bit difference of sin, cos or pow.
    """
    fields = [piece.start, piece.end]
    fields.extend(getattr(piece, name) for name in CONTROLS if hasattr(piece, name))
    raw = [value for point in fields for value in point]
    is_arc = hasattr(piece, "center")
    if is_arc:
        raw.extend((piece.rx, piece.ry, piece.phi_deg))
    outputs["exact"].extend(raw)
    if is_arc and fits_its_chord(piece):
        return 1
    if not _is_moderate(raw) or (is_arc and not _is_moderate(list(piece.center))):
        return 0
    if is_arc:
        outputs["positions"].extend(piece.center)
        outputs["angles"].extend((piece.theta1_deg, piece.dtheta_deg))
    outputs["positions"].extend(piece.evaluate(EVALUATE_AT).ravel().tolist())
    return 0


def svg_pieces_on_the_fuzz_corpus(e8s: ModuleType) -> Mapping[str, Output]:
    """Parses the corpus into piece kinds, closed flags, points, angles and errors.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per path the subpath shapes or the error; parsed fields as `val:`; centers,
            angles and sampled points of moderate pieces as `pos:` and `deg:`; and the count of
            arcs that fit their chord.
    """
    shapes: list[JsonValue] = []
    outputs: dict[str, list[float]] = {"exact": [], "positions": [], "angles": []}
    fitting = 0
    for d in corpus():
        try:
            subpaths = e8s.parse_path(d)
        except Exception as error:
            shapes.append(describe(error))
            continue
        shape: list[JsonValue] = []
        for subpath in subpaths:
            outputs["exact"].extend(subpath.start)
            kinds: list[JsonValue] = [type(piece).__name__ for piece in subpath.pieces]
            shape.append({"kinds": kinds, "closed": subpath.closed})
            for piece in subpath.pieces:
                fitting += _piece_values(piece, outputs)
        shapes.append(shape)
    return {
        "shapes": shapes,
        "fitting_arcs": fitting,
        "val:fields": np.asarray(outputs["exact"], dtype=np.float64),
        "pos:points": np.asarray(outputs["positions"], dtype=np.float64),
        "deg:angles": np.asarray(outputs["angles"], dtype=np.float64),
    }


def svg_arcs_that_fit_their_chord(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the center and angles of arcs whose radii reach, or were scaled to, the endpoint.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per path, each arc's center, start angle and sweep as float reprs.
    """
    records: list[JsonValue] = []
    for d in FIT_PATHS:
        for subpath in e8s.parse_path(d):
            for piece in subpath.pieces:
                values = (*piece.center, piece.theta1_deg, piece.dtheta_deg)
                records.append([repr(float(value)) for value in values])
    return {"arcs": records}


SURROGATE_CALLS = (
    ("parse_path", ("M0 0 L\ud800 1 L2 2",)),
    ("parse_path", ("M0 0 A1 1 0 \udc00 1 2 2",)),
    ("glyph_strokes", ("\ud800", "simplex")),
    ("glyph_strokes", ("A", "\udc00x")),
)


def text_with_lone_surrogates(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the errors of path data and simplex lookups holding a lone surrogate.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Each error record written with `ascii`, so a surrogate stays readable.
    """
    records: list[JsonValue] = []
    for name, arguments in SURROGATE_CALLS:
        try:
            getattr(e8s, name)(*arguments)
        except Exception as error:
            records.append(ascii(describe(error)))
        else:
            records.append("ok")
    return {"errors": records}


# Any: the parameters are deliberately of many types, and the pieces the module's own classes.
PARAMETER_INPUTS: tuple[tuple[str, Any], ...] = (
    ("int64", np.array([0, 1])),
    ("float32", np.array([0.0, 0.5], dtype=np.float32)),
    ("bool", np.array([True, False])),
    ("empty", np.array([])),
    ("list", [0.0, 0.5]),
    ("tuple", (0.0, 0.5)),
    ("int_list", [0, 1]),
    ("zero_d", np.array(0.5)),
    ("two_d", np.array([[0.0, 0.5]])),
    ("scalar", 0.5),
    ("str_list", ["0", "1"]),
    ("str_array", np.array(["0", "1"])),
    ("none_list", [None, 1.0]),
    ("complex_array", np.array([0j, 1 + 0j])),
    ("complex_list", [0j, 1 + 0j]),
    ("decimal_list", [Decimal(0), Decimal(1)]),
    ("object_floats", np.array([0.0, 1.0], dtype=object)),
    ("float16", np.array([0, 1], dtype=np.float16)),
    ("uint8", np.array([0, 1], dtype=np.uint8)),
)
PIECE_FIELDS: tuple[tuple[str, tuple[Any, ...]], ...] = (
    ("LinePiece", ((0.0, 0.0), (2.0, 1.0))),
    ("QuadPiece", ((0.0, 0.0), (1.0, 2.0), (2.0, 0.0))),
    ("CubicPiece", ((0.0, 0.0), (1.0, 2.0), (2.0, -1.0), (3.0, 0.0))),
    ("ArcPiece", ((1.0, 0.0), (-1.0, 0.0), (0.0, 0.0), 1.0, 1.0, 0.0, 0.0, 180.0)),
)


def svg_piece_parameter_types(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what each piece kind's evaluate does with parameters of each type and shape.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per kind and input, the result's shape and dtype, or the error's class.
    """
    records: list[JsonValue] = []
    for kind, fields in PIECE_FIELDS:
        piece = getattr(e8s, kind)(*fields)
        for name, u in PARAMETER_INPUTS:
            try:
                points = np.asarray(piece.evaluate(u))
            except Exception as error:
                records.append([kind, name, type(error).__name__])
            else:
                records.append([kind, name, list(points.shape), str(points.dtype)])
    return {"evaluate": records}


class _DuckPiece:
    """A piece by its fields and evaluate method alone."""

    start = (0.0, 0.0)
    end = (1.0, 0.0)

    def evaluate(self, u: np.ndarray) -> np.ndarray:
        """Returns points along the x axis at parameters 0..1."""
        return np.stack([u, np.zeros_like(u)], axis=1)


# Any: the piece and the module are the e8s module's own objects.
def _sampled(strokes: ModuleType, subpath: Any) -> object:
    return strokes.sample_subpaths([subpath])[0]


def _evaluated(piece: Any) -> object:
    return piece.evaluate(np.array([0.0, 1.0]))


def svg_pieces_of_other_classes(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what sampling and evaluating do with a duck-typed piece and a piece subclass.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per piece, the sampled shape or the error's class and context, and the same
            for the subclass's own evaluate.
    """
    strokes = importlib.import_module("e8s.geo.font_strokes")
    named = type("NamedLine", (e8s.LinePiece,), {})
    records: list[JsonValue] = []
    for piece in (_DuckPiece(), named((0.0, 0.0), (1.0, 0.0))):
        subpath = e8s.Subpath((0.0, 0.0), (piece,), closed=False)
        calls = (partial(_sampled, strokes, subpath), partial(_evaluated, piece))
        for call in calls:
            try:
                records.append(list(np.asarray(call()).shape))
            except Exception as error:
                records.append(describe(error))
    return {"pieces": records}


def _bundled_strokes(e8s: ModuleType) -> list[str]:
    registry = e8s.bundled_fonts()
    return [
        d
        for uri in sorted(registry.fonts)
        for glyph in registry.get(uri).glyphs.values()
        for d in glyph.strokes
    ]


def svg_parse_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Parses every stroke of every bundled font, as a font load and a layout do.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The piece count of each stroke, and each subpath's start as `val:`.
    """
    counts: list[int] = []
    starts: list[float] = []
    for d in _bundled_strokes(e8s):
        subpaths = e8s.parse_path(d)
        counts.append(sum(len(subpath.pieces) for subpath in subpaths))
        starts.extend(value for subpath in subpaths for value in subpath.start)
    return {
        "pieces": np.asarray(counts, dtype=np.int64),
        "val:starts": np.asarray(starts, dtype=np.float64),
    }


# Any: laid glyphs are models of the e8s module under test.
def _laid(glyphs: Any) -> tuple[list[JsonValue], list[float]]:
    shapes: list[JsonValue] = []
    positions: list[float] = []
    for glyph in glyphs:
        strokes: list[JsonValue] = []
        for stroke in glyph.strokes:
            if stroke.kind == "svg":
                strokes.append({"svg": stroke.d, "closed": stroke.closed})
                positions.extend(value for row in stroke.transform for value in row)
            else:
                strokes.append({"points": len(stroke.points), "closed": stroke.closed})
                positions.extend(value for point in stroke.points for value in point)
        shapes.append({"char": glyph.char, "font": glyph.font, "line": glyph.line, "s": strokes})
    return shapes, positions


def _rows(chars: list[str]) -> str:
    return "\n".join("".join(chars[i : i + LAYOUT_ROW]) for i in range(0, len(chars), LAYOUT_ROW))


def text_outline_for_every_bundled_font(e8s: ModuleType) -> Mapping[str, Output]:
    """Lays out every glyph of every bundled font, rotated, centered and anchored mid-text.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per font the laid glyphs and stroke shapes, with every vertex and curve matrix
            entry as `pos:`, and text_outline's stroke count.
    """
    registry = e8s.bundled_fonts()
    outputs: dict[str, Output] = {}
    for name in sorted(e8s.BUNDLED_FONTS):
        font = registry.get(registry.resolve(name))
        text = _rows(sorted(char for char in font.glyphs if char not in LINE_BREAKS))
        glyphs = e8s.layout_text(
            text,
            [name, "simplex"],
            LAYOUT_HEIGHT_M,
            LAYOUT_AT,
            rotation=LAYOUT_ROTATION_DEG,
            align="center",
            anchor="middle",
            letter_spacing=0.1,
        )
        shapes, positions = _laid(glyphs)
        outputs[f"{name}:glyphs"] = shapes
        outputs[f"pos:{name}"] = np.asarray(positions, dtype=np.float64)
        outlined = e8s.text_outline(text, name, LAYOUT_HEIGHT_M, LAYOUT_AT)
        outputs[f"{name}:outline_strokes"] = len(outlined)
    return outputs


def text_layout_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Lays out three lines of text in a curved, a script and a straight font.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The laid glyph shapes, with every vertex and curve matrix entry as `pos:`.
    """
    text = "\n".join([TIMED_TEXT] * TIMED_LINES)
    outputs: dict[str, Output] = {}
    for name in TIMED_FONTS:
        glyphs = e8s.layout_text(text, [name, "hershey-roman"], 2.0, (0.0, 10.0), rotation=-8.0)
        shapes, positions = _laid(glyphs)
        outputs[f"{name}:glyphs"] = shapes
        outputs[f"pos:{name}"] = np.asarray(positions, dtype=np.float64)
    return outputs


def _font(glyphs: Mapping[str, object], **changes: object) -> bytes:
    document = {
        "format": "showpy.font.v1",
        "name": "broken",
        "family": "Broken",
        "license": "MIT",
        "source": "parity",
        "units_per_em": 10,
        "cap_height": 10,
        "ascender": 10,
        "descender": 0,
        "glyphs": glyphs,
        **changes,
    }
    return json.dumps(document).encode()


def _zigzag(pieces: int) -> str:
    return "M0 0 " + " ".join(f"L{i % 2} {i + 1}" for i in range(pieces))


BROKEN_GLYPHS: tuple[Mapping[str, object], ...] = (
    {"I": {"advance": 4, "strokes": ["M2 0 L2 10"]}},
    {"H": {"advance": 4, "strokes": ["M0 0 C1 3 3 7 0 10", "M0 5 Q2 4 4 5 A2 1 20 0 1 4 9"]}},
    {"I": {"advance": 4, "strokes": ["L2 0 2 10"]}},
    {"I": {"advance": 4, "strokes": ["M2 0 L2 10 M3 0 L3 1"]}},
    {"I": {"advance": 4, "strokes": ["M2 0 L2 0"]}},
    {"I": {"advance": 4, "strokes": ["M2 0"]}},
    {"I": {"advance": 4, "strokes": ["M2 0 L1e308 0 L-1e308 0"]}},
    {"é": {"advance": 4, "strokes": ["M2 0 Lx"]}},
    {"́": {"advance": 4, "strokes": ["M0 0 L1 1 M2 2 L3 3"]}},
    {"I": {"advance": 4, "strokes": [_zigzag(385)]}},
    {"I": {"advance": 4, "strokes": [_zigzag(384), _zigzag(129)]}},
    {"I": {"advance": 4, "strokes": ["M0 0 A1e80 1e80 0 0 1 1 1"]}},
    {"I": {"advance": 4, "strokes": ["M0 0 A1 1 0 2 1 1 1"]}},
    {"I": {"advance": 4, "strokes": ["M0 0 Q1 1 2 0 T4 0 Z"]}, "J": {"advance": 4, "strokes": []}},
)


def font_errors(e8s: ModuleType) -> Mapping[str, Output]:
    """Loads fonts with broken strokes and records each error, or the cap height loaded.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per font, its error record or its glyph count; the cap heights of the fonts
            that load, measured from their sampled H glyph.
    """
    records: list[JsonValue] = []
    caps: list[float] = []
    for glyphs in BROKEN_GLYPHS:
        try:
            font = e8s.load_font(_font(glyphs, cap_height=None))
        except Exception as error:
            records.append(describe(error))
        else:
            records.append({"glyphs": len(font.glyphs)})
            caps.append(font.cap())
    return {"fonts": records, "val:caps": np.asarray(caps, dtype=np.float64)}


def font_stroke_overflow_warnings(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what loading a font whose stroke overflows while sampled raises, warnings as errors.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The class of what load_font raised.
    """
    glyphs = {"I": {"advance": 4, "strokes": ["M2 0 L1e308 0 L-1e308 0"]}}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            e8s.load_font(_font(glyphs))
        except Exception as error:
            return {"raised": type(error).__name__}
    return {"raised": "nothing"}


def font_loads_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Loads every bundled font from its bytes, checking every stroke.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Each font's glyph count and cap height.
    """
    registry = e8s.bundled_fonts()
    loaded: list[JsonValue] = []
    caps: list[float] = []
    for name in sorted(e8s.BUNDLED_FONTS):
        font = e8s.load_font(registry.source(registry.resolve(name)))
        loaded.append([name, len(font.glyphs)])
        caps.append(font.cap())
    return {"fonts": loaded, "val:caps": np.asarray(caps, dtype=np.float64)}


def _case(run: Callable[[ModuleType], Mapping[str, Output]], *, timed: bool = False) -> Case:
    return Case(area="geo", name=run.__name__, run=run, timed=timed)


TEXT_CASES = (
    _case(svg_pieces_on_the_fuzz_corpus),
    _case(svg_arcs_that_fit_their_chord),
    _case(text_with_lone_surrogates),
    _case(svg_piece_parameter_types),
    _case(svg_pieces_of_other_classes),
    _case(svg_parse_timed, timed=True),
    _case(text_outline_for_every_bundled_font),
    _case(text_layout_timed, timed=True),
    _case(font_errors),
    _case(font_stroke_overflow_warnings),
    _case(font_loads_timed, timed=True),
)
