"""
text_layout.py --- lays text out as stroke glyphs in stage meters, with a font fallback chain

Each character takes the first font in the chain that has it. Every glyph is scaled so its
font's cap height equals `height`; spacing is measured in ems of the first font. No shaping:
characters are laid out one by one in logical order. The core parses each glyph, checks the
piece caps and the layout extent, and maps every stroke; this module places the characters and
builds the models.

Contains:
    MAX_LAYOUT_CHARS: bounds the characters of one laid-out text
    MAX_LAYOUT_EXTENT_M: bounds how far from the origin a laid stroke may reach
    MAX_LAYOUT_PIECES: bounds the path pieces of all laid glyphs together
    MAX_LAYOUT_CURVE_PIECES: bounds the path pieces of all laid curved strokes together
    StrokeRecord: one mapped stroke as the core returns it
    layout_text(): lays multi-line text out as glyph strokes on the stage plane
"""

import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import assert_never

from e8s._core.geo import MAX_LAYOUT_CHARS as MAX_LAYOUT_CHARS
from e8s._core.geo import MAX_LAYOUT_CURVE_PIECES as MAX_LAYOUT_CURVE_PIECES
from e8s._core.geo import MAX_LAYOUT_EXTENT_M as MAX_LAYOUT_EXTENT_M
from e8s._core.geo import MAX_LAYOUT_PIECES as MAX_LAYOUT_PIECES
from e8s._core.geo import lay_out_strokes
from e8s.core.caps import MIN_LAYOUT_HEIGHT_M, require_size
from e8s.core.errors import FontError, GeometryError, GlyphError, SchemaError
from e8s.core.types import Degrees, Meters, Point
from e8s.geo.checks import pick, require_finite_as
from e8s.geo.curves import Polyline, SvgCurve
from e8s.geo.fonts import FontRegistry, bundled_fonts
from e8s.geo.models import (
    DEFAULT_LINE_SPACING,
    Font,
    FontGlyph,
    LaidGlyph,
    TextAlign,
    TextAnchor,
)

LINE_BREAKS = (("\r\n", "\n"), ("\r", "\n"))
ALIGN_SHARE: Mapping[str, float] = MappingProxyType({"left": 0.0, "center": 0.5, "right": 1.0})
type StrokeRecord = (
    tuple[int, tuple[Point, ...], bool]
    | tuple[int, int, tuple[tuple[float, float, float], ...], bool]
)

type GlyphKey = tuple[str, str]


@dataclass(frozen=True)
class _ChainFont:
    uri: str
    font: Font
    scale: float


@dataclass(frozen=True)
class _Placed:
    char: str
    source: _ChainFont
    glyph: FontGlyph
    x: Meters


def _check_numbers(
    height: Meters, at: Point, rotation: Degrees, letter_spacing: float, line_spacing: float
) -> None:
    require_finite_as(
        GeometryError, height, name="height", low=MIN_LAYOUT_HEIGHT_M, high=MAX_LAYOUT_EXTENT_M
    )
    require_finite_as(GeometryError, line_spacing, name="line_spacing", low=0.0, low_open=True)
    require_finite_as(GeometryError, letter_spacing, name="letter_spacing")
    require_finite_as(GeometryError, rotation, name="rotation")
    for name, value in (("at.x", at[0]), ("at.y", at[1])):
        require_finite_as(
            GeometryError, value, name=name, low=-MAX_LAYOUT_EXTENT_M, high=MAX_LAYOUT_EXTENT_M
        )


def _chain(fonts: Sequence[str], registry: FontRegistry, height: Meters) -> list[_ChainFont]:
    """Resolves every font in the chain, used or not, with its scale to the cap height.

    Args:
        fonts: Font names or URIs as the caller passed them.
        registry: Registry holding the fonts.
        height: Cap height in meters that every font is scaled to.

    Returns:
        chain: One entry per font, in chain order, with `scale = height / cap`.
    """
    if not fonts:
        raise SchemaError(
            "the font chain is empty",
            hint='name at least one font, such as fonts=["simplex"]',
            context={"fonts": []},
        )
    chain = []
    for ref in fonts:
        uri = registry.resolve(ref)
        font = registry.get(uri)
        cap = font.cap()
        if not cap > 0:
            raise FontError(
                f"font {font.name!r} has no positive cap height",
                hint="set cap_height in the font file",
                context={"font": uri, "cap_height": cap},
            )
        chain.append(_ChainFont(uri, font, height / cap))
    return chain


def _pick(char: str, chain: Sequence[_ChainFont], fonts: Sequence[str]) -> _ChainFont:
    """Returns the first chain font with a glyph for `char`, or raises a teaching GlyphError."""
    for entry in chain:
        if char in entry.font.glyphs:
            return entry
    codepoint = f"U+{ord(char):04X}"
    raise GlyphError(
        f"no font in the chain has a glyph for {char!r} ({codepoint})",
        hint=f"add a font covering {codepoint} to the chain, for example with register_font()",
        context={"char": char, "codepoint": codepoint, "fonts": list(fonts)},
    )


def _place_line(
    line: str, chain: Sequence[_ChainFont], fonts: Sequence[str], gap: Meters
) -> tuple[list[_Placed], Meters]:
    """Places each character of one line along a cursor that starts at 0.

    Args:
        line: Characters of the line, without line breaks.
        chain: Resolved fallback chain.
        fonts: Chain as the caller passed it, named in a GlyphError.
        gap: Extra space in meters between glyphs, none after the last.

    Returns:
        placed: Each glyph with its font and cursor x, and the line's advance width.
    """
    placed = []
    cursor = 0.0
    width = 0.0
    for char in line:
        source = _pick(char, chain, fonts)
        glyph = source.font.glyphs[char]
        placed.append(_Placed(char, source, glyph, cursor))
        width = cursor + glyph.advance * source.scale
        cursor = width + gap
    return placed, width


def _stroke(record: StrokeRecord, strokes: Sequence[str]) -> Polyline | SvgCurve:
    """Builds one mapped stroke: a Polyline when straight, else an SvgCurve of its path data."""
    match record:
        case (_, points, closed):
            return Polyline(points=points, closed=closed)
        case (_, index, transform, closed):
            return SvgCurve(d=strokes[index], transform=transform, closed=closed)
        case _:
            assert_never(record)


def _glyph_table(
    rows: Sequence[tuple[list[_Placed], Meters]],
) -> tuple[list[tuple[str, str, float, Sequence[str]]], list[tuple[int, int, float]]]:
    """Lists each distinct glyph once, in order of first use, and each placed character.

    Returns:
        table: Each distinct glyph's character, font URI, scale and strokes, then each placed
            character's glyph index, line and cursor x.
    """
    index_of: dict[GlyphKey, int] = {}
    glyphs: list[tuple[str, str, float, Sequence[str]]] = []
    placed: list[tuple[int, int, float]] = []
    for line, (items, _) in enumerate(rows):
        for item in items:
            key = (item.source.uri, item.char)
            if key not in index_of:
                index_of[key] = len(glyphs)
                glyphs.append((item.char, item.source.uri, item.source.scale, item.glyph.strokes))
            placed.append((index_of[key], line, item.x))
    return glyphs, placed


def _split_lines(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text)
    for old, new in LINE_BREAKS:
        normalized = normalized.replace(old, new)
    lines = normalized.split("\n")
    while len(lines) > 1 and not lines[-1]:
        lines.pop()
    return lines


def _anchor_shift(anchor: TextAnchor, height: Meters, last_baseline: Meters) -> Meters:
    shifts = {"baseline": 0.0, "top": -height, "middle": -(height + last_baseline) / 2}
    return pick("text anchor", anchor, shifts)


def layout_text(
    text: str,
    fonts: Sequence[str],
    height: Meters,
    at: Point,
    *,
    rotation: Degrees = 0.0,
    align: TextAlign = "left",
    anchor: TextAnchor = "baseline",
    letter_spacing: float = 0.0,
    line_spacing: float = DEFAULT_LINE_SPACING,
    font_registry: FontRegistry | None = None,
) -> tuple[LaidGlyph, ...]:
    r"""Lays multi-line text out as glyph strokes on the stage plane, in reading order.

    `MAX_LAYOUT_CHARS` bounds the raw input characters, checked before NFC normalization, which
    at most triples them. Then `\r\n` or `\r` count as one line break, and empty lines at the
    end of the text are dropped; interior empty lines stay as spacing. Each distinct glyph is
    parsed once; `MAX_LAYOUT_PIECES` bounds the path pieces of all laid glyphs together and
    `MAX_LAYOUT_CURVE_PIECES` those of curved strokes, both checked before any stroke is built.
    Every font in the chain is resolved, even one no character uses. No laid stroke may reach
    farther than `MAX_LAYOUT_EXTENT_M` from the origin on either axis, so every returned curve
    evaluates without overflow.

    Args:
        text: Characters to lay out; `\n` starts a new line.
        fonts: Fallback chain of font names or URIs; each character takes the first that has it.
        height: Cap height in meters, the same for every font in the chain.
        at: Layout point on the stage plane, placed by `align` and `anchor`.
        rotation: Degrees counter-clockwise about `at`; 0 reads left to right toward +x.
        align: Where each line's advance box sits on `at` horizontally.
        anchor: Whether the first baseline, the first cap line, or the midpoint between the
            first cap line and the last baseline sits on `at`.
        letter_spacing: Extra gap between glyphs, in ems of the first font.
        line_spacing: Baseline-to-baseline distance, in ems of the first font.
        font_registry: Registry holding the fonts; None means `bundled_fonts()`.

    Returns:
        glyphs: One laid glyph per character, lines top to bottom, characters in logical order.

    Examples:
        >>> from e8s.geo.text_layout import layout_text
        >>> glyphs = layout_text("HI", ["simplex"], 6.0, (0.0, 0.0))
        >>> [(glyph.char, len(glyph.strokes)) for glyph in glyphs]
        [('H', 3), ('I', 3)]
        >>> glyphs[1].strokes[0].points
        ((6.0, 6.0), (8.0, 6.0))
    """
    require_size(len(text), MAX_LAYOUT_CHARS, what="text characters")
    _check_numbers(height, at, rotation, letter_spacing, line_spacing)
    chain = _chain(fonts, bundled_fonts() if font_registry is None else font_registry, height)
    em = chain[0].scale * chain[0].font.units_per_em
    lines = _split_lines(text)
    pitch = line_spacing * em
    align_share = pick("text align", align, ALIGN_SHARE)
    lift = _anchor_shift(anchor, height, -(len(lines) - 1) * pitch)
    rows = [_place_line(line, chain, fonts, letter_spacing * em) for line in lines]
    origins = [
        (-align_share * width, lift - index * pitch) for index, (_, width) in enumerate(rows)
    ]
    glyphs, placed = _glyph_table(rows)
    laid = lay_out_strokes(
        glyphs,
        placed,
        origins,
        (float(at[0]), float(at[1])),
        float(rotation),
        height=float(height),
        letter_spacing=float(letter_spacing),
        line_spacing=float(line_spacing),
    )
    return tuple(
        LaidGlyph(
            char=glyphs[index][0],
            font=glyphs[index][1],
            line=line,
            strokes=tuple(_stroke(record, glyphs[index][3]) for record in records),
        )
        for (index, line, _), records in zip(placed, laid, strict=True)
    )
