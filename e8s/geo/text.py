"""
text.py --- a built-in single-stroke font so letters can be spelled with spots

Glyphs sit on a 4 x 6 grid (x right, y up, baseline at 0). Strokes are polylines, which
space evenly along their length, unlike filled outline fonts.

Contains:
    Stroke: one stroke as grid points
    Glyph: the strokes of one character
    GLYPH_WIDTH, GLYPH_HEIGHT: the glyph grid
    ADVANCE: the distance from one glyph's left edge to the next one's
    SIMPLEX: maps each simplex character to its glyph, read-only
    FONTS: maps font names to glyph tables, read-only
    glyph_strokes(): returns the strokes of one character on the unit grid
"""

from e8s._core.geo import ADVANCE as ADVANCE
from e8s._core.geo import FONTS as FONTS
from e8s._core.geo import GLYPH_HEIGHT as GLYPH_HEIGHT
from e8s._core.geo import GLYPH_WIDTH as GLYPH_WIDTH
from e8s._core.geo import SIMPLEX as SIMPLEX
from e8s._core.geo import glyph_strokes as glyph_strokes

type Stroke = tuple[tuple[float, float], ...]
type Glyph = tuple[Stroke, ...]
