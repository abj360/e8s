"""
svg.py --- holds SVG path pieces and parses path data into them in the core

Contains:
    LinePiece: evaluates a straight piece
    QuadPiece: evaluates a quadratic Bézier piece
    CubicPiece: evaluates a cubic Bézier piece
    ArcPiece: evaluates an elliptical arc piece in center parameterization
    Subpath: holds the pieces of one M…(Z) run and writes them back as absolute path data
    PieceRecord: one piece as the core parser returns it, its kind code first
    parse_path(): parses path data into subpaths, supporting M L H V C S Q T A Z
"""

from dataclasses import dataclass, field
from typing import assert_never

import numpy as np
import numpy.typing as npt

from e8s._core.geo import ARC_FIT_TOL as ARC_FIT_TOL
from e8s._core.geo import svg_piece_points, svg_subpaths
from e8s.core.types import Point, Points

type FloatArray = npt.NDArray[np.float64]
type PieceRecord = (
    tuple[int, Point, Point]
    | tuple[int, Point, Point, Point]
    | tuple[int, Point, Point, Point, Point]
    | tuple[int, Point, Point, Point, float, float, float, float, float]
)


@dataclass(frozen=True)
class LinePiece:
    """Evaluates a straight piece.

    Attributes:
        start: First point.
        end: Last point.
    """

    start: Point
    end: Point

    def evaluate(self, u: npt.ArrayLike) -> Points:
        """Returns points at parameters 0..1."""
        return svg_piece_points(self, u)

    def to_d(self) -> str:
        """Returns the piece as an absolute L command."""
        return f"L{_fmt(self.end)}"


@dataclass(frozen=True)
class QuadPiece:
    """Evaluates a quadratic Bézier piece.

    Attributes:
        start: First point.
        control: Control point.
        end: Last point.
    """

    start: Point
    control: Point
    end: Point

    def evaluate(self, u: npt.ArrayLike) -> Points:
        """Returns points at parameters 0..1."""
        return svg_piece_points(self, u)

    def to_d(self) -> str:
        """Returns the piece as an absolute Q command."""
        return f"Q{_fmt(self.control)} {_fmt(self.end)}"


@dataclass(frozen=True)
class CubicPiece:
    """Evaluates a cubic Bézier piece.

    Attributes:
        start: First point.
        c1: First control point.
        c2: Second control point.
        end: Last point.
    """

    start: Point
    c1: Point
    c2: Point
    end: Point

    def evaluate(self, u: npt.ArrayLike) -> Points:
        """Returns points at parameters 0..1."""
        return svg_piece_points(self, u)

    def to_d(self) -> str:
        """Returns the piece as an absolute C command."""
        return f"C{_fmt(self.c1)} {_fmt(self.c2)} {_fmt(self.end)}"


@dataclass(frozen=True)
class ArcPiece:
    """Evaluates an elliptical arc in center parameterization (SVG spec F.6.5).

    Attributes:
        start: First point.
        end: Last point.
        center: Ellipse center.
        rx: Radius along the rotated x axis.
        ry: Radius along the rotated y axis.
        phi_deg: Rotation of the ellipse axes.
        theta1_deg: Start angle on the unit ellipse.
        dtheta_deg: Signed sweep on the unit ellipse.
    """

    start: Point
    end: Point
    center: Point
    rx: float
    ry: float
    phi_deg: float
    theta1_deg: float
    dtheta_deg: float

    def evaluate(self, u: npt.ArrayLike) -> Points:
        """Returns points at parameters 0..1."""
        return svg_piece_points(self, u)

    def to_d(self) -> str:
        """Returns the piece as an absolute A command."""
        large = int(abs(self.dtheta_deg) > 180)
        sweep = int(self.dtheta_deg > 0)
        return f"A{self.rx!r} {self.ry!r} {self.phi_deg!r} {large} {sweep} {_fmt(self.end)}"


type Piece = LinePiece | QuadPiece | CubicPiece | ArcPiece


@dataclass(frozen=True)
class Subpath:
    """Holds the pieces of one subpath.

    Attributes:
        start: Point of the opening M command.
        pieces: Drawn pieces in order.
        closed: Whether the subpath ended with Z.
    """

    start: Point
    pieces: tuple[Piece, ...]
    closed: bool = field(kw_only=True)

    def to_d(self) -> str:
        """Returns the subpath as absolute path data."""
        body = " ".join(piece.to_d() for piece in self.pieces)
        return f"M{_fmt(self.start)} {body}{' Z' if self.closed else ''}"


def _fmt(p: Point) -> str:
    return f"{p[0]!r} {p[1]!r}"


def _piece(record: PieceRecord) -> Piece:
    match record:
        case (_, start, end):
            return LinePiece(start, end)
        case (_, start, control, end):
            return QuadPiece(start, control, end)
        case (_, start, c1, c2, end):
            return CubicPiece(start, c1, c2, end)
        case (_, start, end, center, rx, ry, phi_deg, theta1_deg, dtheta_deg):
            return ArcPiece(start, end, center, rx, ry, phi_deg, theta1_deg, dtheta_deg)
        case _:
            assert_never(record)


def parse_path(d: str) -> list[Subpath]:
    """Parses SVG path data into subpaths of evaluable pieces.

    >>> [len(s.pieces) for s in parse_path("M0 0 L1 0 L1 1 Z")]
    [3]
    """
    return [
        Subpath(start, tuple(_piece(record) for record in pieces), closed=closed)
        for start, pieces, closed in svg_subpaths(d)
    ]
