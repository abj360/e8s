"""
curves.py --- concrete curve models: exact lines and arcs, sampled splines, joins and trims

Arc angles use the math convention: degrees counter-clockwise from +x; a positive sweep
turns counter-clockwise. Facings (0° = audience) are a separate convention in core.units.

Contains:
    CurveModel: adds substring() and reversed() to every concrete curve
    CurveModel.batch_exact: reports whether a batch of arc lengths evaluates as each alone
    Segment: draws a straight line between two points
    Polyline: connects points with straight pieces, optionally closed
    ArcCurve: draws a circular arc; the sweep sign gives the direction
    CircleCurve: draws a full circle in either direction
    EllipseCurve: draws a rotated oval
    SplineCurve: passes a centripetal Catmull–Rom spline through points
    MAX_BEZIER_DEGREE: bounds the degree of one Bézier curve
    BezierCurve: draws a Bézier curve of any degree from control points
    SvgCurve: evaluates one SVG subpath under an affine transform
    SpiralCurve: draws an Archimedean spiral
    CompositeCurve: joins curves end to end
    BREAK_MERGE_TOL_M: sets how close to a trim end an inner break is merged away
    MAX_CURVE_DEPTH: bounds how deep joins and trims of curves nest
    TrimmedCurve: views a piece of another curve, reversed when s0 > s1
    AnyCurve: discriminates every curve model by its `kind`
    curve_from_construction(): rebuilds a curve from its JSON recipe
"""

import math
from functools import cached_property
from numbers import Real
from typing import Annotated, Any, ClassVar, Literal, cast, override

from pydantic import Field, TypeAdapter, field_validator, model_validator

from e8s._core.geo import BREAK_MERGE_TOL_M as BREAK_MERGE_TOL_M
from e8s._core.geo import KNOT_FLOOR as KNOT_FLOOR
from e8s._core.geo import MAX_BEZIER_DEGREE as MAX_BEZIER_DEGREE
from e8s._core.geo import MAX_CURVE_DEPTH as MAX_CURVE_DEPTH
from e8s._core.geo import SPIRAL_SAMPLES_PER_TURN as SPIRAL_SAMPLES_PER_TURN
from e8s._core.geo import SPLINE_SAMPLES_PER_SEGMENT as SPLINE_SAMPLES_PER_SEGMENT
from e8s._core.geo import SVG_SAMPLES_PER_PIECE as SVG_SAMPLES_PER_PIECE
from e8s.core.caps import MAX_TABLE, require_size
from e8s.core.errors import GeometryError
from e8s.core.types import Degrees, Meters, Point, PositiveFinite
from e8s.core.validation import validate_adapter
from e8s.geo.checks import require_finite_as, require_positive
from e8s.geo.curve_base import CurveBase
from e8s.geo.svg import Subpath, parse_path

# A closed composite's ends and trim bounds may differ by float error in arc-length tables.
CONTINUITY_TOL_M = 1e-6
TRANSFORM_ROWS = 3
IDENTITY_3X3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


class CurveModel(CurveBase):
    """Adds trimming and reversal, which build TrimmedCurve views of the curve.

    Attributes:
        BATCH_EXACT: Whether the class promises that points at many arc lengths at once equal
            each one evaluated alone. The core evaluates every kind element by element, but a
            class declares True only once a batch-versus-single test covers it.
    """

    BATCH_EXACT: ClassVar[bool] = False

    @property
    def batch_exact(self) -> bool:
        """Reports whether points at many arc lengths at once equal each one evaluated alone.

        >>> Segment(a=(0, 0), b=(1, 0)).batch_exact
        True
        """
        return self.BATCH_EXACT

    def substring(self, s0: Meters, s1: Meters) -> "TrimmedCurve":
        """Returns the piece between arc lengths s0 and s1, reversed when s0 > s1."""
        return TrimmedCurve(base=_as_any_curve(self), s0=s0, s1=s1)

    def reversed(self) -> "TrimmedCurve":
        """Returns the same curve travelled end to start."""
        return TrimmedCurve(base=_as_any_curve(self), s0=self.length(), s1=0.0)


class Segment(CurveModel):
    """Draws a straight line from `a` to `b`.

    Attributes:
        a: Start point.
        b: End point.
    """

    BATCH_EXACT: ClassVar[bool] = True
    kind: Literal["segment"] = "segment"
    a: Point
    b: Point
    closed: Literal[False] = False


class Polyline(CurveModel):
    """Connects points with straight pieces.

    Attributes:
        points: Vertices in order; a closed polyline does not repeat the first one.
        closed: Whether a final piece returns to the first vertex.
    """

    BATCH_EXACT: ClassVar[bool] = True
    kind: Literal["polyline"] = "polyline"
    points: tuple[Point, ...]

    @model_validator(mode="after")
    def _needs_two_points(self) -> "Polyline":
        if len(self.points) < 2:
            raise GeometryError(
                "a polyline needs at least 2 points",
                hint="pass two or more points",
                context={"points": len(self.points)},
            )
        return self


class ArcCurve(CurveModel):
    """Draws a circular arc.

    Attributes:
        center: Circle center.
        radius: Radius in meters, above 0.
        start_deg: Start angle, counter-clockwise from +x.
        sweep_deg: Signed sweep; positive turns counter-clockwise.
    """

    BATCH_EXACT: ClassVar[bool] = True
    kind: Literal["arc"] = "arc"
    center: Point
    radius: Meters
    start_deg: Degrees
    sweep_deg: Degrees
    closed: Literal[False] = False

    @model_validator(mode="after")
    def _non_degenerate(self) -> "ArcCurve":
        _require_positive("radius", self.radius)
        if self.sweep_deg == 0:
            raise GeometryError("arc sweep is zero", hint="give a non-zero sweep_deg")
        return self


class CircleCurve(CurveModel):
    """Draws a full circle, counter-clockwise unless `ccw` is False.

    Attributes:
        center: Circle center.
        radius: Radius in meters, above 0.
        start_deg: Angle of the start point, counter-clockwise from +x.
        ccw: Travel direction; mirroring a circle flips it.
    """

    BATCH_EXACT: ClassVar[bool] = True
    kind: Literal["circle"] = "circle"
    center: Point
    radius: Meters
    start_deg: Degrees = 0.0
    ccw: bool = True
    closed: Literal[True] = True

    @model_validator(mode="after")
    def _positive_radius(self) -> "CircleCurve":
        _require_positive("radius", self.radius)
        return self


class EllipseCurve(CurveModel):
    """Draws a counter-clockwise oval.

    Attributes:
        center: Ellipse center.
        rx: Semi-axis along the rotated x direction.
        ry: Semi-axis along the rotated y direction.
        rotation_deg: Counter-clockwise rotation of the axes.
    """

    BATCH_EXACT: ClassVar[bool] = False
    kind: Literal["ellipse"] = "ellipse"
    center: Point
    rx: Meters
    ry: Meters
    rotation_deg: Degrees = 0.0
    closed: Literal[True] = True

    @model_validator(mode="after")
    def _positive_axes(self) -> "EllipseCurve":
        _require_positive("rx", self.rx)
        _require_positive("ry", self.ry)
        return self


class SplineCurve(CurveModel):
    """Passes a centripetal Catmull–Rom spline through every point.

    Attributes:
        points: Points the curve passes through, in order.
        alpha: Knot exponent; 0.5 (centripetal) avoids cusps and self-loops.
        closed: Whether the spline loops back to the first point.
    """

    BATCH_EXACT: ClassVar[bool] = True
    kind: Literal["spline"] = "spline"
    points: tuple[Point, ...]
    alpha: float = 0.5

    @model_validator(mode="after")
    def _needs_two_points(self) -> "SplineCurve":
        if len(self.points) < 2:
            raise GeometryError("a spline needs at least 2 points", hint="pass two or more")
        return self


class BezierCurve(CurveModel):
    """Draws a Bézier curve of degree len(control) - 1.

    Attributes:
        control: Control points; the curve starts at the first and ends at the last.
    """

    BATCH_EXACT: ClassVar[bool] = False
    kind: Literal["bezier"] = "bezier"
    control: tuple[Point, ...]
    closed: Literal[False] = False

    @model_validator(mode="after")
    def _needs_two_points(self) -> "BezierCurve":
        if len(self.control) < 2:
            raise GeometryError("a Bézier curve needs 2+ control points", hint="add points")
        require_size(
            len(self.control) - 1, MAX_BEZIER_DEGREE, what="Bézier degree", error=GeometryError
        )
        return self


class SvgCurve(CurveModel):
    """Evaluates one SVG subpath, mapped onto the stage plane by an affine transform.

    Attributes:
        d: Path data for exactly one subpath, in absolute commands.
        transform: 3x3 affine matrix from SVG units to stage meters.
        closed: Whether the subpath ends with Z.
    """

    BATCH_EXACT: ClassVar[bool] = False
    kind: Literal["svg"] = "svg"
    d: str
    transform: tuple[tuple[float, float, float], ...] = IDENTITY_3X3

    @model_validator(mode="after")
    def _consistent(self) -> "SvgCurve":
        if len(self.transform) != TRANSFORM_ROWS:
            raise GeometryError(
                f"transform needs {TRANSFORM_ROWS} rows, got {len(self.transform)}",
                hint="pass a 3x3 affine matrix",
                context={"rows": len(self.transform)},
            )
        if self.closed != self._subpath.closed:
            raise GeometryError(
                f"closed={self.closed} contradicts the path, which "
                f"{'ends' if self._subpath.closed else 'does not end'} with Z",
                hint=f"pass closed={self._subpath.closed}",
                context={"closed": self.closed, "path_closed": self._subpath.closed},
            )
        return self

    @cached_property
    def _subpath(self) -> Subpath:
        subpaths = parse_path(self.d)
        if len(subpaths) != 1:
            raise GeometryError(
                "an SvgCurve holds exactly one subpath",
                hint="split the path with svg_outline",
                context={"subpaths": len(subpaths)},
            )
        return subpaths[0]


class SpiralCurve(CurveModel):
    """Draws an Archimedean spiral whose radius changes linearly with angle.

    Attributes:
        center: Spiral center.
        r0: Start radius.
        r1: End radius.
        turns: Number of counter-clockwise turns, above 0.
        start_deg: Start angle, counter-clockwise from +x.
    """

    BATCH_EXACT: ClassVar[bool] = True
    kind: Literal["spiral"] = "spiral"
    center: Point
    r0: Meters
    r1: Meters
    turns: PositiveFinite
    start_deg: Degrees = 0.0
    closed: Literal[False] = False

    @field_validator("turns", mode="before")
    @classmethod
    def _turns_are_finite(cls, value: Any) -> Any:  # Any: raw input before pydantic coerces it
        if isinstance(value, Real) and not isinstance(value, bool):
            _require_turns(value)
        return value

    @model_validator(mode="after")
    def _valid(self) -> "SpiralCurve":
        samples = int(SPIRAL_SAMPLES_PER_TURN * math.ceil(self.turns)) + 1
        require_size(samples, MAX_TABLE, what="spiral table samples", error=GeometryError)
        if min(self.r0, self.r1) < 0 or max(self.r0, self.r1) == 0:
            raise GeometryError("spiral radii must be >= 0 and not both 0", hint="fix r0/r1")
        return self


class CompositeCurve(CurveModel):
    """Joins curves end to end into one curve.

    Attributes:
        parts: Curves in travel order.
        closed: Whether the last part ends on the first part's start.
    """

    BATCH_EXACT: ClassVar[bool] = False
    kind: Literal["composite"] = "composite"
    parts: tuple["AnyCurve", ...]

    @property
    @override
    def batch_exact(self) -> bool:
        """Reports whether every part evaluates a batch of arc lengths as each alone."""
        return all(part.batch_exact for part in self.parts)

    @model_validator(mode="after")
    def _needs_parts(self) -> "CompositeCurve":
        if not self.parts:
            raise GeometryError("a composite curve needs parts", hint="pass one or more curves")
        for index in range(1, len(self.parts)):
            gap = math.dist(_end_of(self.parts[index - 1]), _start_of(self.parts[index]))
            if gap > CONTINUITY_TOL_M:
                raise GeometryError(
                    f"part {index} starts {gap} m from where part {index - 1} ends",
                    hint=f"parts must meet within {CONTINUITY_TOL_M} m: start each part where "
                    "the previous one ends",
                    context={"part": index, "gap": gap},
                )
        if self.closed:
            _require_meeting(
                _end_of(self.parts[-1]), _start_of(self.parts[0]), "last and first part"
            )
        # Measuring converts the join, so one nested past MAX_CURVE_DEPTH is refused while it is
        # built: Python could not even drop a chain of thousands of joins on a small stack.
        self.length()
        return self


def _start_of(curve: "CurveModel") -> Point:
    start = curve.point_at(0.0)
    return (float(start[0]), float(start[1]))


def _end_of(curve: "CurveModel") -> Point:
    end = curve.point_at(curve.length())
    return (float(end[0]), float(end[1]))


def _require_meeting(end: Point, start: Point, where: str) -> None:
    gap = math.dist(end, start)
    if gap > CONTINUITY_TOL_M:
        raise GeometryError(
            f"{where} do not meet: {gap} m apart",
            hint="start each part where the previous one ends, or drop closed=True",
            context={"gap_m": gap, "end": end, "start": start},
        )


class TrimmedCurve(CurveModel):
    """Views the piece of `base` between arc lengths s0 and s1, reversed when s0 > s1.

    Attributes:
        base: Curve being trimmed.
        s0: Arc length on `base` where this curve starts.
        s1: Arc length on `base` where this curve ends.
    """

    BATCH_EXACT: ClassVar[bool] = False
    kind: Literal["trimmed"] = "trimmed"
    base: "AnyCurve"
    s0: Meters
    s1: Meters
    closed: Literal[False] = False

    @property
    @override
    def batch_exact(self) -> bool:
        """Reports whether the trimmed curve evaluates a batch of arc lengths as each alone."""
        return self.base.batch_exact

    @model_validator(mode="after")
    def _inside_open_base(self) -> "TrimmedCurve":
        if self.base.closed:
            return self
        total = self.base.length()
        for name, value in (("s0", self.s0), ("s1", self.s1)):
            if not -CONTINUITY_TOL_M <= value <= total + CONTINUITY_TOL_M:
                raise GeometryError(
                    f"{name}={value} is outside the base curve [0, {total}]",
                    hint=f"give {name} between 0 and the base length",
                    context={name: value, "length": total},
                )
        return self


type AnyCurve = Annotated[
    Segment
    | Polyline
    | ArcCurve
    | CircleCurve
    | EllipseCurve
    | SplineCurve
    | BezierCurve
    | SvgCurve
    | SpiralCurve
    | CompositeCurve
    | TrimmedCurve,
    Field(discriminator="kind"),
]

CURVE_TYPES = (
    Segment,
    Polyline,
    ArcCurve,
    CircleCurve,
    EllipseCurve,
    SplineCurve,
    BezierCurve,
    SvgCurve,
    SpiralCurve,
    CompositeCurve,
    TrimmedCurve,
)

CompositeCurve.model_rebuild()
TrimmedCurve.model_rebuild()
CURVE_ADAPTER: TypeAdapter[AnyCurve] = TypeAdapter(AnyCurve)


def _as_any_curve(curve: CurveModel) -> AnyCurve:
    if not isinstance(curve, CURVE_TYPES):
        raise GeometryError(
            f"{type(curve).__name__} is not a known curve kind",
            hint=f"use one of {', '.join(t.__name__ for t in CURVE_TYPES)}",
            context={"kind": getattr(curve, "kind", None)},
        )
    return curve


# Any: recipes are JSON objects whose fields depend on the curve kind.
def curve_from_construction(recipe: dict[str, Any]) -> AnyCurve:
    """Rebuilds a curve from the recipe returned by `construction()`.

    >>> curve_from_construction(Segment(a=(0, 0), b=(1, 0)).construction()).length()
    1.0
    """
    return validate_adapter(CURVE_ADAPTER, recipe, name="Curve")


def _require_turns(value: Real) -> None:
    # cast: Real is not float to mypy; require_finite_as accepts any real number, even huge ints.
    require_finite_as(GeometryError, cast("float", value), name="turns", low=0.0, low_open=True)


def _require_positive(name: str, value: float) -> None:
    require_positive(name, value)
