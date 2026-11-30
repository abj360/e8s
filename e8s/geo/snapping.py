"""
snapping.py --- snaps points to a grid, lines them up and evens them out

Re-exported by `e8s.geo.transforms`; the same input kinds apply. A `Set` and snapping to
sheet guide lines, which needs a `Sheet`, live in `e8s.choreo.set_snapping`. The snapping,
aligning and spacing of the points come from the compiled core.

Contains:
    Axis: names a stage-plane axis
    snap(): snaps points to a grid and reports what moved
    align(): lines points up on one coordinate
    distribute(): evens points out along an axis, keeping their order
    grid_snapper(): builds the point map that snaps to a grid, and a reader of what moved
    align_map(): builds the point map that sets one coordinate
    distribute_map(): builds the point map that evens points out along an axis
    snap_to_grid(), align_points(), distribute_points(), SNAP_EPS, MOVE_TOL: the core's point
        maps and tolerances, used above
"""

from collections.abc import Callable
from typing import Literal

from e8s._core.geo import MOVE_TOL as MOVE_TOL
from e8s._core.geo import SNAP_EPS as SNAP_EPS
from e8s._core.geo import align_points as align_points
from e8s._core.geo import distribute_points as distribute_points
from e8s._core.geo import snap_to_grid as snap_to_grid
from e8s.core.errors import GeometryError
from e8s.core.types import Meters, Points
from e8s.geo.checks import pick
from e8s.geo.curves import CurveModel
from e8s.geo.models import SnapReport
from e8s.geo.transform_base import PointMap, apply_pointwise

type Axis = Literal["x", "y"]

AXIS_INDEX = {"x": 0, "y": 1}
SNAP_AXES = {"x": (0,), "y": (1,), "xy": (0, 1)}


def grid_snapper(
    precision: Meters, mode: str, axes: str
) -> tuple[PointMap, Callable[[], SnapReport]]:
    """Builds the point map that snaps to multiples of `precision`, and a reader of its report.

    The reader summarizes every call of the map so far; call it after the map has run.

    >>> import numpy as np
    >>> snapper, report = grid_snapper(0.5, "round", "xy")
    >>> snapper(np.array([[0.26, 1.0]])).tolist(), report().moved
    ([[0.5, 1.0]], 1)
    """
    if precision <= 0:
        raise GeometryError(
            f"snap precision must be above 0, got {precision}", hint="pass a positive grid step"
        )
    pick("snap axes", axes, SNAP_AXES)
    moved: list[int] = []
    shifts: list[float] = []

    def to_grid(pts: Points) -> Points:
        snapped, count, largest = snap_to_grid(pts, precision, mode, axes)
        moved.append(count)
        shifts.append(largest)
        return snapped

    def read_report() -> SnapReport:
        return SnapReport(moved=sum(moved), max_shift=max(shifts, default=0.0))

    return to_grid, read_report


def snap[T: (Points, CurveModel)](
    obj: T,
    precision: Meters,
    mode: Literal["round", "floor", "ceil"] = "round",
    axes: Literal["x", "y", "xy"] = "xy",
) -> tuple[T, SnapReport]:
    """Snaps points to multiples of `precision`; rounding is half away from zero.

    >>> import numpy as np
    >>> pts, report = snap(np.array([[0.26, 1.0]]), 0.5)
    >>> pts.tolist(), report.moved
    ([[0.5, 1.0]], 1)
    """
    to_grid, read_report = grid_snapper(precision, mode, axes)
    return apply_pointwise(obj, to_grid), read_report()


def align_map(axis: Axis, value: float | Literal["mean", "min", "max"]) -> PointMap:
    """Builds the point map that sets one coordinate to a number or to the mean, min or max.

    >>> import numpy as np
    >>> align_map("y", "min")(np.array([[0.0, 1.0], [2.0, 3.0]])).tolist()
    [[0.0, 1.0], [2.0, 1.0]]
    """
    column = pick("axis", axis, AXIS_INDEX)

    def line_up(pts: Points) -> Points:
        if not len(pts):
            return pts
        return align_points(pts, column, value)

    return line_up


def align[T: (Points, CurveModel)](
    obj: T,
    axis: Axis,
    value: float | Literal["mean", "min", "max"],
) -> T:
    """Sets one coordinate of every point to a number or to the points' mean, min or max.

    >>> import numpy as np
    >>> align(np.array([[0.0, 1.0], [2.0, 3.0]]), "y", "min").tolist()
    [[0.0, 1.0], [2.0, 1.0]]
    """
    return apply_pointwise(obj, align_map(axis, value))


def distribute_map(axis: Axis, start: float | None, end: float | None) -> PointMap:
    """Builds the point map that evens points out along an axis, keeping their order on it.

    >>> import numpy as np
    >>> distribute_map("x", None, None)(np.array([[4.0, 0.0], [0.0, 0.0], [1.0, 0.0]])).tolist()
    [[4.0, 0.0], [0.0, 0.0], [2.0, 0.0]]
    """
    column = pick("axis", axis, AXIS_INDEX)

    def even_out(pts: Points) -> Points:
        if not len(pts):
            return pts
        return distribute_points(pts, column, start, end)

    return even_out


def distribute(
    obj: Points,
    axis: Axis,
    start: float | None = None,
    end: float | None = None,
) -> Points:
    """Evens points out along an axis from `start` to `end`, keeping their order on it.

    `start` and `end` default to the current extremes; ties keep their input order.

    >>> import numpy as np
    >>> distribute(np.array([[4.0, 0.0], [0.0, 0.0], [1.0, 0.0]]), "x").tolist()
    [[4.0, 0.0], [0.0, 0.0], [2.0, 0.0]]
    """
    return apply_pointwise(obj, distribute_map(axis, start, end))
