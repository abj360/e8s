"""
geo.pyi --- typing stub of e8s._core.geo, the compiled counterpart of e8s.geo

Contains:
    curve_length(): returns a curve's arc length
    curve_point_at(): returns points at arc lengths, wrapping closed curves
    curve_tangent_at(): returns unit tangents at arc lengths
    curve_points(): returns points at arc lengths without wrapping or checks
    curve_breaks(): returns the arc lengths where a curve's pieces meet
    curve_chord_error(): returns the largest gap between a piece of a curve and its chord
    curve_project(): returns the arc length of the point closest to a target
    curve_to_polyline(): returns vertices within a chord tolerance, capped in count
    TABLE_SAMPLES, SPLINE_SAMPLES_PER_SEGMENT, SPIRAL_SAMPLES_PER_TURN, SVG_SAMPLES_PER_PIECE:
        the arc-length table sizes of the sampled curve kinds
    INITIAL_SPLITS, MAX_SUBDIVISION_DEPTH: the subdivision limits of to_polyline
    PROJECT_SAMPLES, PROJECT_REFINE_STEPS, GOLDEN: the scan and golden-section search of project
    DERIVATIVE_STEP: the finite-difference step of a sampled curve's tangent
    KNOT_FLOOR: the smallest knot gap of a Catmull-Rom segment
    MAX_BEZIER_DEGREE: bounds the degree of one Bézier curve
    BREAK_MERGE_TOL_M: how close to a trim end an inner break is merged away
    MAX_CURVE_DEPTH: bounds how deep joins and trims of curves nest
    MAX_CURVE_BREAKS: bounds the arc lengths one curve's breaks gather
    svg_subpaths(): parses SVG path data into subpath records
    svg_piece_points(): returns a parsed piece's points at parameters 0..1
    sample_stroke(): samples each subpath of one stroke into an array of points
    sample_subpaths(): samples parsed subpaths into arrays of points
    stroke_length(): measures the polyline length of sampled points
    check_font_strokes(): checks every stroke of every glyph of a font
    lay_out_strokes(): maps placed glyphs' strokes onto the stage plane
    glyph_strokes(): returns the strokes of one simplex character on the unit grid
    SIMPLEX, FONTS: the read-only simplex glyph table, and the fonts by name
    GLYPH_WIDTH, GLYPH_HEIGHT, ADVANCE: the simplex glyph grid and advance
    MAX_LAYOUT_CHARS, MAX_LAYOUT_EXTENT_M, MAX_LAYOUT_PIECES, MAX_LAYOUT_CURVE_PIECES: the text
        layout caps
    MAX_FONT_BYTES, MAX_GLYPH_PIECES, MAX_STROKE_PIECES: the font file caps
    SAMPLES_PER_PIECE: the points sampled on each drawn piece of a font stroke
    ARC_FIT_TOL: the relative margin within which arc radii count as reaching the endpoint
    translation_matrix(), rotation_matrix(), scale_matrix(), mirror_matrix(), skew_matrix():
        build 3x3 affine matrices
    is_similarity(): reports whether a map preserves shape (angles and length ratios)
    transform_points(): maps an (N, 2) array
    transform_facing(): maps a facing so it points the same way relative to the mapped picture
    linear_det(): returns the determinant of a matrix's linear part, as numpy computes it
    similarity_parts(): returns a map's scale factor and whether it mirrors
    map_ring(): maps a curve's defining points
    compose_rows(): multiplies a matrix by a curve's own 3x3 transform
    round_frame(): maps the center and start of an arc, circle or spiral through a similarity
    push_radially(), respace_points(), blend_points(): the point maps of transforms
    snap_to_grid(), align_points(), distribute_points(): the point maps of snapping
    pick(): looks up a named option, raising UnknownRefError with suggestions
    SIMILARITY_TOL, FALLBACK_TOL, MOVE_TOL, SNAP_EPS: the transform and snapping tolerances
    polygon_defect(): returns the first rule a polygon breaks, or None when it is valid
    polygon_area(): returns a polygon's area: its shell's less its holes'
    ring_signed_area(): returns a ring's area, positive when it runs counter-clockwise
    locate_points(): tells where each point lies against a polygon: 1 inside, 0 on, -1 outside
    along_stations(): returns the arc lengths of n spots spaced evenly along a curve
    interval_stations(): returns the arc lengths of spots a fixed interval apart
    gap_stations(): returns the arc lengths of spots spaced evenly with extra room
    block_points(): returns the points of a block, front row first
    ring_points(): returns points spaced evenly around a circle
    require_lattice_size(): refuses a fill whose lattice would pass MAX_POINTS
    fill_points(): returns the lattice points inside an area
    nearest_points(): picks the points nearest an anchor
    require_sample_bound(): refuses a scatter whose sample bound would pass MAX_POINTS
    bridson_samples(): samples an area by Bridson's method from its seeds
    farthest_points(): picks well-spread candidates by greedy farthest-point selection
    random_points(): picks distinct candidates with a seeded draw
    FIT_EPS, HEX_ROW_FACTOR, BRIDSON_ATTEMPTS: the fit tolerance, hex row step and Bridson
        attempts of spacing and scatter
    MAX_SCATTER_STEPS, MAX_THINNING_STEPS: the work caps of scatter and farthest-point picks
    MAX_VALIDITY_STEPS: bounds the box tests and segment pairs one validity check may spend
    polyline_length(): returns the length of points read as an open polyline
    mean_point(): returns the mean of the points
    weighted_centroid(): returns the centroid of a polyline's pieces, weighted by length
    point_bounds(): returns the smallest and largest x and y of the points
    interval_gaps(): returns consecutive or nearest-neighbour gaps and their statistics
    distance_matrix(): returns every distance from the points of `a` to those of `b`
    mirror_gaps(): returns how far each mirrored point lands from the nearest point
    curvature_range(): returns the smallest and largest discrete curvature of a polyline
    symmetry_search(): returns the symmetry error and the axes the bounded search evaluated
    STRAIGHT_TOL, SEARCH_XATOL, MAX_SEARCH_EVALUATIONS: the straight-piece tolerance and the
        mirror-axis search's tolerance and evaluation cap
    MAX_NEIGHBOUR_STEPS, NEIGHBOUR_BASE_STEPS, NEIGHBOUR_QUERY_FACTOR, NEIGHBOUR_SHARE_DIVISOR:
        bound the nearest-neighbour work of one measure: a cap in all and a running allowance
"""

from collections.abc import Collection, Mapping, Sequence

import numpy as np
import numpy.typing as npt

from e8s.core.types import Degrees, Meters, Point, Points
from e8s.geo.affine import Matrix
from e8s.geo.curve_base import CurveBase
from e8s.geo.svg import Piece, PieceRecord, Subpath
from e8s.geo.text import Glyph
from e8s.geo.text_layout import StrokeRecord

__all__ = [
    "ADVANCE",
    "ARC_FIT_TOL",
    "BREAK_MERGE_TOL_M",
    "BRIDSON_ATTEMPTS",
    "DERIVATIVE_STEP",
    "FALLBACK_TOL",
    "FIT_EPS",
    "FONTS",
    "GLYPH_HEIGHT",
    "GLYPH_WIDTH",
    "GOLDEN",
    "HEX_ROW_FACTOR",
    "INITIAL_SPLITS",
    "KNOT_FLOOR",
    "MAX_BEZIER_DEGREE",
    "MAX_CURVE_BREAKS",
    "MAX_CURVE_DEPTH",
    "MAX_FONT_BYTES",
    "MAX_GLYPH_PIECES",
    "MAX_LAYOUT_CHARS",
    "MAX_LAYOUT_CURVE_PIECES",
    "MAX_LAYOUT_EXTENT_M",
    "MAX_LAYOUT_PIECES",
    "MAX_NEIGHBOUR_STEPS",
    "MAX_SCATTER_STEPS",
    "MAX_SEARCH_EVALUATIONS",
    "MAX_STROKE_PIECES",
    "MAX_SUBDIVISION_DEPTH",
    "MAX_THINNING_STEPS",
    "MAX_VALIDITY_STEPS",
    "MOVE_TOL",
    "NEIGHBOUR_BASE_STEPS",
    "NEIGHBOUR_QUERY_FACTOR",
    "NEIGHBOUR_SHARE_DIVISOR",
    "PROJECT_REFINE_STEPS",
    "PROJECT_SAMPLES",
    "SAMPLES_PER_PIECE",
    "SEARCH_XATOL",
    "SIMILARITY_TOL",
    "SIMPLEX",
    "SNAP_EPS",
    "SPIRAL_SAMPLES_PER_TURN",
    "SPLINE_SAMPLES_PER_SEGMENT",
    "STRAIGHT_TOL",
    "SVG_SAMPLES_PER_PIECE",
    "TABLE_SAMPLES",
    "align_points",
    "along_stations",
    "blend_points",
    "block_points",
    "bridson_samples",
    "check_font_strokes",
    "compose_rows",
    "curvature_range",
    "curve_breaks",
    "curve_chord_error",
    "curve_length",
    "curve_point_at",
    "curve_points",
    "curve_project",
    "curve_tangent_at",
    "curve_to_polyline",
    "distance_matrix",
    "distribute_points",
    "farthest_points",
    "fill_points",
    "gap_stations",
    "glyph_strokes",
    "interval_gaps",
    "interval_stations",
    "is_similarity",
    "lay_out_strokes",
    "linear_det",
    "locate_points",
    "map_ring",
    "mean_point",
    "mirror_gaps",
    "mirror_matrix",
    "nearest_points",
    "pick",
    "point_bounds",
    "polygon_area",
    "polygon_defect",
    "polyline_length",
    "push_radially",
    "random_points",
    "require_lattice_size",
    "require_sample_bound",
    "respace_points",
    "ring_points",
    "ring_signed_area",
    "rotation_matrix",
    "round_frame",
    "sample_stroke",
    "sample_subpaths",
    "scale_matrix",
    "similarity_parts",
    "skew_matrix",
    "snap_to_grid",
    "stroke_length",
    "svg_piece_points",
    "svg_subpaths",
    "symmetry_search",
    "transform_facing",
    "transform_points",
    "translation_matrix",
    "weighted_centroid",
]

TABLE_SAMPLES: int
SPLINE_SAMPLES_PER_SEGMENT: int
SPIRAL_SAMPLES_PER_TURN: int
SVG_SAMPLES_PER_PIECE: int
MAX_BEZIER_DEGREE: int
INITIAL_SPLITS: int
MAX_SUBDIVISION_DEPTH: int
PROJECT_SAMPLES: int
PROJECT_REFINE_STEPS: int
GOLDEN: float
DERIVATIVE_STEP: float
KNOT_FLOOR: float
BREAK_MERGE_TOL_M: float
MAX_CURVE_DEPTH: int
MAX_CURVE_BREAKS: int
MAX_LAYOUT_CHARS: int
MAX_LAYOUT_EXTENT_M: float
MAX_LAYOUT_PIECES: int
MAX_LAYOUT_CURVE_PIECES: int
MAX_FONT_BYTES: int
MAX_GLYPH_PIECES: int
MAX_STROKE_PIECES: int
SAMPLES_PER_PIECE: int
ARC_FIT_TOL: float
SIMILARITY_TOL: float
FALLBACK_TOL: float
MOVE_TOL: float
SNAP_EPS: float
FIT_EPS: float
HEX_ROW_FACTOR: float
BRIDSON_ATTEMPTS: int
MAX_SCATTER_STEPS: int
MAX_THINNING_STEPS: int
STRAIGHT_TOL: float
SEARCH_XATOL: float
MAX_SEARCH_EVALUATIONS: int
MAX_NEIGHBOUR_STEPS: int
NEIGHBOUR_BASE_STEPS: int
NEIGHBOUR_QUERY_FACTOR: int
NEIGHBOUR_SHARE_DIVISOR: int
GLYPH_WIDTH: float
GLYPH_HEIGHT: float
ADVANCE: float
SIMPLEX: Mapping[str, Glyph]
FONTS: Mapping[str, Mapping[str, Glyph]]

def curve_length(curve: CurveBase) -> float: ...
def curve_point_at(curve: CurveBase, s: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
def curve_tangent_at(curve: CurveBase, s: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
def curve_points(curve: CurveBase, s: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
def curve_breaks(curve: CurveBase) -> npt.NDArray[np.float64]: ...
def curve_chord_error(curve: CurveBase, lo: float, hi: float) -> float: ...
def curve_project(curve: CurveBase, x: float, y: float) -> float: ...
def curve_to_polyline(curve: CurveBase, tol: float, cap: int) -> npt.NDArray[np.float64]: ...
def svg_subpaths(d: str) -> list[tuple[Point, list[PieceRecord], bool]]: ...
def svg_piece_points(piece: Piece, u: npt.ArrayLike) -> npt.NDArray[np.float64]: ...
def sample_stroke(d: str) -> list[npt.NDArray[np.float64]]: ...
def sample_subpaths(subpaths: Sequence[Subpath]) -> list[npt.NDArray[np.float64]]: ...
def stroke_length(points: npt.NDArray[np.float64]) -> float: ...
def check_font_strokes(font: str, glyphs: Sequence[tuple[str, Sequence[str]]]) -> None: ...
def lay_out_strokes(
    glyphs: Sequence[tuple[str, str, float, Sequence[str]]],
    placed: Sequence[tuple[int, int, float]],
    origins: Sequence[Point],
    at: Point,
    rotation: float,
    *,
    height: float,
    letter_spacing: float,
    line_spacing: float,
) -> list[list[StrokeRecord]]: ...
def glyph_strokes(char: str, font: str) -> Glyph: ...
def translation_matrix(dx: float, dy: float) -> Matrix: ...
def rotation_matrix(deg: Degrees, about: Point) -> Matrix: ...
def scale_matrix(sx: float, sy: float, about: Point) -> Matrix: ...
def mirror_matrix(a: Point, b: Point) -> Matrix: ...
def skew_matrix(deg_x: Degrees, deg_y: Degrees, about: Point) -> Matrix: ...
def is_similarity(matrix: Matrix) -> bool: ...
def transform_points(points: Points, matrix: Matrix) -> Points: ...
def transform_facing(theta: Degrees, matrix: Matrix) -> Degrees: ...
def linear_det(matrix: npt.ArrayLike) -> float: ...
def similarity_parts(matrix: npt.ArrayLike) -> tuple[float, bool]: ...
def map_ring(points: Collection[Sequence[float]], matrix: npt.ArrayLike) -> tuple[Point, ...]: ...
def compose_rows(
    matrix: npt.ArrayLike, transform: npt.ArrayLike
) -> tuple[tuple[float, float, float], ...]: ...
def round_frame(
    matrix: npt.ArrayLike, center: Point, start: Point
) -> tuple[float, bool, Point, float]: ...
def push_radially(points: Points, anchor: Point, d: Meters) -> Points: ...
def respace_points(points: Points, interval: Meters, share: float) -> Points: ...
def blend_points(a: Points, b: Points, u: float) -> Points: ...
def snap_to_grid(
    points: Points, precision: Meters, mode: str, axes: str
) -> tuple[Points, int, float]: ...
def align_points(points: Points, axis: int, value: float | str) -> Points: ...
def distribute_points(
    points: Points, axis: int, start: float | None, end: float | None
) -> Points: ...
def pick[V](kind: str, name: str, options: Mapping[str, V]) -> V: ...
def polygon_defect(
    exterior: Points | Sequence[Point], holes: Sequence[Points | Sequence[Point]] | None = None
) -> str | None: ...
def polygon_area(
    exterior: Points | Sequence[Point], holes: Sequence[Points | Sequence[Point]] | None = None
) -> float: ...
def ring_signed_area(ring: Points | Sequence[Point]) -> float: ...
def locate_points(
    exterior: Points | Sequence[Point],
    holes: Sequence[Points | Sequence[Point]],
    points: Points | Sequence[Point],
) -> npt.NDArray[np.int8]: ...

MAX_VALIDITY_STEPS: int

def along_stations(
    length: float,
    closed: bool,
    n: int,
    start: float,
    end: float | None,
    endpoints: bool,
) -> npt.NDArray[np.float64]: ...
def interval_stations(
    length: float, interval: float, start: float, count: int, share: float
) -> npt.NDArray[np.float64]: ...
def gap_stations(
    length: float, closed: bool, extra: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]: ...
def block_points(
    origin: Point,
    rows: int,
    cols: int,
    interval: float,
    facing: Degrees,
    depth_share: float,
    width_share: float,
) -> Points: ...
def ring_points(center: Point, radius: float, count: int, start_deg: Degrees) -> Points: ...
def require_lattice_size(
    bounds: tuple[float, float, float, float], interval: float, pattern: str
) -> None: ...
def fill_points(
    rings: Sequence[Points],
    bounds: tuple[float, float, float, float],
    origin: Point,
    interval: float,
    pattern: str,
    angle_deg: Degrees,
    limit: int | None,
) -> Points: ...
def nearest_points(points: Points, anchor: Point, n: int) -> Points: ...
def require_sample_bound(bounds: tuple[float, float, float, float], min_gap: float) -> None: ...
def bridson_samples(
    rings: Sequence[Points],
    bounds: tuple[float, float, float, float],
    seeds: Sequence[Point],
    min_gap: float,
    seed: int,
) -> Points: ...
def farthest_points(candidates: Points, n: int) -> Points: ...
def random_points(candidates: Points, n: int, seed: int) -> Points: ...
def polyline_length(points: Points) -> float: ...
def mean_point(points: Points) -> tuple[float, float]: ...
def weighted_centroid(points: Points) -> tuple[float, float]: ...
def point_bounds(points: Points) -> tuple[float, float, float, float]: ...
def interval_gaps(
    points: Points, ordered: bool
) -> tuple[npt.NDArray[np.float64], float, float, float, float]: ...
def distance_matrix(a: Points, b: Points) -> npt.NDArray[np.float64]: ...
def mirror_gaps(points: Points, axis_x: float) -> npt.NDArray[np.float64]: ...
def curvature_range(points: Points) -> tuple[float, float]: ...
def symmetry_search(points: Points) -> tuple[float, npt.NDArray[np.float64]]: ...
