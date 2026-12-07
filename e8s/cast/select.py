"""
select.py --- the selection language plus spatial picks, ordering, splitting and mirror pairing

The compiled core parses and resolves selectors and makes the spatial picks; this module builds
the universe a selector resolves against and wraps the core's results in Selections.

Contains:
    Selection: re-exports the ordered, duplicate-free ID set from e8s.core.selection
    Selector: re-exports the alias for anything that picks spots
    SelectorToken: holds one word, operator or parenthesis of selector text with its position
    SelectorAst: holds a parsed selector as a postfix program of words and operators
    parse_selector(): parses selector text, refusing `&` mixed with `+` or `-` at one level
    normalize_v1_selector(): rewrites stored v1 selector text into v2 grammar, same meaning
    select(): resolves an expression, ID list or Selection against a show, set or cast
    is_label_dependent(): reports whether an expression names spots by their labels
    label_prefix(): returns the part of a label before its trailing number
    in_region(): picks on-field spots inside a ring or polygon, boundary included
    near(): picks on-field spots within a radius of a point
    where(): picks spots whose placement passes a predicate
    ordered_along(): orders spots by form order, x, y or position along a curve
    split(): cuts a selection into k consecutive near-equal groups
    alternate(): deals a selection into k interleaved groups
    mirror_pairs(): pairs spots with their mirror partners across a vertical axis
"""

import math
import re
from collections.abc import Callable, Iterable, Sequence
from itertools import compress
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
import numpy.typing as npt
import shapely
from scipy.sparse import coo_array, csr_array
from scipy.sparse.csgraph import connected_components, min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

from e8s._core import cast as core_cast
from e8s._core.geo import locate_points
from e8s.cast.models import Cast
from e8s.choreo.models import Placement, Set
from e8s.core.caps import MAX_RANGE, require_size
from e8s.core.errors import GeometryError, SchemaError
from e8s.core.ids import FormId, SpotId
from e8s.core.selection import Selection as Selection
from e8s.core.selection import Selector as Selector
from e8s.core.selection import operand_ids
from e8s.core.types import Meters, Point, Points, Region
from e8s.core.util import natural_sort, split_id
from e8s.geo.curve_base import Curve
from e8s.geo.regions import Area, region

if TYPE_CHECKING:
    from e8s.show.models import Show

TOKEN_PATTERN = re.compile(r"[+\-&()]|[^\s+&()\-][^\s+&()]*")
OPERATORS = ("+", "-", "&")
KIND_SEPARATOR = ":"
AXIS_EPS = 1e-9
MIRROR_TIE_M = 1e-9
MIRROR_SEARCH_SLACK = 1e-9

type FloatArray = npt.NDArray[np.float64]
type IntArray = npt.NDArray[np.intp]
type BoolArray = npt.NDArray[np.bool_]
type OrderBy = Literal["form", "x", "y"] | Curve
type RegionLike = Area | Region | Points | Sequence[Point]


class SelectorToken(NamedTuple):
    """Holds one word, operator or parenthesis of selector text.

    Attributes:
        text: The token as written.
        position: Character offset of the token in the selector text.

    >>> SelectorToken("T1", 0).is_word, SelectorToken("+", 3).is_word
    (True, False)
    """

    text: str
    position: int

    @property
    def is_word(self) -> bool:
        """Tells whether the token names spots rather than being an operator or parenthesis."""
        return self.text not in (*OPERATORS, "(", ")")


class _Universe(NamedTuple):
    """Holds what an expression can resolve against; None marks data the source lacks."""

    ids: tuple[SpotId, ...]
    source: str
    cast: Cast | None
    forms: dict[str, tuple[SpotId, ...]] | None


def _set_forms(set_: Set) -> dict[str, tuple[SpotId, ...]]:
    members: dict[FormId, list[Placement]] = {}
    for placement in set_.placements:
        if placement.form is not None:
            members.setdefault(placement.form, []).append(placement)
    return {
        form: tuple(p.entity for p in sorted(rows, key=_order_key))
        for form, rows in members.items()
    }


def _order_key(placement: Placement) -> float:
    return math.inf if placement.order is None else placement.order


def _universe(source: "Show | Set | Cast") -> _Universe:
    """Builds the parts a selector resolves against; the core converts them once per source."""
    if isinstance(source, Cast):
        return _Universe(source.ids(), "cast", source, None)
    if isinstance(source, Set):
        return _Universe(source.entity_ids(), "set", None, _set_forms(source))
    forms: dict[str, tuple[SpotId, ...]] = {
        form_id: form.spots for form_id, form in source.forms.items()
    }
    return _Universe(source.cast.ids(), "show", source.cast, forms)


def label_prefix(spot_id: str) -> str | None:
    """Returns the part of a label before its trailing number, or None without a number.

    >>> label_prefix("flag-12"), label_prefix("lead")
    ('flag-', None)
    """
    prefix, number = split_id(spot_id)
    return None if number is None else prefix


class SelectorAst(NamedTuple):
    """Holds a parsed selector as a postfix program that a stack evaluates without recursion.

    Attributes:
        text: The expression it was parsed from.
        program: Words and operators in postfix order; an operator combines the two results
            before it, left operand first.
    """

    text: str
    program: tuple[SelectorToken, ...]


def parse_selector(text: str) -> SelectorAst:
    """Parses selector text into a postfix program, checking its syntax but not its words.

    `+` and `-` share one precedence and combine left to right; `&` chains with itself; mixing
    `&` with `+` or `-` at one parenthesis level raises SchemaError MIXED_OPERATORS at the
    second operator kind, with both parenthesized readings in the hint.

    >>> [token.text for token in parse_selector("(T1 + T2) & T3").program]
    ['T1', 'T2', '+', 'T3', '&']
    """
    program = core_cast.selector_program(text)
    return SelectorAst(text, tuple(SelectorToken(word, at) for word, at in program))


def normalize_v1_selector(text: str) -> str:
    """Rewrites selector text stored before format 2 into v2 grammar with the same meaning.

    Stored text could glue `+`, `&` and a leading `-` to words, and its operators combined left
    to right at one precedence. Glued operators get spaces, and each level that mixes `&` with
    `+` or `-` gets the parentheses of that left-to-right reading. Text v2 already reads the
    same way is returned unchanged; text that never parsed raises SchemaError.

    >>> normalize_v1_selector("T1+T2&T2"), normalize_v1_selector("T1 + T2-T4")
    ('(T1 + T2) & T2', 'T1 + T2-T4')
    """
    return core_cast.normalize_v1_selector(text)


def _id_sequence(expr: object) -> tuple[str, ...]:
    if not isinstance(expr, Iterable):
        raise SchemaError(
            f"cannot select with {type(expr).__name__}",
            hint="pass an expression string, a list of spot IDs or a Selection",
            context={"type": type(expr).__name__},
        )
    ids = tuple(expr)
    for spot_id in ids:
        if not isinstance(spot_id, str):
            raise SchemaError(
                f"spot IDs must be strings, got {type(spot_id).__name__}",
                hint="pass a list of ID strings such as ['T1', 'T2']",
                context={"value": repr(spot_id)},
            )
    return tuple(natural_sort(ids)) if isinstance(expr, set | frozenset) else ids


def select(source: "Show | Set | Cast", expr: Selector) -> Selection:
    """Resolves a selector against a show, set or cast.

    `+` and `-` apply left to right; `&` chains with itself but needs parentheses to mix with
    `+` or `-` (SchemaError MIXED_OPERATORS otherwise). Ranges
    keep range order and skip missing middle labels; other words keep creation order (cast
    order, or placement order for a Set); `form:` keeps member order. `T*` matches labels
    whose prefix before the trailing number is exactly `T`. ID lists and Selections pass
    through after every ID is checked; a set is natural-sorted first.

    Args:
        source: Show, Set or Cast to resolve against; a Set cannot resolve group, tag,
            shape or sel words, a Cast cannot resolve form words.
        expr: Expression text, a list of IDs or a Selection.

    Returns:
        selection: The picked spots.

    >>> from e8s.examples import two_set_show
    >>> select(two_set_show(), "T1-T4 - (T2 + T3)").ids
    ('T1', 'T4')
    """
    universe = core_cast.universe_of(source, _universe)
    if isinstance(expr, Selection):
        return Selection(ids=universe.validated(expr.ids)).replace(description=expr.description)
    if not isinstance(expr, str):
        return Selection(ids=universe.validated(_id_sequence(expr)))
    return Selection(ids=universe.resolve(expr), description=expr)


def is_label_dependent(expr: str) -> bool:
    """Reports whether an expression names spots by label (IDs, ranges or prefixes).

    Such expressions change meaning when spots are relabeled; group, form, tag, shape, sel
    and `all` words do not.

    >>> is_label_dependent("group:trumpets - T3")
    True
    """
    return core_cast.is_label_dependent(expr)


def _as_area(shape: RegionLike) -> Area:
    if isinstance(shape, shapely.Polygon | shapely.MultiPolygon):
        return shape
    if isinstance(shape, Region):
        return shape.to_shapely()
    return region(shape)


def _covers(area: Area, points: Points) -> BoolArray:
    """Tells which points each polygon of an area covers, its boundary counting as covered."""
    inside = np.zeros(len(points), dtype=bool)
    parts = area.geoms if isinstance(area, shapely.MultiPolygon) else (area,)
    for part in parts:
        if part.is_empty:
            continue
        holes = [shapely.get_coordinates(ring) for ring in part.interiors]
        inside |= locate_points(shapely.get_coordinates(part.exterior), holes, points) >= 0
    return inside


def in_region(set_: Set, shape: RegionLike) -> Selection:
    """Picks on-field spots inside a ring of points or a polygon; the boundary counts as inside.

    >>> s = Set(id="1", counts=0, placements=(Placement(entity="A", x=0, y=0),))
    >>> in_region(s, [(0, 0), (1, 0), (1, 1)]).ids
    ('A',)
    """
    area = _as_area(shape)
    ids, points = core_cast.placed_points(set_)
    if not ids:
        return Selection(ids=(), description="region")
    inside = _covers(area, points).tolist()
    return Selection(ids=tuple(compress(ids, inside)), description="region")


def near(set_: Set, point: Point, radius: Meters) -> Selection:
    """Picks on-field spots at most `radius` meters from a point, in placement order.

    >>> s = Set(id="1", counts=0, placements=(Placement(entity="A", x=3, y=4),))
    >>> near(s, (0, 0), 5.0).ids
    ('A',)
    """
    if radius < 0:
        raise GeometryError(
            "radius must not be negative", hint="pass radius >= 0", context={"radius": radius}
        )
    found = core_cast.near(set_, point, radius)
    return Selection(ids=found, description=f"near {point} r={radius}")


def where(set_: Set, predicate: Callable[[Placement], bool]) -> Selection:
    """Picks spots whose placement passes `predicate`, off-field placements included.

    >>> s = Set(id="1", counts=0, placements=(Placement(entity="A", x=3, y=4),))
    >>> where(s, lambda p: p.x > 1).ids
    ('A',)
    """
    return Selection(ids=tuple(p.entity for p in set_.placements if predicate(p)))


def _form_key(set_: Set) -> Callable[[Placement], tuple[float, ...]]:
    rank = {form: i for i, form in enumerate(set_.forms)}

    def key(p: Placement) -> tuple[float, ...]:
        form_rank = math.inf if p.form is None else rank.get(p.form, len(rank))
        return form_rank, _order_key(p)

    return key


def _position_key(by: OrderBy, set_: Set) -> Callable[[Placement], tuple[float, ...]]:
    if by == "x":
        return lambda p: (p.x,)
    if by == "y":
        return lambda p: (p.y,)
    if by == "form":
        return _form_key(set_)
    if isinstance(by, Curve):
        curve = by
        return lambda p: (curve.project(p.point),)
    raise SchemaError(
        f"cannot order by {by!r}", hint='use "form", "x", "y" or a Curve', context={"by": by}
    )


def ordered_along(set_: Set, sel: Selector, by: OrderBy = "form") -> Selection:
    """Orders spots by form order, x, y or projected arc length along a curve; ties by ID.

    `form` ranks forms by their order in the set, then by Placement.order; spots without
    a form or order come last. Off-field spots keep their stored position.

    >>> s = Set(id="1", counts=0, placements=(
    ...     Placement(entity="A", x=2, y=0), Placement(entity="B", x=1, y=0)))
    >>> ordered_along(s, "all", by="x").ids
    ('B', 'A')
    """
    chosen = select(set_, sel)
    key = _position_key(by, set_)
    id_rank = {spot_id: i for i, spot_id in enumerate(natural_sort(chosen.ids))}
    placements = [set_.get(i) for i in chosen.ids]
    ordered = sorted(placements, key=lambda p: (*key(p), id_rank[p.entity]))
    return Selection(ids=tuple(p.entity for p in ordered), description=chosen.description)


def _require_parts(k: int, limit: int = MAX_RANGE) -> None:
    if k < 1:
        raise SchemaError("k must be at least 1", hint="pass k >= 1", context={"k": k})
    require_size(k, min(limit, MAX_RANGE), what="parts")


def split(sel: Selection | Sequence[str], k: int) -> list[Selection]:
    """Cuts a selection into k consecutive groups whose sizes differ by at most one.

    Larger groups come first. k is at most the number of spots (1 for an empty selection)
    and at most 10,000.

    >>> [p.ids for p in split(["A", "B", "C"], 2)]
    [('A', 'B'), ('C',)]
    """
    ids = operand_ids(sel)
    _require_parts(k, max(len(ids), 1))
    size, extra = divmod(len(ids), k)
    parts, start = [], 0
    for index in range(k):
        stop = start + size + (1 if index < extra else 0)
        part = {"ids": ids[start:stop], "description": f"part {index + 1}/{k}"}
        parts.append(Selection._validated(part))
        start = stop
    return parts


def alternate(sel: Selection | Sequence[str], k: int = 2) -> list[Selection]:
    """Deals a selection into k interleaved groups: group i holds every k-th spot from i.

    >>> [p.ids for p in alternate(["A", "B", "C"])]
    [('A', 'C'), ('B',)]
    """
    _require_parts(k)
    ids = operand_ids(sel)
    return [
        Selection._validated({"ids": ids[i::k], "description": f"every {k} from {i + 1}"})
        for i in range(k)
    ]


def mirror_pairs(
    set_: Set, sel: Selector, axis_x: Meters = 0.0, tol: Meters = 0.1
) -> list[tuple[SpotId, SpotId]]:
    """Pairs on-field spots left of `axis_x` with partners right of it.

    A left spot may pair with a right spot within `tol` of its mirror image. The result holds
    as many pairs as possible and, among such pairings, the least total distance between
    mirror images and partners. Totals within a nanometre count as tied; ties pair the n-th
    left spot with the n-th right spot in selection order as closely as possible. Spots on the
    axis are their own mirror and never pair. Pairs come as (left, right) in selection order.
    A negative or non-finite `tol` raises SchemaError.

    >>> s = Set(id="1", counts=0, placements=(
    ...     Placement(entity="L", x=-1, y=0), Placement(entity="R", x=1, y=0)))
    >>> mirror_pairs(s, "all")
    [('L', 'R')]
    """
    if not (math.isfinite(tol) and tol >= 0):
        raise SchemaError(
            f"mirror tolerance {tol!r} is not a finite distance of 0 or more",
            hint="tol is a finite distance in meters, 0 or more",
            context={"tol": tol},
        )
    by_id = {p.entity: p for p in set_.placements}
    placed = [p for p in (by_id[i] for i in select(set_, sel).ids) if p.on_field]
    left = [p for p in placed if p.x < axis_x - AXIS_EPS]
    right = [p for p in placed if p.x > axis_x + AXIS_EPS]
    if not left or not right:
        return []
    mirrored = np.array([(2 * axis_x - p.x, p.y) for p in left])
    targets = np.array([p.point for p in right])
    rows, cols, dist = _mirror_candidates(mirrored, targets, tol)
    if not rows.size:
        return []
    pairs = _max_min_matching(rows, cols, dist, len(left), len(right))
    return [(left[r].entity, right[c].entity) for r, c in pairs]


def _mirror_candidates(
    mirrored: FloatArray, targets: FloatArray, tol: float
) -> tuple[IntArray, IntArray, FloatArray]:
    """Lists every (left, right, distance) edge within `tol`, found through KD-trees.

    The search radius is widened slightly and each distance recomputed, so the `<= tol` test
    does not depend on the tree's rounding.
    """
    radius = tol * (1 + MIRROR_SEARCH_SLACK)
    found = cKDTree(mirrored).sparse_distance_matrix(
        cKDTree(targets), radius, output_type="ndarray"
    )
    rows = found["i"].astype(np.intp)
    cols = found["j"].astype(np.intp)
    dist = np.linalg.norm(mirrored[rows] - targets[cols], axis=1)
    keep = dist <= tol
    return rows[keep], cols[keep], dist[keep]


def _max_min_matching(
    rows: IntArray, cols: IntArray, dist: FloatArray, n_left: int, n_right: int
) -> list[tuple[int, int]]:
    """Finds a maximum matching with the least total distance, sorted by left index.

    Each left spot also gets a private dummy partner costing its component's pair limit plus
    2, while a real edge costs between 1 and 2. So a full matching always exists, and one more
    real pair always costs less. Real edges never cost 0, because the solver drops explicit
    zeros. A rank-gap term worth under `MIRROR_TIE_M` per component breaks ties.

    Returns:
        pairs: (left index, right index) for each real matched edge.
    """
    labels = _component_labels(rows, cols, n_left, n_right)
    left_labels, right_labels = labels[:n_left], labels[n_left:]
    caps = np.minimum(
        np.bincount(left_labels, minlength=labels.max() + 1),
        np.bincount(right_labels, minlength=labels.max() + 1),
    )
    gap = ((rows - cols) / max(n_left, n_right)) ** 2
    weight = dist + MIRROR_TIE_M * gap / caps[left_labels[rows]]
    cost = 1.0 + weight / (weight.max() + MIRROR_TIE_M)
    dummy_cost = caps[left_labels] + 2.0
    left_ids = np.arange(n_left)
    graph = csr_array(
        (
            np.concatenate([cost, dummy_cost]),
            (np.concatenate([rows, left_ids]), np.concatenate([cols, n_right + left_ids])),
        ),
        shape=(n_left, n_right + n_left),
    )
    matched_rows, matched_cols = min_weight_full_bipartite_matching(graph)
    matched = zip(matched_rows.tolist(), matched_cols.tolist(), strict=True)
    return sorted((r, c) for r, c in matched if c < n_right)


def _component_labels(rows: IntArray, cols: IntArray, n_left: int, n_right: int) -> IntArray:
    """Labels the connected components of the candidate graph, left spots first."""
    size = n_left + n_right
    graph = coo_array((np.ones(rows.size), (rows, n_left + cols)), shape=(size, size))
    _, labels = connected_components(graph, directed=False)
    return labels.astype(np.intp)
