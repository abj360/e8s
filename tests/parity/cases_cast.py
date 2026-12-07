#!/usr/bin/env python3

"""
cases_cast.py --- parity cases for the cast area: the selection language and spatial picks

Every expression of tests/unit/cast/test_select.py and tests/fuzz/test_fuzz_select.py is read
from the files' text (never imported, so the oracle side runs no test module), joined by a
corpus drawn from the fuzz target's words with the standard library's seeded generator and by
hostile edge forms. Each runs against shows, sets and casts on both sides; a result is its IDs,
a refusal its error's type, code, message, hint and context.

Contains:
    describe(): records a call's result, or its error field by field
    expressions(): lists every expression the selection cases run, in a fixed order
    selection_results_and_errors(): selects every expression from every source
    selection_parsing(): parses, normalizes and checks label dependence of every expression
    selection_hostile_sizes(): selects text at the size caps and nesting 100,000 deep
    selection_with_lone_surrogates(): selects text holding lone surrogates
    listed_selections(): passes ID lists, sets, Selections and non-selectors through select
    spatial_picks(): picks spots near points and inside regions, at exact boundary radii
    select_on_5000_spots_timed(): resolves 20-term expressions against 5,000 spots
    parse_selector_timed(): parses a 20-term and a 3-term expression many times
    near_timed(), in_region_timed(): pick among 5,000 placed spots many times
    CASES: the cast area's cases
"""

import ast
import hashlib
import importlib
import math
import random
from collections.abc import Callable, Mapping
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any

from pydantic import JsonValue

from tests.parity.cases import Case, Output

SEED = 20261206
TESTS_ROOT = Path(__file__).resolve().parents[1]
QUOTED_FILES = ("unit/cast/test_select.py", "fuzz/test_fuzz_select.py")
MAX_QUOTED_CHARS = 160
DRAWN = 400
MAX_DRAWN_NESTING = 70
MAX_JUNK = 12
DEEP = 100_000
MAX_TEXT = 1_000_000
TIMED_SPOTS = 5_000
TIMED_GROUPS = 10
TIMED_ROUNDS = 30
TIMED_PARSES = 2_000
TIMED_PICKS = 50
OPERATORS = (" + ", " - ", " & ", "+", "-", "&", " ", "\t", "\u3000")
KIND_WORDS = ("form:", "group:", "tag:", "sel:", "shape:", "set:", "all", "*", "-", ":")
JUNK_CHARS = "T1 2-&+()*:\x00\x1c\x85\u00a0\u2003\u00e9\u0663\u00b2\u216b\u00e9"
EDGE_FORMS = (
    "",
    " ",
    "T*",
    "*",
    "T1-T4",
    "T4-T1",
    "T1-",
    "-T1",
    "T01-T3",
    "T1-TB1",
    "flag-1-flag-2",
    "flag-*",
    "T" + "9" * 65,
    "T1 -T2",
    "T1- T2",
    "(T1)(T2)",
    ")",
    "(",
    "()",
    "all&all",
    "all & (T1 + T2) - T3",
    "T1 + T2 & T3",
    "T1 & T2 + T3 - (T4 & T1)",
    "\u00e9",
    "\u216b1",
    "T\u0663",
    "T1\u00b2",
    "T1\u00a0+\u00a0T2",
    "T1\u3000+\u3000T2",
    "T1\x1c+\x1cT2",
    "T1\x85+\x85T2",
    "T1\x00",
    "\x00 + T1",
    "T1\t-\nT2",
    "group:",
    "form:",
    "shape:circle",
    "shape:rectangle",
    "shape:hexagon",
    "sel:front + sel:back",
    "tag:soloist & group:trumpets",
    "(" * 64 + "T1" + ")" * 64,
    "(" * 65 + "T1" + ")" * 65,
    "(" * 64 + "T1",
    "all - T1 - T2 - T3 + T1 - T4",
    "all - T1 - T2 - T3 - T4",
    "all - T1 - T2 - T3 - T4 + T2 + T1 - T2",
    "all - T1 - T2 - T3 + T1 + T2 - T4 - T1 + T3",
    "T1 + T2 + T3 + T4 - T4 - T3 - T2 + T3 + T4 - T1",
    "all - T1 - T2 - T10 - TB1 + T2 - flag-1 + T1 - flag-2",
    "(all - T1 - T2 - T3 - T4) + T4 + T3",
)
SURROGATE_FORMS = ("T\ud800", "T1 + \udfff", "T1+\ud800", "(T1 + T2 & \ud800")


def describe(call: Callable[..., object], *args: object) -> JsonValue:
    """Records a call's result, or its error field by field.

    Args:
        call: The function to call.
        args: Its positional arguments.

    Returns:
        record: `{"ok": value}` with tuples as lists, the e8s error's `to_dict` under "error",
            or a foreign error's class name and text under "raised".
    """
    try:
        return {"ok": _plain(call(*args))}
    except Exception as error:
        to_dict = getattr(error, "to_dict", None)
        if callable(to_dict):
            return {"error": _plain(to_dict())}
        return {"raised": [type(error).__name__, str(error)]}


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


def _quoted(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and len(node.value) <= MAX_QUOTED_CHARS
    ]


def _junk(rng: random.Random) -> str:
    return "".join(rng.choice(JUNK_CHARS) for _ in range(rng.randint(0, MAX_JUNK)))


def _drawn_word(rng: random.Random) -> str:
    choices: tuple[Callable[[], str], ...] = (
        lambda: rng.choice(("T1", "T2", "T3", "T4", "T10", "TB1", "flag-1", "flag-2")),
        lambda: rng.choice(("T*", "TB*", "flag-*", "F*")),
        lambda: rng.choice(("group:trumpets", "group:tubas", "group:flags", "group:none")),
        lambda: rng.choice(("tag:soloist", "tag:leader", "sel:front", "form:arc1", "all")),
        lambda: rng.choice(KIND_WORDS) + _junk(rng),
        lambda: f"T{rng.randint(0, 40)}-T{rng.randint(0, 40)}",
        lambda: _junk(rng),
    )
    return rng.choice(choices)()


def _drawn(rng: random.Random) -> str:
    words = [_drawn_word(rng) for _ in range(rng.randint(1, 6))]
    expression = words[0]
    for word in words[1:]:
        expression += rng.choice(OPERATORS) + word
    nesting = rng.choice((0, rng.randint(0, 3), rng.randint(0, MAX_DRAWN_NESTING)))
    closing = rng.randint(max(nesting - 2, 0), nesting)
    expression = "(" * nesting + expression + ")" * closing
    if rng.random() < 0.5:
        return expression
    return expression[: rng.randint(0, len(expression))]


def expressions() -> list[str]:
    """Lists every expression the selection cases run: quoted, edge and drawn, in a fixed order.

    Returns:
        expressions: The test files' strings in sorted order, then the edge forms, then the
            drawn corpus; none holds a lone surrogate.
    """
    quoted = sorted({text for name in QUOTED_FILES for text in _quoted(TESTS_ROOT / name)})
    rng = random.Random(SEED)
    drawn = [_drawn(rng) for _ in range(DRAWN)]
    return [*quoted, *EDGE_FORMS, *drawn]


def _api(e8s: ModuleType) -> Any:
    """Returns the side's e8s.cast.select module, imported beside the e8s it was given."""
    return importlib.import_module(f"{e8s.__name__}.cast.select")


def _two_set_show(e8s: ModuleType) -> Any:
    return importlib.import_module(f"{e8s.__name__}.examples").two_set_show()


def _mixed_show(e8s: ModuleType) -> Any:
    """Builds the show of tests/unit/cast/test_select.py: legacy flag IDs and one arc form."""
    cast_models = importlib.import_module(f"{e8s.__name__}.cast.models")
    choreo = importlib.import_module(f"{e8s.__name__}.choreo.models")
    forms = importlib.import_module(f"{e8s.__name__}.choreo.form_models")
    ids = importlib.import_module(f"{e8s.__name__}.core.ids")
    rect = cast_models.Shape(kind="rectangle", width_m=1.0, depth_m=0.5)
    groups = {
        key: cast_models.Group(key=key, label_prefix=prefix)
        for key, prefix in (("trumpets", "T"), ("tubas", "TB"), ("flags", "flag-"))
    }
    spots = (
        cast_models.Spot(id="T1", group="trumpets", tags=("soloist",)),
        cast_models.Spot(id="T2", group="trumpets"),
        cast_models.Spot(id="T10", group="trumpets"),
        cast_models.Spot(id="TB1", group="tubas", shape=rect),
        {"id": "flag-1", "group": "flags", "shape": rect},
        {"id": "flag-2", "group": "flags", "tags": ("soloist",)},
    )
    cast = cast_models.Cast._validated(
        {"groups": groups, "spots": spots, "selections": {"front": ("T2", "flag-1")}},
        context={ids.LEGACY_IDS_KEY: True},
    )
    placements = tuple(
        choreo.Placement(entity=spot_id, x=float(i), y=0.0, form="arc1" if i < 3 else None, order=i)
        for i, spot_id in enumerate(cast.ids())
    )
    recipes = importlib.import_module(f"{e8s.__name__}.choreo.recipe_models")
    shapes = importlib.import_module(f"{e8s.__name__}.geo.shapes")
    recipe = recipes.ArcRecipe(curve=shapes.arc((0.0, 0.0), 4.0, 0.0, 90.0))
    arc = forms.Form(id="arc1", set="1", recipe=recipe, members=("T10", "T2", "T1"))
    set_ = choreo.Set(id="1", counts=0.0, placements=placements, forms=("arc1",))
    return _two_set_show(e8s).replace(cast=cast, sets=(set_,), forms={"arc1": arc}, transitions=())


def _sources(e8s: ModuleType) -> list[Any]:
    show, mixed = _two_set_show(e8s), _mixed_show(e8s)
    return [show, show.set("1"), show.cast, mixed, mixed.set("1"), mixed.cast]


def _select_all(e8s: ModuleType, texts: list[str]) -> list[JsonValue]:
    select = _api(e8s).select
    sources = _sources(e8s)
    return [describe(select, source, text) for text in texts for source in sources]


def selection_results_and_errors(e8s: ModuleType) -> Mapping[str, Output]:
    """Selects every expression from a show, its set and its cast, and from the mixed show's.

    Returns:
        outputs: One record per expression and source: the picked IDs or the refusal.
    """
    texts = expressions()
    shown: list[JsonValue] = [*texts]
    return {"expressions": shown, "selected": _select_all(e8s, texts)}


def _program(api: Any, text: str) -> list[list[object]]:
    return [list(token) for token in api.parse_selector(text).program]


def _digest(call: Callable[..., object]) -> Callable[..., str]:
    def digested(*args: object) -> str:
        return hashlib.sha256(repr(call(*args)).encode("utf-8", "backslashreplace")).hexdigest()

    return digested


def _parsing(e8s: ModuleType, texts: list[str], *, digested: bool = False) -> dict[str, Output]:
    api = _api(e8s)
    calls = {
        "program": lambda text: _program(api, text),
        "normalized": api.normalize_v1_selector,
        "label": api.is_label_dependent,
    }
    shown = {key: _digest(call) if digested else call for key, call in calls.items()}
    return {key: [describe(call, text) for text in texts] for key, call in shown.items()}


def selection_parsing(e8s: ModuleType) -> Mapping[str, Output]:
    """Parses, normalizes as v1 text and checks the label dependence of every expression.

    Returns:
        outputs: Per expression, its postfix program, its v2 rewriting and its label
            dependence, or each call's refusal.
    """
    return _parsing(e8s, expressions())


def _hostile() -> list[str]:
    deep = "(" * DEEP + "T1" + ")" * DEEP
    at_cap = "T1" + " " * (MAX_TEXT - 2)
    many_terms = "T1 + " * (MAX_TEXT // 5 - 1) + "T1"
    return [deep, at_cap, at_cap + " ", many_terms, many_terms + " &", "(" * DEEP]


def selection_hostile_sizes(e8s: ModuleType) -> Mapping[str, Output]:
    """Selects and parses text at the character cap, one past it and nested 100,000 deep.

    Returns:
        outputs: The selections from the plain show and the parsing records of each text; a
            result or refusal is recorded as the SHA-256 of its repr, so outputs stay small.
    """
    show = _two_set_show(e8s)
    texts = _hostile()
    select = _digest(_api(e8s).select)
    return {
        "selected": [describe(select, show, text) for text in texts],
        **_parsing(e8s, texts, digested=True),
    }


def _escaped(value: JsonValue) -> JsonValue:
    if isinstance(value, dict):
        return {key: _escaped(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_escaped(item) for item in value]
    return ascii(value) if isinstance(value, str) else value


def selection_with_lone_surrogates(e8s: ModuleType) -> Mapping[str, Output]:
    """Selects and parses text holding lone surrogates, which UTF-8 cannot encode.

    Returns:
        outputs: The selections from the plain show and the parsing records of each text, every
            string written as its `ascii` repr so the records encode.
    """
    texts: list[str] = list(SURROGATE_FORMS)
    show = _two_set_show(e8s)
    api = _api(e8s)
    calls: dict[str, Callable[[str], object]] = {
        "selected": lambda text: api.select(show, text),
        "program": lambda text: _program(api, text),
        "normalized": api.normalize_v1_selector,
        "label": api.is_label_dependent,
    }
    return {key: [_escaped(describe(call, text)) for text in texts] for key, call in calls.items()}


def listed_selections(e8s: ModuleType) -> Mapping[str, Output]:
    """Passes ID lists, sets, Selections and values that are no selector through select.

    Returns:
        outputs: One record per input and source: the IDs and description, or the refusal.
    """
    api = _api(e8s)
    inputs: list[object] = [
        ["T2", "T1"],
        ("T1", "T1"),
        {"T3", "T1", "T2"},
        frozenset({"T4"}),
        api.Selection(ids=("T2",), description="two"),
        ["T1", "ghost"],
        ["T1", 3],
        5,
        None,
        [],
        "T1",
    ]

    def shown(source: object, value: object) -> list[object]:
        return _shown(api.select(source, value))

    return {"selected": [describe(shown, s, value) for s in _sources(e8s) for value in inputs]}


def _seeded_set(e8s: ModuleType, count: int) -> Any:
    choreo = importlib.import_module(f"{e8s.__name__}.choreo.models")
    rng = random.Random(SEED + count)
    placements = tuple(
        choreo.Placement(
            entity=f"S{i}",
            x=rng.randint(-16, 16) / 4.0,
            y=rng.randint(-16, 16) / 4.0,
            on_field=i % 7 != 3,
        )
        for i in range(count)
    )
    return choreo.Set(id="1", counts=0, placements=placements)


def _radii(set_: Any, point: tuple[float, float]) -> list[object]:
    distances = sorted({math.dist(p.point, point) for p in set_.placements})
    return [*distances[::4], 0, 2, 0.0, Fraction(5, 2), math.nan, math.inf, -1.0, 2**60, True]


def _areas() -> list[object]:
    shapely = importlib.import_module("shapely")
    ring = [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)]
    hole = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    holed = shapely.Polygon(ring, holes=[hole])
    triangle = shapely.Polygon([(2.5, 2.5), (4.0, 2.5), (4.0, 4.0)])
    return [
        ring,
        [(0, 0), (3, 0), (0, 3)],
        holed,
        shapely.MultiPolygon([holed, triangle]),
        shapely.Polygon(),
        [(0, 0), (1, 1)],
        [(0, 0), (1, 0), (1, 1), (0, 1), (1, 0)],
        *_invalid_polygons(shapely, ring),
    ]


def _invalid_polygons(shapely: Any, ring: list[tuple[float, float]]) -> list[object]:
    """Builds shapely polygons GEOS calls invalid, passed as they are, never through region()."""
    return [
        shapely.Polygon([(-2.0, -2.0), (2.0, 2.0), (2.0, -2.0), (-2.0, 2.0)]),
        shapely.Polygon(
            [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (0.0, 2.0), (0.0, 3.5), (0.0, 2.0)]
        ),
        shapely.Polygon(
            [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 0.0), (-2.0, -2.0), (0.0, -2.0)]
        ),
        shapely.Polygon(ring, holes=[[(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)]]),
        shapely.Polygon(ring, holes=[[(3.0, 3.0), (3.5, 3.0), (3.5, 3.5)]]),
        shapely.MultiPolygon(
            [
                shapely.Polygon(ring),
                shapely.Polygon([(0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0)]),
            ]
        ),
    ]


def spatial_picks(e8s: ModuleType) -> Mapping[str, Output]:
    """Picks spots near points at every distance a spot lies at, and inside rings and polygons.

    Returns:
        outputs: The IDs and description of each pick, or its refusal.
    """
    api = _api(e8s)
    set_ = _seeded_set(e8s, 80)

    def near(point: object, radius: object) -> list[object]:
        return _shown(api.near(set_, point, radius))

    def in_region(area: object) -> list[object]:
        return _shown(api.in_region(set_, area))

    picks: list[JsonValue] = []
    for point in ((0.0, 0.0), (1.5, -0.5), (math.inf, 0.0)):
        picks += [describe(near, point, radius) for radius in _radii(set_, point)]
    odd_points: tuple[object, ...] = ([0.5, 0.5], (1, 2), (0, 0, 0), ("a", 0.0), 5, (10**400, 0))
    picks += [describe(near, point, 1.0) for point in odd_points]
    return {"near": picks, "in_region": [describe(in_region, area) for area in _areas()]}


def _shown(selection: Any) -> list[object]:
    return [list(selection.ids), selection.description]


def _timed_sources(e8s: ModuleType) -> tuple[Any, Any]:
    cast_models = importlib.import_module(f"{e8s.__name__}.cast.models")
    groups = {
        f"g{k}": cast_models.Group(key=f"g{k}", label_prefix=f"G{k}x") for k in range(TIMED_GROUPS)
    }
    spots = tuple(
        cast_models.Spot(
            id=f"G{i % TIMED_GROUPS}x{i // TIMED_GROUPS + 1}",
            group=f"g{i % TIMED_GROUPS}",
            tags=("a",) if i % 3 else (),
        )
        for i in range(TIMED_SPOTS)
    )
    cast = cast_models.Cast(groups=groups, spots=spots)
    return cast, _seeded_set(e8s, TIMED_SPOTS)


CAST_TERMS = ("group:g1", "G2x1-G2x300", "tag:a", "G3x*", "G4x7")
SET_TERMS = ("G1x5", "G2x1-G2x300", "G1x6", "G3x*", "G4x7")
REST_TERMS = ("all", "G5x*", "G6x10-G6x90", "G7x*", "G8x3")
TAIL = " + ".join(f"G9x{k}" for k in range(1, 11))
SMALL = "G1x1 + G1x2 - G2x1"


def _twenty_terms(first: tuple[str, ...]) -> str:
    return f"({' + '.join(first)}) - ({' & '.join(REST_TERMS)}) + {TAIL}"


def select_on_5000_spots_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Resolves 20-term expressions against a 5,000-spot cast and set, 30 times each.

    Returns:
        outputs: The IDs of the last selection from each source.
    """
    cast, set_ = _timed_sources(e8s)
    set_ids = importlib.import_module(f"{e8s.__name__}.choreo.models").Set(
        id="1",
        counts=0,
        placements=tuple(
            p.model_copy(update={"entity": spot_id})
            for p, spot_id in zip(set_.placements, cast.ids(), strict=True)
        ),
    )
    select = _api(e8s).select
    by_cast, by_set, small = (), (), ()
    for _ in range(TIMED_ROUNDS):
        by_cast = select(cast, _twenty_terms(CAST_TERMS)).ids
        by_set = select(set_ids, _twenty_terms(SET_TERMS)).ids
        small = select(cast, SMALL).ids
    return {"cast": list(by_cast), "set": list(by_set), "small": list(small)}


def parse_selector_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Parses a 20-term and a 3-term expression 2,000 times each.

    Returns:
        outputs: The postfix programs of both expressions.
    """
    parse_selector = _api(e8s).parse_selector
    long: tuple[Any, ...] = ()
    short: tuple[Any, ...] = ()
    for _ in range(TIMED_PARSES):
        long = parse_selector(_twenty_terms(CAST_TERMS)).program
        short = parse_selector(SMALL).program
    return {"long": [list(t) for t in long], "short": [list(t) for t in short]}


def near_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Picks spots near a point among 5,000 placed spots, 50 times.

    Returns:
        outputs: The IDs of the last pick.
    """
    set_ = _seeded_set(e8s, TIMED_SPOTS)
    near = _api(e8s).near
    picked = ()
    for _ in range(TIMED_PICKS):
        picked = near(set_, (0.5, -0.25), 2.0).ids
    return {"near": list(picked)}


def in_region_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Picks spots inside a ring among 5,000 placed spots, 50 times.

    Returns:
        outputs: The IDs of the last pick.
    """
    set_ = _seeded_set(e8s, TIMED_SPOTS)
    ring = [(-3.0, -1.0), (2.0, -3.5), (3.5, 1.0), (0.0, 3.0), (-2.5, 2.0)]
    in_region = _api(e8s).in_region
    picked = ()
    for _ in range(TIMED_PICKS):
        picked = in_region(set_, ring).ids
    return {"in_region": list(picked)}


CASES = (
    Case(area="cast", name="selection_results_and_errors", run=selection_results_and_errors),
    Case(area="cast", name="selection_parsing", run=selection_parsing),
    Case(area="cast", name="selection_hostile_sizes", run=selection_hostile_sizes),
    Case(area="cast", name="selection_with_lone_surrogates", run=selection_with_lone_surrogates),
    Case(area="cast", name="listed_selections", run=listed_selections),
    Case(area="cast", name="spatial_picks", run=spatial_picks),
    Case(
        area="cast", name="select_on_5000_spots_timed", run=select_on_5000_spots_timed, timed=True
    ),
    Case(area="cast", name="parse_selector_timed", run=parse_selector_timed, timed=True),
    Case(area="cast", name="near_timed", run=near_timed, timed=True),
    Case(area="cast", name="in_region_timed", run=in_region_timed, timed=True),
)
