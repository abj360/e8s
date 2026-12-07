"""
cast.pyi --- typing stub of e8s._core.cast, the compiled counterpart of e8s.cast

Contains:
    Universe: holds the spot IDs, cast tables and forms a selector resolves against
    Universe.resolve(): resolves selector text to the picked spot IDs, in selection order
    Universe.validated(): checks listed spot IDs and returns the universe's own
    universe_of(): returns the universe of a show, set or cast, converted once per source
    selector_program(): parses selector text into its postfix words and operators
    normalize_v1_selector(): rewrites stored v1 selector text into v2 grammar, same meaning
    is_label_dependent(): reports whether an expression names spots by their labels
    placed_points(): returns the IDs and points of a set's on-field placements
    near(): picks on-field spots within a radius of a point, as math.dist picks them
    _cache_stats(): returns the hits, misses and live entries of the universe and point caches
"""

from collections.abc import Callable, Iterable, Mapping
from typing import final

import numpy as np
import numpy.typing as npt

from e8s.cast.models import Cast
from e8s.choreo.models import Set
from e8s.core.ids import SpotId
from e8s.core.types import Point
from e8s.show.models import Show

__all__ = [
    "Universe",
    "is_label_dependent",
    "near",
    "normalize_v1_selector",
    "placed_points",
    "selector_program",
    "universe_of",
]

@final
class Universe:
    def resolve(self, expr: str) -> tuple[SpotId, ...]: ...
    def validated(self, ids: Iterable[str]) -> tuple[SpotId, ...]: ...

def universe_of(
    source: Show | Set | Cast,
    build: Callable[
        [Show | Set | Cast],
        tuple[tuple[SpotId, ...], str, Cast | None, Mapping[str, tuple[SpotId, ...]] | None],
    ],
) -> Universe: ...
def selector_program(text: str) -> list[tuple[str, int]]: ...
def normalize_v1_selector(text: str) -> str: ...
def is_label_dependent(text: str) -> bool: ...
def placed_points(set_: Set) -> tuple[tuple[SpotId, ...], npt.NDArray[np.float64]]: ...
def near(set_: Set, point: Point, radius: float) -> tuple[SpotId, ...]: ...
def _cache_stats() -> dict[str, dict[str, int]]: ...
