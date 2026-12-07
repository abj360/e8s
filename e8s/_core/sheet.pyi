"""
sheet.pyi --- typing stub of e8s._core.sheet, the compiled counterpart of e8s.sheet

Contains:
    on_surface(): reports whether a point lies on the sheet, edge included
    walkable(): reports whether a point lies in the walkable area, holes excluded
    similarity_fit(): fits the least-squares similarity between matched points, refusing
        reflections and degenerate input
    _cache_stats(): returns the bounds cache's hits, misses and live entries
    MIN_SHARED_LANDMARKS, SPREAD_TOL, RANK_ONE_RATIO: the similarity fit's constants
"""

from e8s.core.types import Point, Points
from e8s.geo.affine import Matrix
from e8s.sheet.models import Sheet

MIN_SHARED_LANDMARKS: int
SPREAD_TOL: float
RANK_ONE_RATIO: float

__all__ = [
    "MIN_SHARED_LANDMARKS",
    "RANK_ONE_RATIO",
    "SPREAD_TOL",
    "on_surface",
    "similarity_fit",
    "walkable",
]

def _cache_stats() -> dict[str, int]: ...
def on_surface(sheet: Sheet, p: Point) -> bool: ...
def walkable(sheet: Sheet, p: Point) -> bool: ...
def similarity_fit(src: Points, dst: Points) -> Matrix: ...
