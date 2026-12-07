"""
replace.py --- fits the least-squares similarity between two sets of matched sheet points

The fit runs in the compiled core; this module names its function and constants.

Contains:
    Matrix: the 3x3 affine map the fit returns
    MIN_SHARED_LANDMARKS: the fewest matched landmarks a fit takes
    SPREAD_TOL: the mean squared spread below which landmarks sit on top of each other
    RANK_ONE_RATIO: the share of the larger singular value a mirrored set's smaller one must
        pass to be refused
    similarity_fit(): fits the least-squares similarity between matched points (Umeyama),
        refusing reflections and degenerate input
"""

from e8s._core.sheet import MIN_SHARED_LANDMARKS as MIN_SHARED_LANDMARKS
from e8s._core.sheet import RANK_ONE_RATIO as RANK_ONE_RATIO
from e8s._core.sheet import SPREAD_TOL as SPREAD_TOL
from e8s._core.sheet import similarity_fit as similarity_fit
from e8s.geo.affine import Matrix

__all__ = ["MIN_SHARED_LANDMARKS", "RANK_ONE_RATIO", "SPREAD_TOL", "Matrix", "similarity_fit"]
