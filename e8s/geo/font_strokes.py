"""
font_strokes.py --- samples font stroke path data into points for measuring, in the core

Contains:
    SAMPLES_PER_PIECE: the points sampled on each drawn piece of a stroke
    sample_stroke(): samples each subpath of one stroke into an array of points
    sample_subpaths(): samples parsed subpaths into arrays of points
    stroke_length(): measures the polyline length of sampled points
"""

from e8s._core.geo import SAMPLES_PER_PIECE as SAMPLES_PER_PIECE
from e8s._core.geo import sample_stroke as sample_stroke
from e8s._core.geo import sample_subpaths as sample_subpaths
from e8s._core.geo import stroke_length as stroke_length
