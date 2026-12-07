"""
bounds.py --- bounds tests: on the sheet, in the walkable area

The bounds tests run in the compiled core; this module names its functions.

Contains:
    on_surface(): reports whether a point lies on the sheet, edge included
    walkable(): reports whether a point lies in the walkable area
"""

from e8s._core.sheet import on_surface as on_surface
from e8s._core.sheet import walkable as walkable
