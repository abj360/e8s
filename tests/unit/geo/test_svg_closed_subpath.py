#!/usr/bin/env python3

"""
test_svg_closed_subpath.py --- tests that a closed SVG subpath always ends at its start

Contains:
    test_close_after_a_bare_move_at_infinity_draws_nothing(): closes a subpath whose end
        already equals its infinite start
    test_regression_close_reaches_a_start_whose_distance_is_not_a_number(): closes a subpath
        whose start and end differ only in x while both y are infinite
"""

import math

from e8s.geo.svg import parse_path


def test_regression_close_reaches_a_start_whose_distance_is_not_a_number() -> None:
    """A start and end at infinite y differ in x: Z still draws the line back to the start."""
    subpaths = parse_path("m0 1e308 v1e308 v1e308 m1 1 l1 1 z")
    last = subpaths[-1]
    assert last.closed
    assert last.start == (1.0, math.inf)
    assert last.pieces[-1].end == last.start
    assert len(last.pieces) == 2


def test_close_after_a_bare_move_at_infinity_draws_nothing() -> None:
    """The end already equals the start, so Z adds no zero-length piece."""
    subpaths = parse_path("m0 1e308 v1e308 m0 1 v1 z")
    assert len(subpaths[-1].pieces) == 1
