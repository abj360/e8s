#!/usr/bin/env python3

"""
test_svg_closed_subpath.py --- tests that a closed SVG subpath always ends at its start

Contains:
    test_close_adds_no_piece_when_the_end_already_equals_an_infinite_start(): closes a subpath whose
        end already equals its infinite start
    test_regression_close_reaches_a_start_whose_distance_is_not_a_number(): closes a subpath
        whose start and end differ only in x while both y are infinite
"""

import math

from e8s.geo.svg import parse_path


def test_regression_close_reaches_a_start_whose_distance_is_not_a_number() -> None:
    """Draws the line back to the start when start and end differ in x at infinite y."""
    subpaths = parse_path("m0 1e308 v1e308 v1e308 m1 1 l1 1 z")
    last = subpaths[-1]
    assert last.closed
    assert last.start == (1.0, math.inf)
    assert last.pieces[-1].end == last.start
    assert len(last.pieces) == 2


def test_close_adds_no_piece_when_the_end_already_equals_an_infinite_start() -> None:
    """Adds no zero-length piece when Z meets a subpath whose end already equals its start."""
    subpaths = parse_path("m0 1e308 v1e308 m0 1 v1 z")
    assert len(subpaths[-1].pieces) == 1
