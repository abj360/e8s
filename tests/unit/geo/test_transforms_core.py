#!/usr/bin/env python3

"""
test_transforms_core.py --- tests the rules the compiled core adds to affine maps, transforms
and snapping

Contains:
    test_pick_reports_options_in_python_order: names unknown options with Python's repr, sort
        order and close matches, from the core
"""

import pytest

from e8s._core import geo
from e8s.core.errors import UnknownRefError
from e8s.geo.checks import pick


def test_pick_reports_options_in_python_order() -> None:
    """Names options with repr, code point order and close matches, as Python's pick did."""
    assert pick is geo.pick
    with pytest.raises(UnknownRefError) as caught:
        pick("font", "é", {"è": 0, "e": 1, "ê": 2})
    assert caught.value.message == "unknown font 'é'"
    assert caught.value.hint == "use one of ['e', 'è', 'ê']; did you mean []?"
    assert caught.value.context == {"font": "é"}
    assert pick("axis", "y", {"x": 0, "y": 1}) == 1
