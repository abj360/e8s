#!/usr/bin/env python3

"""
test_revalidate_properties.py --- checks incremental revalidation against a full validation

Seeded shows and random edits come from the revalidation edit fixtures; some edits create issues
and others clear them, and the show before the edit may already hold issues.

Contains:
    test_revalidate_equals_validate_show_after_random_edits: gives exactly validate_show's
        report of the edited show, issue order included
"""

import pytest
from hypothesis import example, given

from e8s.show.revalidate import revalidate
from e8s.show.validate import validate_show
from tests.fixtures.revalidate_edits import (
    SEED_COUNT,
    Step,
    applied_edits,
    base_show,
    earlier_edits,
    edits,
    seeds,
)


@pytest.fixture(scope="module", autouse=True)
def _built_bases() -> None:
    """Builds every seeded base show before the property runs, so no timed example builds one."""
    for seed in range(SEED_COUNT):
        base_show(seed)


# Each example below fails if revalidate skips one cross-item recheck: in order, one spot
# moved; sets naming a changed form; the owners of a removed form; entity, set, form and
# transition pins; facing overrides after a count edit; a transition after its destination's
# counts changed; a form's members after a placement edit; inactive spots after a spot edit;
# a transition skipped for negative counts; a non-finite count added to a finite show; a
# previous report holding zero-count and missing-spot issues. The rest reach one new edit kind
# each: an override selecting a removed form; `tag:`, `sel:`, `group:` and `T*` overrides
# under tag, selection, group and pin edits; overrides facing a known and an unknown spot;
# override removal; rows of an unknown spot or facing one; routes; pin reorder; `remove_set`;
# `join_sections` skipping a set; a forced edit of a pinned form; a form added under the name
# an override's `form:` word looks for.
@example(seed=0, earlier=[], later=[(0, 7, 3.0)])
@example(seed=3, earlier=[(11, 33, 7.5), (1, 21, 3.0)], later=[(17, 11, 3.0), (15, 21, 0.0)])
@example(seed=2, earlier=[(15, 39, 7.5)], later=[(15, 58, 1.0)])
@example(seed=0, earlier=[(6, 32, 0.0)], later=[(3, 20, 1.0)])
@example(seed=0, earlier=[(7, 56, 0.0)], later=[(6, 44, 7.5)])
@example(seed=0, earlier=[(6, 2, 0.0)], later=[(13, 2, 0.0)])
@example(seed=0, earlier=[(6, 3, 0.0)], later=[(9, 3, 0.0)])
@example(seed=3, earlier=[(6, 58, 1.0), (17, 0, -4.0)], later=[(5, 35, 3.0)])
@example(seed=0, earlier=[], later=[(11, 17, -4.0), (5, 33, 7.5)])
@example(seed=3, earlier=[], later=[(1, 35, 0.0), (9, 26, 0.0)])
@example(seed=3, earlier=[], later=[(5, 4, 0.0), (16, 57, 3.0)])
@example(seed=0, earlier=[(14, 9, 3.0)], later=[(5, 27, -4.0)])
@example(seed=1, earlier=[], later=[(4, 5, 3.0)])
@example(seed=0, earlier=[(5, 6, 0.0), (2, 0, 0.0)], later=[(0, 7, 3.0)])
@example(seed=0, earlier=[(20, 0, 0.0)], later=[(15, 0, 0.0)])
@example(seed=0, earlier=[(20, 2, 0.0)], later=[(27, 0, 0.0)])
@example(seed=1, earlier=[(20, 3, 0.0)], later=[(26, 1, 0.0)])
@example(seed=2, earlier=[(25, 0, 0.0), (20, 7, 0.0)], later=[(25, 2, 0.0)])
@example(seed=3, earlier=[(20, 4, 0.0)], later=[(28, 0, 0.0)])
@example(seed=0, earlier=[], later=[(21, 1, 3.0), (21, 0, 2.0)])
@example(seed=1, earlier=[(21, 0, 3.0)], later=[(22, 0, 0.0)])
@example(seed=2, earlier=[], later=[(23, 0, 0.0), (23, 1, 0.0)])
@example(seed=3, earlier=[], later=[(24, 1, 0.0)])
@example(seed=0, earlier=[(6, 0, 0.0), (6, 1, 0.0)], later=[(28, 0, 0.0)])
@example(seed=1, earlier=[], later=[(29, 0, 0.0)])
@example(seed=2, earlier=[], later=[(30, 1, 0.0)])
@example(seed=0, earlier=[(6, 2, 0.0)], later=[(31, 1, 0.0)])
@example(seed=4, earlier=[], later=[(32, 0, 0.0)])
@given(seed=seeds, earlier=earlier_edits, later=edits)
def test_revalidate_equals_validate_show_after_random_edits(
    seed: int, earlier: list[Step], later: list[Step]
) -> None:
    """Gives exactly validate_show's report of the edited show, issue order included."""
    before = applied_edits(base_show(seed), earlier)
    after = applied_edits(before, later)
    assert revalidate(validate_show(before), before, after) == validate_show(after)
