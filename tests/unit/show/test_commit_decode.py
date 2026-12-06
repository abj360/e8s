#!/usr/bin/env python3

"""
test_commit_decode.py --- pins the Show rules a commit check built on the base re-checks

decode_from_base() copies the base show with the changed sets, forms and paths without running
Show's validators; it re-checks by hand only the rules a changed set can break. A validator
added to Show, or renamed, must be reviewed against that list, so this test names them all.

Contains:
    test_show_validators_are_the_ones_the_commit_check_reviewed: lists Show's validators
"""

from e8s.show.models import Show

# Each rule and how a commit check built on the base keeps it:
REVIEWED_MODEL_VALIDATORS = {
    # rebuilt by hand for each changed set in commit_decode._checked_set
    "_placements_name_cast_spots",
    "_sets_list_their_forms",
    # kept: form IDs of a changed forms document must equal the base's, in order
    "_form_keys_match_ids",
    # kept: set IDs and keys of changed sets must equal the base's
    "_unique_set_ids",
    # kept: show.json is unchanged, or the check decodes the whole tree
    "_extensions_are_host_keys_within_cap",
}
# kept: the number of sets never changes on that path
REVIEWED_FIELD_VALIDATORS = {"_set_count_within_cap", "_sets_within_cap"}


def test_show_validators_are_the_ones_the_commit_check_reviewed() -> None:
    decorators = Show.__pydantic_decorators__
    assert set(decorators.model_validators) == REVIEWED_MODEL_VALIDATORS, (
        "review commit_decode._checked_set and decode_from_base for the new Show rule"
    )
    assert set(decorators.field_validators) == REVIEWED_FIELD_VALIDATORS, (
        "review commit_decode._checked_set and decode_from_base for the new Show rule"
    )
