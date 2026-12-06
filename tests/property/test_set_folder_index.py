#!/usr/bin/env python3

"""
test_set_folder_index.py --- checks that the folder checks read from an index answer as the
whole-tree scans do, and that a moved index equals one built afresh

Random trees of set and transition folders, with keys that differ only by case, keys that fail
the ID rules, folders that name one or three keys and paths outside both roots, take random
commits that add, rewrite and delete paths. Each commit's checks over the base's index must
accept exactly what the whole-tree checks accept and refuse with the same error, and the index
moved along every accepted commit must equal the index of the tree it left.

Contains:
    test_index_checks_answer_as_the_whole_tree_checks: compares both checks over random commits
"""

from collections import Counter
from collections.abc import Callable
from functools import partial

from hypothesis import given
from hypothesis import strategies as st

from e8s.core.errors import E8sError
from e8s.show.set_folder_checks import (
    SetFolderIndex,
    require_distinct_folders,
    require_new_set_keys,
)

type Outcome = tuple[object, ...]

# The Kelvin sign folds to a plain k ignoring case, but check_id refuses it.
KELVIN = "\u212a"
KEYS = ("a", "A", "b", "B1", "b1", "2", "con", "x.y", "a..b", f"{KELVIN}1", "k1", "")
NAMES = ("set.json", "drill.json", "forms.json", "set.py")
MAX_PATHS = 12
MAX_COMMITS = 4


def _paths() -> st.SearchStrategy[str]:
    keys = st.sampled_from(KEYS)
    sets = st.builds(lambda k, n: f"/sets/{k}/{n}", keys, st.sampled_from(NAMES))
    pairs = st.builds(lambda a, b: f"/transitions/{a}-{b}/paths.json", keys, keys)
    odd = st.sampled_from(["/transitions/a/paths.json", "/transitions/a-b-c/paths.json"])
    return st.one_of(sets, pairs, odd, st.just("/show/show.json"))


def _outcome(check: Callable[[], None]) -> Outcome:
    try:
        check()
    except E8sError as error:
        return ("refused", type(error).__name__, error.code, error.message, repr(error.context))
    return ("accepted",)


def _counts(index: SetFolderIndex) -> tuple[Counter[str], Counter[str]]:
    return +index.keys, +index.folders


@given(
    st.sets(_paths(), max_size=MAX_PATHS),
    st.lists(
        st.tuples(st.sets(_paths(), max_size=4), st.sets(_paths(), max_size=4)),
        min_size=1,
        max_size=MAX_COMMITS,
    ),
)
def test_index_checks_answer_as_the_whole_tree_checks(
    first: set[str], commits: list[tuple[set[str], set[str]]]
) -> None:
    before = dict.fromkeys(sorted(first), "d0")
    index = SetFolderIndex.of(before)
    for step, (written, deleted) in enumerate(commits, start=1):
        after = {p: d for p, d in before.items() if p not in deleted}
        after |= dict.fromkeys(sorted(written), f"d{step}")
        changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
        stored = [p for p in changed if p in after]
        change = index.change(before, after, changed)
        whole = (
            _outcome(partial(require_new_set_keys, before, stored)),
            _outcome(partial(require_distinct_folders, before, after)),
        )
        indexed = (
            _outcome(partial(change.require_new_set_keys, stored)),
            _outcome(change.require_distinct_folders),
        )
        assert indexed == whole
        if all(outcome == ("accepted",) for outcome in whole):
            change.apply()
            assert _counts(index) == _counts(SetFolderIndex.of(after))
            before = after
