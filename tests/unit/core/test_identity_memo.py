#!/usr/bin/env python3

"""
test_identity_memo.py --- tests IdentityMemo: identity only, weak, and empty in every copy

Contains:
    test_memo_holds_only_the_very_object_it_remembered: an equal object is not held
    test_memo_keeps_nothing_alive: a remembered object is freed once its last owner drops it
    test_copies_and_pickles_start_empty: copy, deepcopy and pickle give an empty memo
    test_show_with_remembered_casts_pickles_and_copies: a validated show whose sets remember
        their cast pickles, deep-copies and copies to an equal show that checks the cast again
"""

import copy
import gc
import pickle

from e8s.core.identity_memo import IdentityMemo
from e8s.examples import two_set_show
from e8s.show.models import Show


def test_memo_holds_only_the_very_object_it_remembered() -> None:
    memo, cast = IdentityMemo(), two_set_show().cast
    other = two_set_show().cast
    assert other == cast
    memo.remember(cast)
    assert memo.holds(cast)
    assert not memo.holds(other)
    memo.remember(other)
    assert memo.holds(other)
    assert not memo.holds(cast)


def test_memo_keeps_nothing_alive() -> None:
    memo, cast = IdentityMemo(), two_set_show().cast
    memo.remember(cast)
    del cast
    gc.collect()
    assert not memo.holds(None)
    assert memo._ref is not None
    assert memo._ref() is None


def test_copies_and_pickles_start_empty() -> None:
    memo, cast = IdentityMemo(), two_set_show().cast
    memo.remember(cast)
    for copied in (copy.copy(memo), copy.deepcopy(memo), pickle.loads(pickle.dumps(memo))):
        assert isinstance(copied, IdentityMemo)
        assert not copied.holds(cast)


def test_show_with_remembered_casts_pickles_and_copies() -> None:
    show = Show._validated({name: getattr(two_set_show(), name) for name in Show.model_fields})
    assert all(owner._cast_checked.holds(show.cast) for owner in show.sets)
    for copied in (pickle.loads(pickle.dumps(show)), copy.deepcopy(show)):
        assert copied == show
        assert not any(owner._cast_checked.holds(copied.cast) for owner in copied.sets)
    assert copy.copy(show) == show
