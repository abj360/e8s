#!/usr/bin/env python3

"""
test_decode_budget.py --- tests what a repository's decode cache keeps: seeded documents while
their show lives, and its own decodes within a byte budget

Contains:
    test_regression_dropped_shows_keep_no_seeded_documents(): loads and drops several shows on
        one repository and checks that nothing seeded stays, estimated or traced
    test_regression_a_live_show_keeps_its_seeds_past_the_budget(): checks that saves after a
        load decode only what they changed, in one session and on a reopened repository, with
        a byte budget smaller than any document
    test_regression_commit_check_decodes_stay_within_the_byte_budget(): checks that documents a
        commit check decodes itself are bounded by the budget, estimated and traced
    test_commit_check_decodes_leave_least_recently_used_first(): checks the LRU order of the
        commit check's own documents
    test_an_entry_heavier_than_the_budget_is_not_kept(): checks that one entry over the whole
        budget decodes again instead of emptying the cache
    test_regression_a_derived_show_keeps_the_seeds_after_the_loaded_one_is_dropped(): saves a
        show derived with replace() after the loaded show and its workspace are gone, with
        garbage collections inside every cache lookup, decoding only what the save changed
    test_seeded_document_models_take_weak_references(): checks that every model a seeded
        document holds takes a weak reference
    test_regression_a_seeded_tuple_with_one_element_freed_is_a_miss(): checks that a tuple
        entry with any element freed decodes again instead of serving the rest
    test_regression_seeding_one_key_twice_in_one_call_keeps_the_first(): checks that a seed call
        naming one key with two documents keeps the first and does not fail
"""

import gc
import tracemalloc
import weakref
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest

from e8s.cast.models import Cast
from e8s.choreo.form_models import Form
from e8s.choreo.models import Set
from e8s.choreo.path_models import TransitionSpec
from e8s.core.ids import SetId
from e8s.sheet.models import Sheet
from e8s.show.changes import apply_change
from e8s.show.collab_models import PlacementOp
from e8s.show.decode_cache import DecodeCache
from e8s.show.document_repository import DocumentRepository
from e8s.show.encode_cache import EncodeCache
from e8s.show.files import show_changes
from e8s.show.memory_backend import InMemoryRepository
from e8s.show.models import Show
from e8s.show.show_io import load_show, save_show
from e8s.show.tree_parts import TreeParts
from e8s.show.workspace import Workspace, open_workspace
from e8s.time.models import Timeline
from tests.fixtures.generators import seeded_show

AT = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
STEP = timedelta(minutes=1)
SPOTS = 6
SETS = 20
SHOWS = 4
SESSION_SAVES = 3
# One 6 x 20 show is estimated at about 0.8 MiB decoded, so the budget holds one show, never two.
BUDGET = 2**20
# Smaller than any document's estimate: the commit check keeps none of its own decodes.
TINY_BUDGET = 1024
# Estimates err high for the documents themselves; keys and the cache's own records are not
# estimated.
TRACED_TOLERANCE = 1.25
# What emptying a cache with no entries frees: its own bookkeeping, never documents.
DROPPED_TRACED_BYTES = 16 * 2**10
# A one-spot save decodes the edited set's entry and the show.json format check.
SAVE_DECODES = 2
EDITED_SET = "7"


def _show_id(n: int) -> str:
    return f"budget_{n}"


def _repository(budget: int) -> InMemoryRepository:
    """Stores SHOWS different shows in one repository whose decode cache holds `budget` bytes."""
    repo = InMemoryRepository()
    for n in range(SHOWS):
        save_show(open_workspace(repo, _show_id(n)), seeded_show(n + 1, SPOTS, SETS), AT)
    repo._decode_cache = DecodeCache(max_bytes=budget)
    return repo


def _keys(ws: Workspace, revision: str | None = None) -> list[tuple[str, str]]:
    """Lists the cache keys a workspace's decode of a revision read, in the order it read them.

    The revision defaults to the workspace's; the decode goes through the workspace's own cache.
    """
    at = ws.revision if revision is None else revision
    return [(path, key) for path, key, *_ in ws._decoded_documents(at)]


def _kept(cache: DecodeCache, keys: list[tuple[str, str]]) -> list[bool]:
    return [cache.weight_of(path, key) is not None for path, key in keys]


def _traced_cache_bytes(repo: InMemoryRepository, budget: int) -> int:
    """Returns the traced bytes freed by emptying the decode cache once nothing else holds shows."""
    repo._encode_cache = EncodeCache()
    gc.collect()
    held = tracemalloc.get_traced_memory()[0]
    repo._decode_cache = DecodeCache(max_bytes=budget)
    gc.collect()
    return held - tracemalloc.get_traced_memory()[0]


def _one_spot_edit(show: Show, x: float) -> Show:
    spot = show.cast.ids()[0]
    stored = next(p for p in show.set(EDITED_SET).placements if p.entity == spot)
    moved = PlacementOp(set_id=SetId(EDITED_SET), placement=stored.replace(x=x))
    return apply_change(show, [moved], force=True)


def _commit_cold(repo: InMemoryRepository, n: int) -> str:
    """Commits a one-spot edit of show `n` without a load, so the commit check decodes it whole."""
    show_id = _show_id(n)
    head = repo.head(show_id)
    stored = repo.documents(show_id, head)
    edited = _one_spot_edit(repo.get_show(show_id, head), -42.0)
    changes = show_changes(edited, stored, base=TreeParts(stored))
    return repo.transaction(show_id, changes, expected_revision=head, at=AT + STEP).id


def test_regression_dropped_shows_keep_no_seeded_documents() -> None:
    repo = _repository(BUDGET)
    tracemalloc.start()
    try:
        for n in range(SHOWS):
            load_show(open_workspace(repo, _show_id(n)))
            gc.collect()
            assert repo._decode_cache.seeded_nbytes == 0
            assert len(repo._decode_cache) == 0
        traced = _traced_cache_bytes(repo, BUDGET)
    finally:
        tracemalloc.stop()
    assert traced <= DROPPED_TRACED_BYTES


def test_regression_a_live_show_keeps_its_seeds_past_the_budget() -> None:
    repo = _repository(TINY_BUDGET)
    ws = open_workspace(repo, _show_id(0))
    for n in range(SESSION_SAVES):
        show = load_show(ws)
        assert all(_kept(repo._decode_cache, _keys(ws)))
        assert repo._decode_cache.seeded_nbytes > TINY_BUDGET
        before = repo._decode_cache.misses
        save_show(ws, _one_spot_edit(show, -42.0 - n), AT + (n + 1) * STEP)
        assert repo._decode_cache.misses - before <= SAVE_DECODES
    reopened = DocumentRepository(repo.backend)
    reopened._decode_cache = DecodeCache(max_bytes=TINY_BUDGET)
    fresh = open_workspace(reopened, _show_id(0))
    show = load_show(fresh)
    save_show(fresh, _one_spot_edit(show, 7.0), AT + SESSION_SAVES * 2 * STEP)
    assert reopened._decode_cache.misses <= SAVE_DECODES


def test_regression_commit_check_decodes_stay_within_the_byte_budget() -> None:
    repo = _repository(BUDGET)
    tracemalloc.start()
    try:
        for n in range(SHOWS):
            _commit_cold(repo, n)
            assert 0 < repo._decode_cache.nbytes <= BUDGET
            assert repo._decode_cache.seeded_nbytes == 0
        gc.collect()
        traced = _traced_cache_bytes(repo, BUDGET)
    finally:
        tracemalloc.stop()
    assert 0 < traced <= BUDGET * TRACED_TOLERANCE


def test_commit_check_decodes_leave_least_recently_used_first() -> None:
    repo = _repository(BUDGET)
    first = _commit_cold(repo, 0)
    last = _commit_cold(repo, 1)
    first_keys = _keys(open_workspace(repo, _show_id(0)), first)
    last_keys = _keys(open_workspace(repo, _show_id(1)), last)
    assert all(_kept(repo._decode_cache, last_keys))
    shared = set(last_keys)
    kept = _kept(repo._decode_cache, [k for k in first_keys if k not in shared])
    assert kept == sorted(kept)
    assert kept.count(True) < kept.count(False)


def test_an_entry_heavier_than_the_budget_is_not_kept() -> None:
    cache = DecodeCache(max_bytes=100)
    assert cache.get_or_decode("/a", "d1", lambda: "a", lambda: 60) == "a"
    assert cache.get_or_decode("/b", "d2", lambda: "b", lambda: 101) == "b"
    assert cache.weight_of("/b", "d2") is None
    assert cache.weight_of("/a", "d1") == 60
    assert cache.get_or_decode("/b", "d2", lambda: "again", lambda: 101) == "again"
    assert cache.misses == 3


def test_regression_a_derived_show_keeps_the_seeds_after_the_loaded_one_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _repository(TINY_BUDGET)
    loading = open_workspace(repo, _show_id(0))
    loaded = load_show(loading)
    edited = _one_spot_edit(loaded, -42.0)
    del loaded, loading
    gc.collect()
    assert repo._decode_cache.seeded_nbytes > TINY_BUDGET
    lookup = DecodeCache.get_or_decode

    def collecting(
        self: DecodeCache,
        path: str,
        digest: str,
        decode: Callable[[], object],
        weight: Callable[[], int | None] | None = None,
    ) -> object:
        gc.collect()
        return lookup(self, path, digest, decode, weight)

    monkeypatch.setattr(DecodeCache, "get_or_decode", collecting)
    before = repo._decode_cache.misses
    saved = save_show(open_workspace(repo, _show_id(0)), edited, AT + STEP)
    assert saved.changed == (f"/sets/{EDITED_SET}/drill.json",)
    assert repo._decode_cache.misses - before <= SAVE_DECODES
    monkeypatch.undo()
    del edited
    gc.collect()
    assert repo._decode_cache.seeded_nbytes == 0


@pytest.mark.parametrize(
    "model", [Show, Set, Form, TransitionSpec, Sheet, Timeline, Cast], ids=lambda m: m.__name__
)
def test_seeded_document_models_take_weak_references(model: type[object]) -> None:
    show = seeded_show(1, SPOTS, SETS)
    instances: dict[type[object], object] = {
        Show: show,
        Set: show.sets[0],
        Form: next(iter(show.forms.values())),
        TransitionSpec: show.transitions[0],
        Sheet: show.sheet,
        Timeline: show.timeline,
        Cast: show.cast,
    }
    instance = instances[model]
    assert isinstance(instance, model)
    assert weakref.ref(instance)() is instance


class _Document:
    """Stands for a decoded model: an object weak references can hold."""


def _no_documents() -> tuple[_Document, ...]:
    return ()


def test_regression_a_seeded_tuple_with_one_element_freed_is_a_miss() -> None:
    cache = DecodeCache()
    forms = (_Document(), _Document(), _Document())
    cache.seed([("/sets/1/forms.json", "d1", forms, 30)])
    kept = forms[0], forms[2]
    assert cache.get_or_decode("/sets/1/forms.json", "d1", _no_documents) == forms
    del forms
    gc.collect()
    assert cache.get_or_decode("/sets/1/forms.json", "d1", lambda: "decoded") == "decoded"
    assert cache.misses == 1
    del kept


def test_regression_seeding_one_key_twice_in_one_call_keeps_the_first() -> None:
    cache = DecodeCache()
    first, second = _Document(), _Document()
    cache.seed([("/show/sheet.json", "d1", first, 10), ("/show/sheet.json", "d1", second, 10)])
    assert cache.get_or_decode("/show/sheet.json", "d1", lambda: None) is first
    assert cache.seeded_nbytes == 10
