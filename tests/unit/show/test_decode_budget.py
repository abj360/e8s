#!/usr/bin/env python3

"""
test_decode_budget.py --- tests that a repository's decode cache keeps at most its byte budget

Contains:
    test_regression_loaded_and_dropped_shows_stay_within_the_byte_budget(): loads and drops
        several shows on one repository and checks the estimated and the traced bytes the
        decode cache keeps
    test_the_show_loaded_last_is_kept_whole(): checks that the least recently loaded show
        leaves first, its earliest read documents before its later ones
    test_a_show_over_the_budget_decodes_cold_on_its_first_save(): checks that a show the budget
        cannot hold is still saved, decoding the documents that left
    test_an_entry_heavier_than_the_budget_is_not_kept(): checks that one entry over the whole
        budget decodes again instead of emptying the cache
"""

import gc
import tracemalloc
from datetime import UTC, datetime, timedelta

from e8s.core.ids import SetId
from e8s.show.changes import apply_change
from e8s.show.collab_models import PlacementOp
from e8s.show.decode_cache import DecodeCache
from e8s.show.encode_cache import EncodeCache
from e8s.show.memory_backend import InMemoryRepository
from e8s.show.models import Show
from e8s.show.show_io import load_show, save_show
from e8s.show.workspace import Workspace, open_workspace
from tests.fixtures.generators import seeded_show

AT = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
STEP = timedelta(minutes=1)
SPOTS = 6
SETS = 20
SHOWS = 4
# One 6 x 20 show is estimated at about 0.8 MiB, so the budget holds one show, never two.
BUDGET = 2**20
# Estimates err high for the documents themselves; keys and the cache's own records are not
# estimated.
TRACED_TOLERANCE = 1.25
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


def _loaded(repo: InMemoryRepository, n: int) -> Workspace:
    ws = open_workspace(repo, _show_id(n))
    load_show(ws)
    return ws


def _keys(ws: Workspace) -> list[tuple[str, str]]:
    """Lists the cache keys a workspace's decode of its revision read, in the order it read them."""
    return [(path, key) for path, key, *_ in ws._decoded_documents(ws.revision)]


def _kept(cache: DecodeCache, keys: list[tuple[str, str]]) -> list[bool]:
    return [cache.weight_of(path, key) is not None for path, key in keys]


def _decode_cache_bytes(repo: InMemoryRepository) -> int:
    """Returns the traced bytes freed by emptying the decode cache once nothing else holds shows."""
    repo._encode_cache = EncodeCache()
    gc.collect()
    held = tracemalloc.get_traced_memory()[0]
    repo._decode_cache = DecodeCache(max_bytes=BUDGET)
    gc.collect()
    return held - tracemalloc.get_traced_memory()[0]


def _one_spot_edit(show: Show) -> Show:
    spot = show.cast.ids()[0]
    stored = next(p for p in show.set(EDITED_SET).placements if p.entity == spot)
    moved = PlacementOp(set_id=SetId(EDITED_SET), placement=stored.replace(x=-42.0))
    return apply_change(show, [moved], force=True)


def test_regression_loaded_and_dropped_shows_stay_within_the_byte_budget() -> None:
    repo = _repository(BUDGET)
    tracemalloc.start()
    try:
        for n in range(SHOWS):
            _loaded(repo, n)
            assert 0 < repo._decode_cache.nbytes <= BUDGET
        gc.collect()
        traced = _decode_cache_bytes(repo)
    finally:
        tracemalloc.stop()
    assert 0 < traced <= BUDGET * TRACED_TOLERANCE


def test_the_show_loaded_last_is_kept_whole() -> None:
    repo = _repository(BUDGET)
    first = _loaded(repo, 0)
    last = _loaded(repo, 1)
    assert all(_kept(repo._decode_cache, _keys(last)))
    shared = set(_keys(last))
    kept = _kept(repo._decode_cache, [k for k in _keys(first) if k not in shared])
    assert kept == sorted(kept)
    assert kept.count(True) < kept.count(False)


def test_a_show_over_the_budget_decodes_cold_on_its_first_save() -> None:
    small = BUDGET // 8
    repo = _repository(small)
    ws = _loaded(repo, 0)
    entries = len(ws._decoded_documents(ws.revision))
    before = repo._decode_cache.misses
    saved = save_show(ws, _one_spot_edit(load_show(ws)), AT + STEP)
    assert saved.changed == (f"/sets/{EDITED_SET}/drill.json",)
    assert repo._decode_cache.misses - before > entries // 2
    assert repo._decode_cache.nbytes <= small


def test_an_entry_heavier_than_the_budget_is_not_kept() -> None:
    cache = DecodeCache(max_bytes=100)
    cache.seed([("/a", "d1", "a", 60)])
    assert cache.get_or_decode("/b", "d2", lambda: "b", lambda: 101) == "b"
    assert cache.weight_of("/b", "d2") is None
    assert cache.weight_of("/a", "d1") == 60
    assert cache.get_or_decode("/b", "d2", lambda: "again", lambda: 101) == "again"
    assert cache.misses == 2
