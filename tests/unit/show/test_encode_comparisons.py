#!/usr/bin/env python3

"""
test_encode_comparisons.py --- bounds what a leaking comparison hook keeps alive while saving

The storage fuzz job's comparison hook keeps every comparison's result alive. Bools cost nothing,
but an elementwise array comparison on every dumped document piled up arrays until a fuzz target
ran out of memory, so encoding and saving must make no comparison that returns anything else.

Contains:
    test_regression_encoding_and_saving_keep_no_comparison_result_alive: encodes, compares
        through an encode cache and saves a show after repeated edits with every comparison of
        the storage and core modules routed through a hook that keeps non-bool results, which
        stays empty and leaves the encodings unchanged
"""

from datetime import UTC, datetime, timedelta

import pytest

from e8s.choreo.models import PlacementPatch
from e8s.show.documents import encode_show
from e8s.show.encode_cache import EncodeCache
from e8s.show.integrity import blob_digest
from e8s.show.memory_backend import InMemoryRepository
from e8s.show.models import Show
from e8s.show.show_io import load_show, save_show
from e8s.show.workspace import open_workspace
from tests.fixtures.generators import seeded_show
from tests.fixtures.kept_comparisons import keep_comparison_results

SEED = 11
SPOTS = 6
SETS = 4
ROUNDS = 12
ROUTED_MODULES = ("e8s.show.", "e8s.core.")
AT = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
STEP = timedelta(seconds=1)


def _edits(show: Show) -> list[Show]:
    """Returns ROUNDS shows, each moving one spot of one set further than the last."""
    entity = show.cast.ids()[0]
    edited = []
    for step in range(ROUNDS):
        index = step % len(show.sets)
        moved = show.sets[index].with_placements(
            {entity: PlacementPatch(x=float(step))}, force=True
        )
        show = show.replace(sets=(*show.sets[:index], moved, *show.sets[index + 1 :]))
        edited.append(show)
    return edited


def test_regression_encoding_and_saving_keep_no_comparison_result_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shows = _edits(seeded_show(SEED, SPOTS, SETS))
    expected = [encode_show(show) for show in shows]
    hook = keep_comparison_results(monkeypatch, ROUTED_MODULES)
    cache = EncodeCache()
    ws = open_workspace(InMemoryRepository(), "kept")
    stored: dict[str, bytes] = {}
    revision = ""
    for step, (show, documents) in enumerate(zip(shows, expected, strict=True)):
        assert encode_show(show) == documents
        digests = {path: blob_digest(raw) for path, raw in stored.items()}
        cache.changed(show, digests)
        revision = save_show(ws, show.replace(revision=revision), AT + step * STEP).id
        stored = documents
    assert load_show(ws).sets == shows[-1].sets
    assert hook.compared > 0
    assert hook.results == []
