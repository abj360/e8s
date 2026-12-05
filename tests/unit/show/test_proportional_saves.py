#!/usr/bin/env python3

"""
test_proportional_saves.py --- counts the work a one-spot save does, which must not grow with the
number of sets

Each test stores a seeded show, loads it through a workspace, moves one spot and saves, counting
calls into the passes that once walked the whole show. The same bound must hold at 12 and at 120
sets: the counts follow the documents the save changes, not the show.

Contains:
    test_regression_commit_check_decodes_only_the_changed_sets: counts decoded documents and
        whole-show checks in the commit check of a one-spot save
    test_regression_save_encodes_and_checks_only_the_changed_sets: counts the whole-show
        listings, document groups probed, tree migrations and form checks of a one-spot save
    test_regression_commit_check_reads_only_the_changed_folders: counts the paths whose set keys
        the folder checks read in the commit of a one-spot save
    test_regression_consecutive_saves_without_a_reload_stay_proportional: counts each of three
        saves of a show loaded once and edited between saves, whole-show lookup tables included
    test_regression_repository_keeps_folder_indexes_of_a_bounded_number_of_shows: checks the
        repository drops the least recently committed show's folder index past the bound
"""

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from functools import wraps

import pytest

from e8s.show import (
    encode_cache,
    files,
    integrity,
    save_delta,
    set_folder_checks,
    show_io,
    storable,
)
from e8s.show.decode_cache import DecodeCache
from e8s.show.document_repository import FOLDER_INDEXES
from e8s.show.memory_backend import InMemoryRepository
from e8s.show.models import ShowLookup
from e8s.show.show_io import load_show, save_show
from e8s.show.workspace import open_workspace
from tests.fixtures.generators import seeded_show
from tests.fixtures.reopened_saves import moved_spot

AT = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
STEP = timedelta(minutes=1)
SHOW_ID = "proportional"
SEED = 11
SIZES = [(6, 12), (40, 120)]
EDITED_SET = "7"
# One set edited per save, a different one each time, so every save changes one document.
CONSECUTIVE_SETS = ("7", "5", "3")
# Per changed set: its new set.json entry and its forms in the commit check, and its base set.json
# entry in the stale-form check of the save. Besides them: show.json's format check, and show.json
# read once for the base's set keys.
DECODES_PER_CHANGED_SET = 3
EXTRA_DECODES = 2
# A seeded show stores one form per group on a set, and has four groups.
FORMS_PER_SET = 4
# Each written, added or removed path names at most two set keys, read at most twice.
KEY_READS_PER_CHANGED = 4


@contextmanager
def _counting(
    monkeypatch: pytest.MonkeyPatch, targets: dict[str, tuple[object, str]]
) -> Iterator[Counter[str]]:
    """Counts the calls of each named attribute while the context is open."""
    counts: Counter[str] = Counter()
    for name, (owner, attribute) in targets.items():
        original = getattr(owner, attribute)

        def counted(
            *args: object,
            _name: str = name,
            _original: Callable[..., object] = original,
            **kwargs: object,
        ) -> object:
            counts[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(owner, attribute, wraps(original)(counted))
    yield counts
    monkeypatch.undo()


def _targets() -> dict[str, tuple[object, str]]:
    """Names the calls the tests count."""
    return {
        "get_or_decode": (DecodeCache, "get_or_decode"),
        "decode_show": (integrity, "decode_show"),
        "require_storable": (integrity, "require_storable"),
        "require_no_orphans": (integrity, "_require_no_orphans"),
        "show_changes": (show_io, "show_changes"),
        "group_probes": (encode_cache, "group_probes"),
        "migration_changes": (files, "migration_changes"),
        "form_faults": (storable, "_fault"),
        "form_faults_from_base": (save_delta, "fault"),
        "set_keys_in": (set_folder_checks, "set_keys_in"),
        "show_lookups": (ShowLookup, "_unchecked"),
    }


def _one_spot_save(spots: int, sets: int, monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    """Stores a seeded show, loads it, moves one spot and counts the calls the save makes."""
    repo = InMemoryRepository()
    save_show(open_workspace(repo, SHOW_ID), seeded_show(SEED, spots, sets), AT)
    ws = open_workspace(repo, SHOW_ID)
    loaded = load_show(ws)
    edited = moved_spot(loaded, EDITED_SET)
    with _counting(monkeypatch, _targets()) as counts:
        saved = save_show(ws, edited, AT + STEP)
    counts["changed"] = len(saved.changed)
    return counts


@pytest.mark.parametrize(("spots", "sets"), SIZES)
def test_regression_commit_check_decodes_only_the_changed_sets(
    spots: int, sets: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts = _one_spot_save(spots, sets, monkeypatch)
    assert counts["changed"] == 1
    assert counts["decode_show"] == 0
    assert counts["require_storable"] == 0
    assert counts["require_no_orphans"] == 0
    assert counts["get_or_decode"] <= DECODES_PER_CHANGED_SET * counts["changed"] + EXTRA_DECODES


@pytest.mark.parametrize(("spots", "sets"), SIZES)
def test_regression_save_encodes_and_checks_only_the_changed_sets(
    spots: int, sets: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts = _one_spot_save(spots, sets, monkeypatch)
    assert counts["changed"] == 1
    assert counts["show_changes"] == 0
    assert counts["group_probes"] == 0
    assert counts["migration_changes"] == 0
    checked = counts["form_faults"] + counts["form_faults_from_base"]
    assert checked <= FORMS_PER_SET * counts["changed"]


@pytest.mark.parametrize(("spots", "sets"), SIZES)
def test_regression_commit_check_reads_only_the_changed_folders(
    spots: int, sets: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts = _one_spot_save(spots, sets, monkeypatch)
    assert counts["changed"] == 1
    assert counts["set_keys_in"] <= KEY_READS_PER_CHANGED * counts["changed"]


def _consecutive_saves(
    spots: int, sets: int, monkeypatch: pytest.MonkeyPatch
) -> list[Counter[str]]:
    """Loads a seeded show once and saves it after each of three one-spot edits, counting each."""
    repo = InMemoryRepository()
    save_show(open_workspace(repo, SHOW_ID), seeded_show(SEED, spots, sets), AT)
    ws = open_workspace(repo, SHOW_ID)
    show = load_show(ws)
    counted: list[Counter[str]] = []
    for step, set_id in enumerate(CONSECUTIVE_SETS, start=1):
        edited = moved_spot(show, set_id)
        with _counting(monkeypatch, _targets()) as counts:
            saved = save_show(ws, edited, AT + step * STEP)
        counts["changed"] = len(saved.changed)
        counted.append(counts)
        show = edited.replace(revision=saved.id)
    return counted


@pytest.mark.parametrize(("spots", "sets"), SIZES)
def test_regression_consecutive_saves_without_a_reload_stay_proportional(
    spots: int, sets: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    for counts in _consecutive_saves(spots, sets, monkeypatch):
        assert counts["changed"] == 1
        assert counts["decode_show"] == 0
        assert counts["show_changes"] == 0
        assert counts["group_probes"] == 0
        assert counts["require_storable"] == 0
        assert counts["show_lookups"] == 0
        assert (
            counts["get_or_decode"] <= DECODES_PER_CHANGED_SET * counts["changed"] + EXTRA_DECODES
        )


def test_regression_repository_keeps_folder_indexes_of_a_bounded_number_of_shows() -> None:
    repo = InMemoryRepository()
    for n in range(FOLDER_INDEXES + 2):
        repo.transaction(f"show_{n}", {"/renders/a.txt": b"x"}, expected_revision="", at=AT)
    assert len(repo._folder_indexes) == FOLDER_INDEXES
