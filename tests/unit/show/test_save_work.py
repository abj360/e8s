#!/usr/bin/env python3

"""
test_save_work.py --- counts the work of a one-spot save, which must not grow with the show

Each test loads a saved show through a fresh workspace, moves one spot and saves, at two show
sizes, on both backends. Work is counted, not timed: documents encoded through the encoder's
entry points and documents written.

Contains:
    test_regression_one_spot_save_encodes_only_the_changed_documents: encodes and writes only the
        edited set's documents at either size, its base version checked by cached digest
    test_regression_one_spot_save_lists_set_ids_a_few_times: Show.set_ids runs a few times per
        save, not once per form, through the loading workspace and through another
    test_regression_one_spot_save_rechecks_no_unchanged_path_rows: the commit check validates
        the whole show without walking the rows of transitions it already checked
    test_regression_one_spot_save_reads_spots_only_of_forms_in_changed_sets: the stale-form
        check reads a form's spots only where the save changes its set
    test_regression_canonical_check_builds_only_the_groups_of_replaced_documents: the check that
        the base documents a save replaces are canonical, run once by a workspace that did not
        load the base, builds only their document groups
    test_regression_one_spot_save_builds_only_the_groups_it_encodes: a cached group is looked up
        by its key and sources, so a save builds the edited set's group and show-level ones only
    test_regression_commit_check_walks_members_only_of_forms_it_decodes: the commit check finds
        each unchanged form's repeated-member answer cached on the form
    test_regression_commit_check_walks_placements_only_of_sets_it_decodes: each unchanged set
        remembers the cast it passed against, so the cast check walks only the decoded set
"""

import inspect
from collections.abc import Callable, Collection, ItemsView, Mapping
from datetime import UTC, datetime, timedelta
from functools import cached_property
from pathlib import Path

import pytest

from e8s.choreo.form_models import Form
from e8s.choreo.models import PlacementPatch
from e8s.choreo.path_models import PathRow
from e8s.core.identity_memo import IdentityMemo
from e8s.core.readonly import ReadOnlyMap
from e8s.show import document_grouping, encode_cache
from e8s.show.document_paths import role_docs, set_doc
from e8s.show.file_repository import FileRepository
from e8s.show.memory_backend import InMemoryRepository
from e8s.show.models import Show
from e8s.show.set_keys import set_key
from e8s.show.show_io import load_show, save_show
from e8s.show.storage import Repository
from e8s.show.workspace import Workspace, open_workspace
from tests.fixtures.generators import seeded_show

SHOW_ID = "work_show"
AT = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
STEP = timedelta(seconds=1)
SEED = 7
SPOTS = 8
SIZES = (40, 160)
EDITED_SET = 3
EDIT_X = -3.0
BACKENDS = ("memory", "files")
MAX_SET_ID_LISTS = 6
MAX_ROW_WALKS = 2
MAX_CANONICAL_GROUPS = 2
GROUP_BUILDERS = ("_set_group", "_forms_group", "_transition_group", "_model_group", "_show_group")
SHOW_LEVEL_GROUPS = 4
MAX_CAST_WALKS = 2
LOADING = "loading"
OTHER = "other"


class Counter:
    """Counts calls by name.

    Attributes:
        calls: Name to number of calls so far.
    """

    def __init__(self) -> None:
        self.calls: dict[str, int] = {}

    def wrap[**P, R](self, name: str, function: Callable[P, R]) -> Callable[P, R]:
        """Returns `function` counting each call under `name`."""

        def counted(*args: P.args, **kwargs: P.kwargs) -> R:
            self.calls[name] = self.calls.get(name, 0) + 1
            return function(*args, **kwargs)

        return counted

    def reset(self) -> None:
        """Forgets every count so far."""
        self.calls.clear()


@pytest.fixture
def counter(monkeypatch: pytest.MonkeyPatch) -> Counter:
    """Counts every document the encoder writes, whatever path asks for it."""
    counts = Counter()
    for name in ("dump_dumped_json", "dump_show_doc"):
        encoder = getattr(document_grouping, name)
        monkeypatch.setattr(document_grouping, name, counts.wrap("encodes", encoder))
    return counts


@pytest.fixture(scope="module", params=SIZES, ids=[f"{SPOTS}x{n}" for n in SIZES])
def sized_show(request: pytest.FixtureRequest) -> Show:
    sets: int = request.param
    return seeded_show(SEED, SPOTS, sets)


def _repository(backend: str, root: Path) -> Repository:
    return FileRepository(root) if backend == "files" else InMemoryRepository()


def _one_spot_edit(show: Show) -> Show:
    entity = show.cast.ids()[0]
    edited = show.sets[EDITED_SET].with_placements({entity: PlacementPatch(x=EDIT_X)}, force=True)
    return show.replace(sets=(*show.sets[:EDITED_SET], edited, *show.sets[EDITED_SET + 1 :]))


def _edited_documents(show: Show) -> set[str]:
    folder = set_key(show.sets[EDITED_SET])
    return {set_doc(folder), *role_docs(folder)}


def _saved_and_edited(
    backend: str, show: Show, root: Path, *, through: str = LOADING
) -> tuple[Workspace, Show]:
    """Saves a show, loads it through a fresh workspace and moves one spot.

    Args:
        backend: Repository backend.
        show: Show to save first.
        root: Folder of a file repository.
        through: LOADING saves through the workspace that loaded the show, which lists the
            save's changes from it; OTHER saves through a workspace that loaded nothing, which
            lists them over the whole show.

    Returns:
        ws: The workspace to save through.
        edited: The loaded show with one spot moved.
    """
    repo = _repository(backend, root)
    save_show(open_workspace(repo, SHOW_ID), show, AT)
    ws = open_workspace(repo, SHOW_ID)
    edited = _one_spot_edit(load_show(ws))
    return (ws if through == LOADING else open_workspace(repo, SHOW_ID)), edited


@pytest.mark.parametrize("backend", BACKENDS)
def test_regression_one_spot_save_encodes_only_the_changed_documents(
    backend: str, sized_show: Show, counter: Counter, tmp_path: Path
) -> None:
    ws, edited = _saved_and_edited(backend, sized_show, tmp_path)
    counter.reset()
    revision = save_show(ws, edited, AT + STEP)
    changed = _edited_documents(sized_show)
    assert set(revision.changed) <= changed
    assert revision.changed
    assert counter.calls["encodes"] <= len(changed)


@pytest.mark.parametrize("through", [LOADING, OTHER])
@pytest.mark.parametrize("backend", BACKENDS)
def test_regression_one_spot_save_lists_set_ids_a_few_times(
    backend: str,
    through: str,
    sized_show: Show,
    counter: Counter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, edited = _saved_and_edited(backend, sized_show, tmp_path, through=through)
    monkeypatch.setattr(Show, "set_ids", counter.wrap("set_ids", Show.set_ids))
    save_show(ws, edited, AT + STEP)
    assert counter.calls.get("set_ids", 0) <= MAX_SET_ID_LISTS


@pytest.mark.parametrize("backend", BACKENDS)
def test_regression_one_spot_save_rechecks_no_unchanged_path_rows(
    backend: str,
    sized_show: Show,
    counter: Counter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, edited = _saved_and_edited(backend, sized_show, tmp_path)
    assert any(spec.rows for spec in edited.transitions)
    items = ReadOnlyMap.items

    def counted_items[K, V](mapping: ReadOnlyMap[K, V]) -> ItemsView[K, V]:
        if isinstance(next(iter(mapping.values()), None), PathRow):
            counter.calls["row walks"] = counter.calls.get("row walks", 0) + 1
        return items(mapping)

    monkeypatch.setattr(ReadOnlyMap, "items", counted_items)
    save_show(ws, edited, AT + STEP)
    assert counter.calls.get("row walks", 0) <= MAX_ROW_WALKS


@pytest.mark.parametrize("backend", BACKENDS)
def test_regression_one_spot_save_reads_spots_only_of_forms_in_changed_sets(
    backend: str,
    sized_show: Show,
    counter: Counter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, edited = _saved_and_edited(backend, sized_show, tmp_path)
    spots = inspect.getattr_static(Form, "spots")
    assert isinstance(spots, property)
    assert spots.fget is not None
    monkeypatch.setattr(Form, "spots", property(counter.wrap("spots", spots.fget)))
    save_show(ws, edited, AT + STEP)
    assert counter.calls.get("spots", 0) <= len(edited.sets[EDITED_SET].forms)


@pytest.mark.parametrize("backend", BACKENDS)
def test_regression_canonical_check_builds_only_the_groups_of_replaced_documents(
    backend: str,
    sized_show: Show,
    counter: Counter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, edited = _saved_and_edited(backend, sized_show, tmp_path, through=OTHER)
    changed = encode_cache.EncodeCache.changed
    named: list[bool] = []

    def counted_changed(
        cache: encode_cache.EncodeCache,
        show: Show,
        stored: Mapping[str, str],
        *,
        only: Collection[str] | None = None,
    ) -> encode_cache.ShowEncoding:
        named.append(only is not None)
        if only is not None:
            counter.calls["canonical checks"] = counter.calls.get("canonical checks", 0) + 1
        try:
            return changed(cache, show, stored, only=only)
        finally:
            named.pop()

    def counting[**P, R](function: Callable[P, R]) -> Callable[P, R]:
        def counted(*args: P.args, **kwargs: P.kwargs) -> R:
            if named and named[-1]:
                counter.calls["groups"] = counter.calls.get("groups", 0) + 1
            return function(*args, **kwargs)

        return counted

    monkeypatch.setattr(encode_cache.EncodeCache, "changed", counted_changed)
    for name in GROUP_BUILDERS:
        monkeypatch.setattr(document_grouping, name, counting(getattr(document_grouping, name)))
    save_show(ws, edited, AT + STEP)
    assert counter.calls.get("canonical checks", 0) == 1
    assert counter.calls.get("groups", 0) <= MAX_CANONICAL_GROUPS


@pytest.mark.parametrize("backend", BACKENDS)
def test_regression_one_spot_save_builds_only_the_groups_it_encodes(
    backend: str,
    sized_show: Show,
    counter: Counter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, edited = _saved_and_edited(backend, sized_show, tmp_path)
    for name in GROUP_BUILDERS:
        builder = getattr(document_grouping, name)
        monkeypatch.setattr(document_grouping, name, counter.wrap("groups", builder))
    save_show(ws, edited, AT + STEP)
    assert counter.calls["groups"] <= SHOW_LEVEL_GROUPS + 1


def _counted_memo(owner: type, name: str, counter: Counter, label: str) -> cached_property[bool]:
    """Returns a class's cached_property `name` counting each computation under `label`."""
    memo = inspect.getattr_static(owner, name)
    assert isinstance(memo, cached_property)
    counted: cached_property[bool] = cached_property(counter.wrap(label, memo.func))
    counted.__set_name__(owner, name)
    return counted


@pytest.mark.parametrize("backend", BACKENDS)
def test_regression_commit_check_walks_members_only_of_forms_it_decodes(
    backend: str,
    sized_show: Show,
    counter: Counter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _repository(backend, tmp_path)
    save_show(open_workspace(repo, SHOW_ID), sized_show, AT)
    counted = _counted_memo(Form, "_has_unique_members", counter, "member walks")
    monkeypatch.setattr(Form, "_has_unique_members", counted)
    ws = open_workspace(repo, SHOW_ID)
    edited = _one_spot_edit(load_show(ws))
    assert counter.calls["member walks"] >= len(sized_show.forms)
    counter.reset()
    save_show(ws, edited, AT + STEP)
    assert counter.calls.get("member walks", 0) <= len(edited.sets[EDITED_SET].forms)


@pytest.mark.parametrize("backend", BACKENDS)
def test_regression_commit_check_walks_placements_only_of_sets_it_decodes(
    backend: str,
    sized_show: Show,
    counter: Counter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _repository(backend, tmp_path)
    save_show(open_workspace(repo, SHOW_ID), sized_show, AT)
    holds = IdentityMemo.holds

    def counted_holds(memo: IdentityMemo, other: object) -> bool:
        is_held = holds(memo, other)
        if not is_held:
            counter.calls["cast walks"] = counter.calls.get("cast walks", 0) + 1
        return is_held

    monkeypatch.setattr(IdentityMemo, "holds", counted_holds)
    ws = open_workspace(repo, SHOW_ID)
    edited = _one_spot_edit(load_show(ws))
    assert counter.calls["cast walks"] >= len(sized_show.sets)
    counter.reset()
    save_show(ws, edited, AT + STEP)
    assert counter.calls.get("cast walks", 0) <= MAX_CAST_WALKS
