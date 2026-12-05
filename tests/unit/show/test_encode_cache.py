#!/usr/bin/env python3

"""
test_encode_cache.py --- tests that saves encode only the documents whose sources changed

Contains:
    test_one_spot_save_encodes_only_the_edited_set_documents: a saved show edited at one spot
        encodes the edited set's set and role documents and nothing else, show.json included
    test_put_show_encodes_through_the_repository_cache: put_show reuses the cache save_show filled
    test_cache_never_returns_bytes_for_a_reused_identity: fresh sets made and dropped one after
        another always encode to their own bytes, with and without eviction
    test_cache_holds_no_source_alive: a cached set is freed with its show, and its entry leaves
    test_cache_tells_colliding_identities_apart: with every identity forced equal, each group is
        still matched only to the very objects it was cached from
    test_changing_one_source_encodes_only_its_documents: a new form, transition, sheet, timeline,
        cast or set order encodes exactly its own document, equal to a fresh encode
    test_cache_stays_under_its_group_cap: evicts least recently used groups to stay within the cap
    test_cache_keeps_few_show_doc_entries: show.json entries, which hold their sources, stay
        within their own cap
    test_group_bound_holds_several_shows_at_the_caps: a show has at most 4 + 3 x sets groups,
        and the default bound holds several shows of MAX_SETS sets
    test_a_document_whose_stored_digest_differs_is_encoded: a cached group still encodes when
        the tree to compare with stores other bytes
    test_checked_contents_stay_under_the_group_cap: seeding past the cap forgets the oldest
        checked contents, so seeding them again encodes
    test_normalizing_check_finds_the_same_documents_with_and_without_a_cache: a non-canonical
        stored document is found by digest through a seeded cache and by bytes without one
    test_regression_seeding_reads_the_forms_document_a_set_is_relisted_from: a set whose
        stored documents are unchanged but whose forms document adds a form decodes relisted,
        so its checked content cannot vouch for it
    test_regression_restoring_a_set_loaded_from_an_older_revision_is_saved: a set taken from
        load_show_at of an older revision and put back into the head show lands as a new
        revision whose tree equals a fresh encode
    test_encode_documents_returns_only_the_named_documents: picks documents out of their groups
    test_each_probe_names_the_key_and_sources_of_the_group_it_builds: a probe's key and
        sources are the built group's, for every kind of group, whole or named paths only
    test_loaded_show_edited_at_one_spot_encodes_only_the_edited_set_documents: a show loaded
        through a fresh workspace and edited at one spot encodes only that set's documents,
        saved through that workspace or another, which reads the documents the load decoded
    test_a_second_load_seeds_by_content_without_encoding: a fresh decode of checked documents,
        through a repository whose decode cache holds no seed, is seeded with no encode
    test_regression_seeding_never_stores_bytes_a_decoded_spec_does_not_encode_to: paths whose
        stored counts differ from the destination set's, before and after their content was
        checked, still encode to the decoded show's own bytes
    test_regression_seeding_skips_documents_that_do_not_encode_back: a stored document that is
        not the canonical encoding of what it decodes to is left to the next save
"""

import gc
import json
import weakref
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta

import pytest

from e8s.choreo.form_ops import edit
from e8s.choreo.models import PlacementPatch
from e8s.core.caps import MAX_SETS
from e8s.show import document_grouping
from e8s.show.decode_cache import DecodeCache
from e8s.show.document_grouping import MAX_SHOW_GROUPS, document_groups, group_probes
from e8s.show.document_paths import SHEET_DOC, forms_doc, paths_doc, role_docs, set_doc
from e8s.show.document_repository import encode_cache_of
from e8s.show.documents import decode_show, dump_json, encode_documents, encode_show
from e8s.show.encode_cache import ENCODE_CACHE_GROUPS, SHOW_DOC_ENTRIES, EncodeCache
from e8s.show.integrity import LazyBlobs, blob_digest
from e8s.show.memory_backend import InMemoryRepository
from e8s.show.models import Show
from e8s.show.set_keys import set_key
from e8s.show.show_io import load_show, load_show_at, save_show
from e8s.show.workspace import _normalizing_changes, open_workspace
from tests.fixtures.generators import seeded_show

SHOW_ID = "encoded_show"
AT = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)
STEP = timedelta(seconds=1)
SEED = 5
SPOTS = 8
SETS = 6
EDITED_SET = 2
ROUNDS = 40
SMALL_CAP_GROUPS = 8
GROUP = "brass"
SHOWS_AT_THE_CAPS = 4


def _one_spot_edit(show: Show, x: float) -> Show:
    entity = show.cast.ids()[0]
    edited = show.sets[EDITED_SET].with_placements({entity: PlacementPatch(x=x)}, force=True)
    return show.replace(sets=(*show.sets[:EDITED_SET], edited, *show.sets[EDITED_SET + 1 :]))


def _repository_cache(repo: InMemoryRepository) -> EncodeCache:
    cache = encode_cache_of(repo)
    assert cache is not None
    return cache


def _digests(docs: Mapping[str, bytes]) -> dict[str, str]:
    return {path: blob_digest(raw) for path, raw in docs.items()}


def _rebuilt(cache: EncodeCache, show: Show, stored: Mapping[str, bytes]) -> dict[str, bytes]:
    """Returns the documents a save would leave: the changed bytes over the unchanged stored."""
    encoding = cache.changed(show, _digests(stored))
    return {
        path: encoding.changed[path] if path in encoding.changed else stored[path]
        for path in encoding.paths
    }


def _edited_set_documents(show: Show) -> set[str]:
    folder = set_key(show.sets[EDITED_SET])
    return {set_doc(folder), *role_docs(folder)}


def test_one_spot_save_encodes_only_the_edited_set_documents() -> None:
    repo = InMemoryRepository()
    ws = open_workspace(repo, SHOW_ID)
    show = seeded_show(SEED, SPOTS, SETS)
    saved = save_show(ws, show, AT)
    cache = _repository_cache(repo)
    before = cache.misses
    edited = _one_spot_edit(show, -1.0).replace(revision=saved.id)
    revision = save_show(ws, edited, AT + STEP)
    assert cache.misses - before == len(_edited_set_documents(show))
    assert set(revision.changed) <= _edited_set_documents(show)
    assert revision.changed


def test_put_show_encodes_through_the_repository_cache() -> None:
    repo = InMemoryRepository()
    show = seeded_show(SEED, SPOTS, SETS)
    saved = repo.put_show(SHOW_ID, show, expected_revision="", at=AT)
    cache = _repository_cache(repo)
    before = cache.misses
    repo.put_show(SHOW_ID, _one_spot_edit(show, -1.0), expected_revision=saved.id, at=AT + STEP)
    assert cache.misses - before == len(_edited_set_documents(show))


@pytest.mark.parametrize("cap", [None, SMALL_CAP_GROUPS])
def test_cache_never_returns_bytes_for_a_reused_identity(cap: int | None) -> None:
    cache = EncodeCache() if cap is None else EncodeCache(cap)
    base = seeded_show(SEED, SPOTS, SETS)
    stored = encode_show(base)
    for n in range(ROUNDS):
        edited = _one_spot_edit(base, float(n))
        assert _rebuilt(cache, edited, stored) == encode_show(edited)


def test_cache_tells_colliding_identities_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(document_grouping, "id", lambda _: 0, raising=False)
    cache = EncodeCache()
    base = seeded_show(SEED, SPOTS, SETS)
    stored = encode_show(base)
    cache.changed(base, _digests(stored))
    for n in range(ROUNDS):
        edited = _one_spot_edit(base, float(n)).replace(title=f"Title {n}")
        assert _rebuilt(cache, edited, stored) == encode_show(edited)


def test_cache_holds_no_source_alive() -> None:
    show = _one_spot_edit(seeded_show(SEED, SPOTS, SETS), -1.0)
    cache = EncodeCache()
    cache.changed(show, {})
    cached = len(cache)
    edited = weakref.ref(show.sets[EDITED_SET])
    del show
    gc.collect()
    assert edited() is None
    assert len(cache) < cached


def _new_form(show: Show) -> Show:
    form_id = min(show.forms)
    form = show.forms[form_id]
    return show.replace(
        forms={**show.forms, form_id: edit(form, force=True, locked=not form.locked)}
    )


def _new_transition(show: Show) -> Show:
    first, *rest = show.transitions
    return show.replace(transitions=(first.replace(notes="moved"), *rest))


def _new_sheet(show: Show) -> Show:
    return show.replace(sheet=show.sheet.replace(name="Renamed field"))


def _new_timeline(show: Show) -> Show:
    first, *rest = show.timeline.tempos
    tempos = (first.replace(counts_per_minute=first.counts_per_minute + 1.0), *rest)
    return show.replace(timeline=show.timeline.replace(tempos=tempos))


def _new_cast(show: Show) -> Show:
    groups = {**show.cast.groups, GROUP: show.cast.groups[GROUP].replace(name="Horns")}
    return show.replace(cast=show.cast.replace(groups=groups))


def _new_set_order(show: Show) -> Show:
    return show.replace(sets=tuple(reversed(show.sets)), transitions=())


@pytest.mark.parametrize(
    "change",
    [_new_form, _new_transition, _new_sheet, _new_timeline, _new_cast, _new_set_order],
    ids=["forms", "paths", "sheet", "timeline", "cast", "set-order"],
)
def test_changing_one_source_encodes_only_its_documents(change: Callable[[Show], Show]) -> None:
    cache = EncodeCache()
    show = seeded_show(SEED, SPOTS, SETS)
    stored = encode_show(show)
    cache.changed(show, _digests(stored))
    before = cache.misses
    changed = change(show)
    assert _rebuilt(cache, changed, stored) == encode_show(changed)
    assert cache.misses - before == 1


def test_cache_stays_under_its_group_cap() -> None:
    cache = EncodeCache(SMALL_CAP_GROUPS)
    show = seeded_show(SEED, SPOTS, SETS)
    kept = [show]
    for n in range(ROUNDS):
        show = _one_spot_edit(show, float(n))
        kept.append(show)
        cache.changed(show, {})
        assert 0 < len(cache) <= SMALL_CAP_GROUPS + SHOW_DOC_ENTRIES


def test_cache_keeps_few_show_doc_entries() -> None:
    cache = EncodeCache()
    show = seeded_show(SEED, SPOTS, SETS)
    cache.changed(show, {})
    groups = len(cache)
    titles = [show.replace(title=f"Title {n}") for n in range(ROUNDS)]
    for titled in titles:
        cache.changed(titled, {})
    assert len(cache) == groups - 1 + SHOW_DOC_ENTRIES


def test_group_bound_holds_several_shows_at_the_caps() -> None:
    show = seeded_show(SEED, SPOTS, SETS)
    assert len(document_groups(show)) <= 4 + 3 * len(show.sets)
    assert MAX_SHOW_GROUPS == 4 + 3 * MAX_SETS
    assert ENCODE_CACHE_GROUPS >= SHOWS_AT_THE_CAPS * MAX_SHOW_GROUPS


def test_a_document_whose_stored_digest_differs_is_encoded() -> None:
    cache = EncodeCache()
    show = seeded_show(SEED, SPOTS, SETS)
    stored = encode_show(show)
    cache.changed(show, _digests(stored))
    before = cache.misses
    other = {**stored, SHEET_DOC: b"{}\n"}
    encoding = cache.changed(show, _digests(other))
    assert encoding.changed == {SHEET_DOC: stored[SHEET_DOC]}
    assert cache.misses - before == 1


def test_encode_documents_returns_only_the_named_documents() -> None:
    show = seeded_show(SEED, SPOTS, SETS)
    wanted = sorted(_edited_set_documents(show))[:2]
    assert encode_documents(show, wanted) == {p: encode_show(show)[p] for p in wanted}


def _saved_and_loaded(show: Show) -> tuple[InMemoryRepository, Show]:
    repo = InMemoryRepository()
    save_show(open_workspace(repo, SHOW_ID), show, AT)
    return repo, load_show(open_workspace(repo, SHOW_ID))


@pytest.mark.parametrize("is_loading_workspace", [True, False], ids=["same", "other"])
def test_loaded_show_edited_at_one_spot_encodes_only_the_edited_set_documents(
    *, is_loading_workspace: bool
) -> None:
    show = seeded_show(SEED, SPOTS, SETS)
    repo = InMemoryRepository()
    save_show(open_workspace(repo, SHOW_ID), show, AT)
    loading = open_workspace(repo, SHOW_ID)
    loaded = load_show(loading)
    cache = _repository_cache(repo)
    before = cache.misses
    ws = loading if is_loading_workspace else open_workspace(repo, SHOW_ID)
    revision = save_show(ws, _one_spot_edit(loaded, -1.0), AT + STEP)
    assert cache.misses - before == len(_edited_set_documents(show))
    assert set(revision.changed) <= _edited_set_documents(show)
    assert revision.changed


def test_a_second_load_seeds_by_content_without_encoding() -> None:
    repo, first = _saved_and_loaded(seeded_show(SEED, SPOTS, SETS))
    cache = _repository_cache(repo)
    checks, misses = cache.checks, cache.misses
    repo._decode_cache = DecodeCache()
    second = load_show(open_workspace(repo, SHOW_ID))
    assert second.sets[0] is not first.sets[0]
    assert cache.checks == checks
    assert _rebuilt(cache, second, encode_show(first)) == encode_show(second)
    assert cache.misses == misses


def _with_counts(docs: dict[str, bytes], path: str, counts: float) -> dict[str, bytes]:
    body = json.loads(docs[path])
    return {**docs, path: dump_json({**body, "counts": counts})}


def test_regression_seeding_never_stores_bytes_a_decoded_spec_does_not_encode_to() -> None:
    show = seeded_show(SEED, SPOTS, SETS)
    docs = encode_show(show)
    spec = show.transitions[0]
    folder = (set_key(show.set(spec.id[0])), set_key(show.set(spec.id[1])))
    stale = _with_counts(docs, paths_doc(folder), spec.counts + 1.0)
    cache = EncodeCache()
    for stored in (docs, stale, stale):
        decoded = decode_show(stored)
        cache.seed(decoded, stored, _digests(stored))
        assert _rebuilt(cache, decoded, stored) == encode_show(decoded)
    assert decode_show(stale).transitions[0].counts == spec.counts
    retimed = docs | {
        set_doc(folder[1]): _with_counts(docs, set_doc(folder[1]), spec.counts + 1.0)[
            set_doc(folder[1])
        ]
    }
    decoded = decode_show(retimed)
    cache.seed(decoded, retimed, _digests(retimed))
    assert _rebuilt(cache, decoded, retimed) == encode_show(decoded)


def test_regression_seeding_skips_documents_that_do_not_encode_back() -> None:
    show = seeded_show(SEED, SPOTS, SETS)
    docs = encode_show(show)
    reformatted = {**docs, SHEET_DOC: json.dumps(json.loads(docs[SHEET_DOC]), indent=4).encode()}
    decoded = decode_show(reformatted)
    cache = EncodeCache()
    cache.seed(decoded, reformatted, _digests(reformatted))
    before = cache.misses
    assert cache.changed(decoded, _digests(reformatted)).changed == {SHEET_DOC: docs[SHEET_DOC]}
    assert cache.misses - before == 1


def test_checked_contents_stay_under_the_group_cap() -> None:
    docs = encode_show(seeded_show(SEED, SPOTS, SETS))
    digests = _digests(docs)
    for cap, is_rechecked in ((SMALL_CAP_GROUPS, True), (None, False)):
        cache = EncodeCache() if cap is None else EncodeCache(cap)
        first = decode_show(docs)
        cache.seed(first, docs, digests)
        checks = cache.checks
        second = decode_show(docs)
        cache.seed(second, docs, digests)
        assert (cache.checks > checks) is is_rechecked


def test_normalizing_check_finds_the_same_documents_with_and_without_a_cache() -> None:
    docs = encode_show(seeded_show(SEED, SPOTS, SETS))
    reformatted = {**docs, SHEET_DOC: json.dumps(json.loads(docs[SHEET_DOC]), indent=4).encode()}
    digests = _digests(reformatted)
    by_digest = {digest: reformatted[path] for path, digest in digests.items()}
    tree = LazyBlobs(digests, by_digest.__getitem__)
    stored = decode_show(reformatted)
    cache = EncodeCache()
    cache.seed(stored, reformatted, digests)
    before = cache.misses
    expected = {SHEET_DOC: docs[SHEET_DOC]}
    assert _normalizing_changes(stored, tree, list(reformatted), cache) == expected
    assert cache.misses - before == 1
    assert _normalizing_changes(stored, reformatted, list(reformatted)) == expected


def test_regression_restoring_a_set_loaded_from_an_older_revision_is_saved() -> None:
    repo = InMemoryRepository()
    ws = open_workspace(repo, SHOW_ID)
    first = save_show(ws, seeded_show(SEED, SPOTS, SETS), AT)
    second = save_show(ws, _one_spot_edit(load_show(ws), -1.0), AT + STEP)
    gc.collect()
    fresh = open_workspace(repo, SHOW_ID)
    head = load_show(fresh)
    old = load_show_at(fresh, first.id)
    assert old.sets[EDITED_SET] != head.sets[EDITED_SET]
    sets = (*head.sets[:EDITED_SET], old.sets[EDITED_SET], *head.sets[EDITED_SET + 1 :])
    restored = head.replace(sets=sets)
    third = save_show(fresh, restored, AT + 2 * STEP)
    assert third.id != second.id
    tree = fresh.tree_at(third.id)
    assert {path: tree[path] for path in encode_show(restored)} == encode_show(restored)


def test_regression_seeding_reads_the_forms_document_a_set_is_relisted_from() -> None:
    show = seeded_show(SEED, SPOTS, SETS)
    docs = encode_show(show)
    owner = next(current for current in show.sets if current.forms)
    path = forms_doc(set_key(owner))
    forms = json.loads(docs[path])
    relisted = {**docs, path: dump_json([*forms, {**forms[0], "id": "unlisted"}])}
    cache = EncodeCache()
    cache.seed(decode_show(docs), docs, _digests(docs))
    decoded = decode_show(relisted)
    assert "unlisted" in next(s for s in decoded.sets if s.id == owner.id).forms
    cache.seed(decoded, relisted, _digests(relisted))
    assert _rebuilt(cache, decoded, relisted) == encode_show(decoded)


@pytest.mark.parametrize("seed", [1, 7])
def test_each_probe_names_the_key_and_sources_of_the_group_it_builds(seed: int) -> None:
    show = seeded_show(seed, 6, 4)
    named = sorted(encode_show(show))[::3]
    for only in (None, named):
        probes = group_probes(show, only=only)
        kinds = {probe.key[0] for probe in probes if isinstance(probe.key, tuple)}
        assert only is not None or {"set", "forms", "paths"} <= kinds
        for probe in probes:
            group = probe.build()
            assert probe.key == group.key
            assert all(a is b for a, b in zip(probe.sources, group.sources, strict=True))
            assert probe.is_weakly_held is group.is_weakly_held
