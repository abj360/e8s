#!/usr/bin/env python3

"""
test_save_from_base.py --- checks that a save listed from its base lists what a whole-show save
lists, and that saves through repositories with and without the shortcuts store the same bytes

Random seeded shows, loaded from their exact encoding, take one to three model edits of every kind,
valid or not: spot moves, count changes, form edits, forms added, deleted, dropped with their set's
listing, moved to another set or to none, forms left stale or left by their spots, paths edited,
deleted, repeated or added between consecutive or other sets, a renamed set and a new title. The
changes listed from the base must equal show_changes() exactly, in order, or be None; a whole-show
refusal must always leave them None. Random sessions on canonical, non-canonical, layout-1 and
stale-form bases then save through two repositories, one with the shortcuts switched off, and
must land the same revisions, trees and refusals, whether each save reloads the show or carries
the show loaded once from save to save; after every save, each live show a commit check may build
on must equal a decode of its revision's tree, the saved revision must store exactly the encoding
of its own decode, and a save after a save must land as one revision, with no normalizing revision
before it, even when a count change leaves paths with other counts than their destination set.

Contains:
    test_changes_from_base_list_what_show_changes_lists: compares both listings on random edits
    test_one_set_edit_is_listed_from_the_base: checks that the fast path, not the whole-show
        save, lists a one-set edit, so the property above compares two paths
    test_regression_paths_into_a_recounted_set_are_listed_in_show_order: lists paths added
        before a count change that re-encodes earlier stored paths, in the show's order
    test_saves_with_and_without_shortcuts_store_alike: compares two repositories' revisions,
        trees and refusals over random reloading and carried sessions
    test_every_edit_on_every_base_kind_stores_alike: compares the two repositories on each edit
        kind at each set, on each base kind
    test_held_bytes_then_digest_seed_stores_as_a_byte_comparing_seed: compares sessions whose
        loads seed the encode cache by the blob bytes the workspace holds, else by digest, with
        sessions whose loads compare encodings with stored bytes
    test_held_bytes_then_digest_seed_saves_every_base_kind_as_the_byte_seed: compares both seeds
        over a move, a count change and a paths edit on each base kind, with and without blob
        bytes kept
"""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest
from hypothesis import event, given, settings
from hypothesis import strategies as st

from e8s.choreo.form_models import Form
from e8s.choreo.path_models import TransitionSpec
from e8s.core.errors import E8sError
from e8s.core.ids import FormId, TransitionId
from e8s.show import show_io, workspace
from e8s.show.commit_decode import DecodedBases
from e8s.show.document_grouping import document_groups
from e8s.show.document_paths import is_show_doc
from e8s.show.document_repository import encode_cache_of
from e8s.show.documents import decode_show, encode_show, is_older_tree
from e8s.show.encode_cache import EncodeCache
from e8s.show.files import show_changes
from e8s.show.history_models import Revision
from e8s.show.integrity import LazyBlobs, blob_digest
from e8s.show.memory_backend import InMemoryRepository
from e8s.show.models import Show
from e8s.show.save_delta import changes_from_base
from e8s.show.show_io import load_show, save_show
from e8s.show.storable import ShowBase
from e8s.show.workspace import Workspace, open_workspace
from tests.fixtures.generators import seeded_show
from tests.fixtures.layout1 import layout1_documents

type Outcome = tuple[object, ...]

MAX_EDITS = 3
MAX_SAVES = 4
MOVED_BY_M = 0.75
NEW_COUNTS = 12.0
SHOW_ID = "from_base"
AT = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
STEP = timedelta(seconds=1)
EDIT_KINDS = (
    "move",
    "counts",
    "form_edit",
    "form_add",
    "form_delete",
    "form_move",
    "form_stale",
    "form_left",
    "form_drop",
    "form_orphan",
    "paths_edit",
    "paths_delete",
    "paths_add",
    "paths_loose",
    "paths_repeat",
    "set_rename",
    "title",
)
BASE_KINDS = ("canonical", "noncanonical", "layout1", "stale_form")
SESSION_EXAMPLES = max(1, settings().max_examples // 4)
SWEEP_SETS = 3


def _with_set(show: Show, position: int, owner: object) -> Show:
    return show.replace(sets=(*show.sets[:position], owner, *show.sets[position + 1 :]))


def _owned(show: Show, position: int) -> list[FormId]:
    return sorted(f for f, form in show.forms.items() if form.set == show.sets[position].id)


def _form_edit(show: Show, kind: str, position: int, other: int) -> Show:
    owned = _owned(show, position)
    if not owned:
        return show
    form = show.forms[owned[0]]
    forms: dict[FormId, Form] = dict(show.forms)
    if kind == "form_edit":
        forms[form.id] = form.replace(locked=not form.locked)
    elif kind == "form_add":
        forms[FormId(f"{form.id}_copy")] = form.replace(id=f"{form.id}_copy", members=())
    elif kind == "form_orphan":
        forms[form.id] = form.replace(set="no_such_set")
    elif kind == "form_drop":
        return _without_forms(show, position, owned)
    elif kind == "form_delete":
        del forms[form.id]
    elif kind == "form_move":
        forms[form.id] = form.replace(set=show.sets[other].id)
    else:
        owner = show.sets[position]
        other_form = owned[-1] if kind == "form_stale" and len(owned) > 1 else None
        rows = tuple(
            p.replace(form=other_form) if p.form == form.id else p for p in owner.placements
        )
        return _with_set(show, position, owner.replace(placements=rows))
    return show.replace(forms=forms)


def _without_forms(show: Show, position: int, owned: list[FormId]) -> Show:
    """Deletes every form of a set, with its listing and its placements' form references."""
    owner = show.sets[position]
    rows = tuple(p.replace(form=None) if p.form in owned else p for p in owner.placements)
    edited = owner.replace(placements=rows, forms=())
    kept = {f: form for f, form in show.forms.items() if f not in owned}
    sets = (*show.sets[:position], edited, *show.sets[position + 1 :])
    return show.replace(sets=sets, forms=kept)


def _paths_edit(show: Show, kind: str, position: int, other: int) -> Show:
    ids = show.set_ids()
    if position + 1 >= len(ids):
        return show
    tid = TransitionId(ids[position], ids[position + 1])
    kept = tuple(s for s in show.transitions if s.id != tid)
    if kind == "paths_delete":
        return show.replace(transitions=kept)
    if kind == "paths_edit":
        return show.replace(
            transitions=tuple(
                s.replace(notes="edited") if s.id == tid else s for s in show.transitions
            )
        )
    if kind == "paths_repeat":
        return show.replace(transitions=(*show.transitions, *show.transitions[:1]))
    if kind == "paths_loose":
        tid = TransitionId(ids[other], ids[position])
    spec = TransitionSpec(id=tid, counts=show.set(tid[1]).counts, notes="added")
    return show.replace(transitions=(*kept, spec))


def _edited(show: Show, kind: str, position: int, other: int) -> Show:
    """Applies one model edit; an edit the model refuses leaves the show as it was."""
    owner = show.sets[position]
    edits: dict[str, Callable[[], Show]] = {
        "move": lambda: _with_set(
            show,
            position,
            owner.replace(
                placements=(
                    owner.placements[0].replace(x=owner.placements[0].x + MOVED_BY_M),
                    *owner.placements[1:],
                )
            ),
        ),
        "counts": lambda: _with_set(show, position, owner.replace(counts=NEW_COUNTS)),
        "set_rename": lambda: _with_set(show, position, owner.replace(id=f"r{position}")),
        "title": lambda: show.replace(title="Edited"),
    }
    try:
        if kind.startswith("form_"):
            return _form_edit(show, kind, position, other)
        if kind.startswith("paths_"):
            return _paths_edit(show, kind, position, other)
        return edits[kind]()
    except (E8sError, IndexError):
        return show


def _listed(check: Callable[[], dict[str, bytes | None] | None]) -> Outcome:
    try:
        return ("listed", check())
    except E8sError as error:
        return ("refused", type(error).__name__, error.code, error.message, repr(error.context))


@st.composite
def _edit_sequence(draw: st.DrawFn, sets: int) -> list[tuple[str, int, int]]:
    positions = st.integers(0, sets - 1)
    count = draw(st.integers(1, MAX_EDITS))
    return [
        (draw(st.sampled_from(EDIT_KINDS)), draw(positions), draw(positions)) for _ in range(count)
    ]


@st.composite
def _cases(draw: st.DrawFn) -> tuple[Show, list[tuple[str, int, int]]]:
    show = seeded_show(draw(st.integers(0, 50)), draw(st.integers(4, 8)), draw(st.integers(2, 5)))
    return show, draw(_edit_sequence(len(show.sets)))


def _compare(show: Show, edits: list[tuple[str, int, int]]) -> bool:
    """Checks both listings agree on the edits; returns whether the fast path listed them."""
    docs = encode_show(show)
    digests = {path: blob_digest(raw) for path, raw in docs.items()}
    base = decode_show(docs, cache=None)
    cache = EncodeCache()
    assert cache.seed(base, digests)
    edited = base
    for kind, position, other in edits:
        edited = _edited(edited, kind, position, other)
    whole = _listed(lambda: show_changes(edited, docs, base=ShowBase(base)))
    fast = _listed(lambda: changes_from_base(edited, base, digests, ShowBase(base), cache))
    assert fast[0] == "listed"
    listed = fast[1]
    if listed is None:
        return False
    assert whole[0] == "listed"
    assert isinstance(listed, dict)
    assert isinstance(whole[1], dict)
    assert list(listed.items()) == list(whole[1].items())
    return True


@settings(deadline=None)
@given(_cases())
def test_changes_from_base_list_what_show_changes_lists(
    case: tuple[Show, list[tuple[str, int, int]]],
) -> None:
    show, edits = case
    event("listed from the base" if _compare(show, edits) else "listed whole")


def test_one_set_edit_is_listed_from_the_base() -> None:
    show = seeded_show(3, 6, 4)
    for kind in ("move", "counts", "form_edit", "paths_edit", "paths_delete"):
        assert _compare(show, [(kind, 2, 1)]), kind


def test_regression_paths_into_a_recounted_set_are_listed_in_show_order() -> None:
    show = seeded_show(3, 6, SWEEP_SETS)
    assert _compare(show, [("paths_add", 0, 0), ("counts", 2, 0)])


class _NoBases(DecodedBases):
    """Remembers no decoded show, so every commit check decodes the whole tree."""

    def remember(self, show_id: str, revision: str, show: Show) -> None:
        del show_id, revision, show


def _whole_only(repo: InMemoryRepository) -> InMemoryRepository:
    repo._decoded_bases = _NoBases()
    return repo


class _WholeWorkspace(Workspace):
    """Remembers no exactly stored show, so every save lists its changes over the whole show."""

    def _remember_exact(self, revision: str, show: Show) -> None:
        del revision, show


def _workspace(repo: InMemoryRepository, *, is_whole: bool) -> Workspace:
    if is_whole:
        return _WholeWorkspace(repo, SHOW_ID, repo.head(SHOW_ID))
    return open_workspace(repo, SHOW_ID)


def _stored(repo: InMemoryRepository, docs: dict[str, bytes]) -> None:
    repo.transaction(SHOW_ID, docs, expected_revision="", at=AT)


def _base_documents(show: Show, kind: str) -> dict[str, bytes]:
    if kind == "layout1":
        return layout1_documents(show)
    if kind == "stale_form":
        return encode_show(_form_edit(show, "form_stale", len(show.sets) - 1, 0))
    docs = encode_show(show)
    if kind == "noncanonical":
        first = min(p for p in docs if p.endswith("/drill.json"))
        docs[first] = docs[first].replace(b"\n", b"\n ")
    return docs


def _session(
    repo: InMemoryRepository, steps: list[list[tuple[str, int, int]]], *, is_whole: bool
) -> list[Outcome]:
    outcomes: list[Outcome] = []
    for n, edits in enumerate(steps, start=1):
        ws = _workspace(repo, is_whole=is_whole)
        edited = load_show(ws)
        for kind, position, other in edits:
            edited = _edited(edited, kind, position, other)
        try:
            saved = save_show(ws, edited, AT + n * STEP)
        except E8sError as error:
            outcomes.append(("refused", type(error).__name__, error.code, error.message))
            continue
        head = repo.head(SHOW_ID)
        tree = repo.documents(SHOW_ID, head)
        assert isinstance(tree, LazyBlobs)
        outcomes.append(("saved", saved.id, head, dict(tree.digests)))
        _require_bases_decode(repo)
        _require_one_canonical_revision(repo, saved, outcomes)
    return outcomes


def _require_one_canonical_revision(
    repo: InMemoryRepository, saved: Revision, outcomes: list[Outcome]
) -> None:
    """Checks a save stored its own decode's encoding, in one revision after an earlier save.

    A save that changes nothing returns the head it was made against and lands no revision.
    """
    tree = repo.documents(SHOW_ID, saved.id)
    stored = {path: raw for path, raw in tree.items() if is_show_doc(path)}
    assert encode_show(decode_show(tree)) == stored, saved.id
    earlier = [outcome[1] for outcome in outcomes[:-1] if outcome[0] == "saved"]
    if earlier and saved.id != earlier[-1]:
        assert saved.parent == earlier[-1], saved.id


def _require_bases_decode(repo: InMemoryRepository) -> None:
    """Checks every live decoded base a commit check may build on equals a decode of its tree."""
    for show_id, revision in list(repo._decoded_bases._entries):
        found = repo._decoded_bases.get(show_id, revision)
        if found is None:
            continue
        decoded = decode_show(repo.documents(show_id, revision), found.show.revision)
        assert found.show == decoded, (show_id, revision)


def _kept_session(
    repo: InMemoryRepository, steps: list[list[tuple[str, int, int]]], *, is_whole: bool
) -> list[Outcome]:
    """Loads once, then saves after each step's edits, carrying the saved show to the next step.

    A refused save leaves the show as it was saved last, at the revision it was saved at.
    """
    ws = _workspace(repo, is_whole=is_whole)
    show = load_show(ws)
    outcomes: list[Outcome] = []
    for n, edits in enumerate(steps, start=1):
        edited = show
        for kind, position, other in edits:
            edited = _edited(edited, kind, position, other)
        try:
            saved = save_show(ws, edited, AT + n * STEP)
        except E8sError as error:
            outcomes.append(("refused", type(error).__name__, error.code, error.message))
            continue
        tree = repo.documents(SHOW_ID, saved.id)
        assert isinstance(tree, LazyBlobs)
        outcomes.append(("saved", saved.id, dict(tree.digests)))
        _require_bases_decode(repo)
        _require_one_canonical_revision(repo, saved, outcomes)
        show = edited.replace(revision=saved.id)
    return outcomes


def _both_sessions(docs: dict[str, bytes], steps: list[list[tuple[str, int, int]]]) -> None:
    """Runs reloading and kept sessions through both repositories and compares them."""
    for session in (_session, _kept_session):
        fast, whole = InMemoryRepository(), _whole_only(InMemoryRepository())
        _stored(fast, docs)
        _stored(whole, docs)
        assert session(fast, steps, is_whole=False) == session(whole, steps, is_whole=True)


@settings(max_examples=SESSION_EXAMPLES, deadline=None)
@given(st.data())
def test_saves_with_and_without_shortcuts_store_alike(data: st.DataObject) -> None:
    show = seeded_show(data.draw(st.integers(0, 50)), 6, data.draw(st.integers(2, 4)))
    docs = _base_documents(show, data.draw(st.sampled_from(BASE_KINDS)))
    steps = data.draw(st.lists(_edit_sequence(len(show.sets)), min_size=1, max_size=MAX_SAVES))
    _both_sessions(docs, steps)


def test_every_edit_on_every_base_kind_stores_alike() -> None:
    show = seeded_show(3, 6, SWEEP_SETS)
    for base_kind in BASE_KINDS:
        docs = _base_documents(show, base_kind)
        for kind in EDIT_KINDS:
            steps = [[(kind, position, 0)] for position in range(SWEEP_SETS)]
            _both_sessions(docs, steps)


def _byte_seed(ws: Workspace, show: Show, revision: str) -> None:
    """Seeds the encode cache as the load does, but compares each encoding with the stored bytes."""
    cache = encode_cache_of(ws.repo)
    tree = ws.tree_at(revision)
    if cache is None or not isinstance(tree, LazyBlobs) or is_older_tree(tree):
        return
    digests = tree.digests
    is_exact = True
    encoded = 0
    for group in document_groups(show):
        encoded += len(group.paths)
        stored = tuple(tree.get(path) for path in group.paths)
        if None in stored or group.encode() != stored:
            is_exact = False
            continue
        with cache._lock:
            cache._store(group, tuple(digests[path] for path in group.paths))
    exact_count = encoded == sum(1 for path in digests if is_show_doc(path))
    if is_exact and exact_count and show_io._places_its_forms(show):
        ws._remember_exact(revision, show)


def _seeds_alike(
    docs: dict[str, bytes], steps: list[list[tuple[str, int, int]]], *, keeps_blobs: bool = True
) -> None:
    """Runs reloading and kept sessions with the load's seed and with the byte seed; compares.

    Workspaces that keep no blob bytes make the load's seed hash every encoding.
    """
    for session in (_session, _kept_session):
        by_load_seed, by_bytes = InMemoryRepository(), InMemoryRepository()
        _stored(by_load_seed, docs)
        _stored(by_bytes, docs)
        with pytest.MonkeyPatch.context() as patched:
            if not keeps_blobs:
                patched.setattr(workspace, "WORKSPACE_BLOB_BYTES", 0)
            expected = session(by_load_seed, steps, is_whole=False)
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(show_io, "_seed_encode_cache", _byte_seed)
            assert session(by_bytes, steps, is_whole=False) == expected


@settings(max_examples=SESSION_EXAMPLES, deadline=None)
@given(st.data())
def test_held_bytes_then_digest_seed_stores_as_a_byte_comparing_seed(data: st.DataObject) -> None:
    show = seeded_show(data.draw(st.integers(0, 50)), 6, data.draw(st.integers(2, 4)))
    docs = _base_documents(show, data.draw(st.sampled_from(BASE_KINDS)))
    steps = data.draw(st.lists(_edit_sequence(len(show.sets)), min_size=1, max_size=MAX_SAVES))
    _seeds_alike(docs, steps)


@pytest.mark.parametrize("keeps_blobs", [True, False])
@pytest.mark.parametrize("base_kind", BASE_KINDS)
def test_held_bytes_then_digest_seed_saves_every_base_kind_as_the_byte_seed(
    base_kind: str, *, keeps_blobs: bool
) -> None:
    show = seeded_show(3, 6, SWEEP_SETS)
    steps = [[("move", 0, 0)], [("counts", 1, 0)], [("paths_edit", 1, 0)]]
    _seeds_alike(_base_documents(show, base_kind), steps, keeps_blobs=keeps_blobs)
