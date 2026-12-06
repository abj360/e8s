#!/usr/bin/env python3

"""
test_commit_check_from_base.py --- checks that a commit check built on the base show answers as
a whole decode does

Random seeded shows, stored canonically, in layout 1, with one raw edit (not canonical, maybe a
form ID repeated across sets) or with a repeated pin (decodable, not storable), take one to three
document edits of every
kind, valid or not: spot moves, count changes, form edits, set IDs and keys that collide, forms
that name another set or repeat another set's ID, placements of spots the cast lacks, deleted
documents, orphan paths, role documents of unlisted folders, stray cast documents, broken JSON and
a reordered show.json. The check assembling the show from the base must accept exactly what the
whole decode accepts, with an equal show, and refuse with the same error type, code, message and
context.

Contains:
    test_commit_check_from_base_answers_as_the_whole_decode: compares both checks on random edits
    test_one_set_edit_is_assembled_from_the_base: checks that the fast path, not the whole
        decode, answers a one-set edit, so the property above compares two paths
    test_every_single_edit_answers_as_the_whole_decode: compares both checks on every edit kind
        at every set, over every base kind
"""

import json
from collections.abc import Callable, Mapping

from hypothesis import event, given, settings
from hypothesis import strategies as st

from e8s.core.errors import E8sError
from e8s.show.commit_decode import BaseShow, decode_from_base
from e8s.show.decode_cache import DecodeCache
from e8s.show.document_paths import forms_doc, paths_doc, role_docs, set_doc
from e8s.show.documents import decode_show, encode_show
from e8s.show.integrity import LazyBlobs, blob_digest, require_valid_digests
from e8s.show.models import Pin, Show
from e8s.show.storable import require_storable
from tests.fixtures.generators import seeded_show
from tests.fixtures.layout1 import layout1_documents

type Docs = dict[str, bytes]
type Outcome = tuple[object, ...]

MAX_EDITS = 3
MOVED_BY_M = 1.25
NEW_COUNTS = 12.0
FOREIGN_SPOTS = 4
EDIT_KINDS = (
    "move",
    "counts",
    "form_edit",
    "raw_id",
    "raw_key",
    "raw_counts",
    "form_set",
    "form_repeat",
    "foreign_set",
    "delete",
    "orphan_paths",
    "stray_role",
    "cast_extra",
    "junk",
    "reorder",
    "paths_edit",
    "unlist",
)
BASE_KINDS = ("canonical", "layout1", "edited", "repeated_pin")
SWEEP_SEEDS = (3, 7)
SWEEP_SPOTS = 6
SWEEP_SETS = 3


def _keys(show: Show) -> list[str]:
    return [s.key or s.id for s in show.sets]


def _encoded(show: Show) -> Docs | None:
    try:
        return encode_show(show)
    except E8sError:
        return None


def _raw(docs: Docs, path: str, edit: Callable[[object], object]) -> Docs:
    if path not in docs:
        return docs
    return docs | {path: json.dumps(edit(json.loads(docs[path])), indent=2).encode()}


def _set_field(name: str, value: object) -> Callable[[object], object]:
    def edit(loaded: object) -> object:
        return loaded | {name: value} if isinstance(loaded, dict) else loaded

    return edit


def _model_edit(show: Show, docs: Docs, kind: str, position: int) -> Docs:
    """Re-encodes the show after a model edit of one set; the docs stay when it cannot store."""
    owner = show.sets[position]
    if kind == "move" and owner.placements:
        first = owner.placements[0]
        moved = owner.replace(
            placements=(first.replace(x=first.x + MOVED_BY_M), *owner.placements[1:])
        )
        edited = show.replace(sets=(*show.sets[:position], moved, *show.sets[position + 1 :]))
    elif kind == "counts":
        counted = owner.replace(counts=NEW_COUNTS)
        edited = show.replace(sets=(*show.sets[:position], counted, *show.sets[position + 1 :]))
    else:
        owned = sorted(f for f, form in show.forms.items() if form.set == owner.id)
        if not owned:
            return docs
        form = show.forms[owned[0]]
        edited = show.replace(forms={**show.forms, form.id: form.replace(locked=not form.locked)})
    encoded = _encoded(edited)
    return docs if encoded is None else docs | encoded


def _raw_edit(show: Show, docs: Docs, kind: str, position: int, other: int) -> Docs:
    keys = _keys(show)
    key, other_key = keys[position], keys[other]
    other_id = show.sets[other].id
    edits: dict[str, Callable[[], Docs]] = {
        "raw_id": lambda: _raw(docs, set_doc(key), _set_field("id", other_id)),
        "raw_key": lambda: _raw(docs, set_doc(key), _set_field("key", other_key)),
        "raw_counts": lambda: _raw(docs, set_doc(key), _set_field("counts", NEW_COUNTS)),
        "form_set": lambda: _raw(docs, forms_doc(key), _forms_named(other_id)),
        "form_repeat": lambda: _repeated_form(docs, key, other_key, show.sets[position].id),
        "foreign_set": lambda: _foreign_set(show, docs, key),
        "delete": lambda: _deleted(docs, key, keys, position),
        "orphan_paths": lambda: _orphan_paths(docs, keys),
        "stray_role": lambda: docs | {role_docs("zz9")[0]: b"{}"},
        "cast_extra": lambda: docs | {"/cast/extra.json": b"{}"},
        "junk": lambda: docs | {role_docs(key)[0]: b"{"},
        "reorder": lambda: _raw(docs, "/show/show.json", _set_field("sets", keys[::-1])),
        "paths_edit": lambda: _paths_edited(docs, keys, position),
        "unlist": lambda: _raw(docs, set_doc(key), _set_field("forms", [])),
    }
    return edits[kind]()


def _forms_named(set_id: str) -> Callable[[object], object]:
    def edit(loaded: object) -> object:
        if not isinstance(loaded, list) or not loaded or not isinstance(loaded[0], dict):
            return loaded
        return [loaded[0] | {"set": set_id}, *loaded[1:]]

    return edit


def _repeated_form(docs: Docs, key: str, other_key: str, set_id: str) -> Docs:
    """Copies another set's first form into this set's forms document, under this set's ID."""
    source = docs.get(forms_doc(other_key))
    if source is None:
        return docs
    loaded = json.loads(source)
    if not loaded:
        return docs
    mine = json.loads(docs.get(forms_doc(key), b"[]"))
    return docs | {forms_doc(key): json.dumps([*mine, loaded[0] | {"set": set_id}]).encode()}


def _foreign_set(show: Show, docs: Docs, key: str) -> Docs:
    """Stores a set's documents from a show with more spots, so it places spots the cast lacks."""
    bigger = seeded_show(len(show.sets), len(show.cast.spots) + FOREIGN_SPOTS, len(show.sets))
    encoded = _encoded(bigger)
    if encoded is None or set_doc(key) not in encoded:
        return docs
    return docs | {p: encoded[p] for p in (set_doc(key), *role_docs(key)) if p in encoded}


def _deleted(docs: Docs, key: str, keys: list[str], position: int) -> Docs:
    candidates = [set_doc(key), *role_docs(key), forms_doc(key)]
    if position + 1 < len(keys):
        candidates.append(paths_doc((key, keys[position + 1])))
    present = [p for p in candidates if p in docs]
    return {p: d for p, d in docs.items() if p != present[len(present) // 2]} if present else docs


def _orphan_paths(docs: Docs, keys: list[str]) -> Docs:
    stored = [p for p in docs if p.startswith("/transitions/")]
    if not stored:
        return docs
    return docs | {paths_doc((keys[-1], keys[0])): docs[stored[0]]}


def _paths_edited(docs: Docs, keys: list[str], position: int) -> Docs:
    if position + 1 >= len(keys):
        return docs
    return _raw(docs, paths_doc((keys[position], keys[position + 1])), _set_field("notes", "x"))


def _outcome(check: Callable[[], Show | None]) -> Outcome:
    try:
        show = check()
    except E8sError as error:
        return ("refused", type(error).__name__, error.code, error.message, repr(error.context))
    return ("accepted", None if show is None else show.to_json())


def _digests(docs: Mapping[str, bytes]) -> dict[str, str]:
    return {path: blob_digest(raw) for path, raw in docs.items()}


def _is_storable(show: Show) -> bool:
    try:
        require_storable(show)
    except E8sError:
        return False
    return True


def _compare(base_docs: Docs, after_docs: Docs) -> bool:
    """Checks both commit checks answer alike; returns whether the base path assembled it."""
    before, after = _digests(base_docs), _digests(after_docs)
    blobs = {blob_digest(raw): raw for raw in [*base_docs.values(), *after_docs.values()]}
    changed = tuple(
        sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
    )
    cache = DecodeCache()
    base = decode_show(LazyBlobs(before, blobs.__getitem__), cache=cache, digests=before)
    positions = {s.key or s.id: i for i, s in enumerate(base.sets)}
    keyed = BaseShow(base, positions, is_storable=_is_storable(base))
    whole = _outcome(
        lambda: require_valid_digests(
            before, after, blobs.__getitem__, DecodeCache(), changed=changed
        )
    )
    from_base = _outcome(
        lambda: require_valid_digests(
            before, after, blobs.__getitem__, cache, changed=changed, base=keyed
        )
    )
    assert from_base == whole
    trees = (LazyBlobs(before, blobs.__getitem__), LazyBlobs(after, blobs.__getitem__))
    return decode_from_base(base, positions, trees, (before, after), changed, cache) is not None


def _decodes(docs: Docs) -> bool:
    try:
        decode_show(docs)
    except E8sError:
        return False
    return True


def _base_documents(show: Show, kind: str, edit: tuple[str, int, int]) -> Docs:
    """Stores a base of one kind; an edited base that no longer decodes stays canonical.

    An edited base takes one raw edit, so it is not canonical and may repeat a form ID across
    sets; a base with a repeated pin decodes but cannot be stored.
    """
    docs = encode_show(show)
    if kind == "layout1":
        return layout1_documents(show)
    if kind == "edited":
        edited = _raw_edit(show, docs, *edit)
        return edited if _decodes(edited) else docs
    if kind == "repeated_pin":
        pin = Pin(target="set", id=show.sets[0].id, by="tester", reason="kept").to_json()
        return _raw(docs, "/show/show.json", _set_field("pins", [pin, pin]))
    return docs


def _apply(show: Show, docs: Docs, kind: str, position: int, other: int) -> Docs:
    if kind in ("move", "counts", "form_edit"):
        return _model_edit(show, docs, kind, position)
    return _raw_edit(show, docs, kind, position, other)


@st.composite
def _edited(draw: st.DrawFn) -> tuple[Docs, Docs]:
    """Draws a base tree and the tree after one to three edits.

    Seeded shows key their sets by digits, so no edit here makes two set keys differ only by
    case; test_set_folder_index covers case collisions of set folders.
    """
    show = seeded_show(draw(st.integers(0, 50)), draw(st.integers(4, 8)), draw(st.integers(2, 5)))
    positions = st.integers(0, len(show.sets) - 1)
    raw_kinds = [k for k in EDIT_KINDS if k not in ("move", "counts", "form_edit")]
    base_edit = (draw(st.sampled_from(raw_kinds)), draw(positions), draw(positions))
    base_docs = _base_documents(show, draw(st.sampled_from(BASE_KINDS)), base_edit)
    docs = dict(base_docs)
    for _ in range(draw(st.integers(1, MAX_EDITS))):
        kind = draw(st.sampled_from(EDIT_KINDS))
        docs = _apply(show, docs, kind, draw(positions), draw(positions))
    return base_docs, docs


@settings(deadline=None)
@given(_edited())
def test_commit_check_from_base_answers_as_the_whole_decode(trees: tuple[Docs, Docs]) -> None:
    base_docs, after_docs = trees
    event("assembled from the base" if _compare(base_docs, after_docs) else "decoded whole")


def test_one_set_edit_is_assembled_from_the_base() -> None:
    show = seeded_show(3, 6, 4)
    docs = encode_show(show)
    assert _compare(docs, _model_edit(show, docs, "move", 2))
    assert _compare(docs, _model_edit(show, docs, "counts", 2))
    assert _compare(docs, _model_edit(show, docs, "form_edit", 2))


def test_every_single_edit_answers_as_the_whole_decode() -> None:
    for seed in SWEEP_SEEDS:
        show = seeded_show(seed, SWEEP_SPOTS, SWEEP_SETS)
        for base_kind in BASE_KINDS:
            base_docs = _base_documents(show, base_kind, ("form_repeat", 2, 1))
            if not _decodes(base_docs):
                continue
            for kind in EDIT_KINDS:
                for position in range(SWEEP_SETS):
                    for other in range(SWEEP_SETS):
                        _compare(base_docs, _apply(show, base_docs, kind, position, other))
