"""
encode_cache.py --- encodes a show document by document, re-encoding only documents that changed

Each stored document is encoded from a few source objects only: a set, the forms of one set, a
transition's paths, the cast, the sheet, the timeline, or show.json's own fields and the set
order. Models are frozen, so while a source object lives its identity names its content. The
cache remembers, per group of sources, the blob digest of each document they encode to, and
compares those digests with the stored tree's: a one-spot edit builds one new set and shares
every other object, so only that set's documents are encoded, whatever the size of the show.

Memory: an entry holds digests and weak references, never the encoded bytes and never a source
object, so the cache keeps no show alive and an entry leaves as soon as one of its sources is
freed. show.json's field values cannot be referenced weakly; its entries hold them, and at most
`SHOW_DOC_ENTRIES` are kept, holding up to that many versions of the show-level fields. Each
cache, one per repository, caps its entries at `ENCODE_CACHE_GROUPS`, four shows' worth of
groups at `MAX_SETS`, least recently used first out, and caps the contents seeding checked the
same way. The caps count entries, not bytes. Measured at 300 spots and 1,000 sets, an entry
with its checked content averages 1.4 KiB, 4.2 MB for that show's 3,002 groups; a forms group
adds about 130 bytes per form beyond the first (a weak reference and an identity), and forms
per set have no cap, so the worst case grows with the forms of the cached sets. With about
1.5 KiB per entry and per content, both caps full come to about 35 MiB per repository.

A show decoded from storage holds new objects, so seeding records its stored digests under
their identities, but only where encoding them gives back exactly the stored bytes. That is
checked once per content: decoding is a function of the documents' bytes and the inputs a group
names, so a later decode of the same bytes with the same inputs encodes to them too.

Contains:
    ENCODE_CACHE_GROUPS: default bound on the groups a cache keeps entries for
    SHOW_DOC_ENTRIES: bound on the show.json entries a cache keeps
    DocumentGroup: names the documents a group of sources encodes to, and how to encode them
    document_groups(): lists the document groups of a show, after checking it can be stored
    encode_groups(): encodes every document of some groups, without a cache
    ShowEncoding: holds every stored path of a show and the documents that differ from a tree
    EncodeCache: bounded, thread-safe cache of document digests keyed by source identity
    EncodeCache.changed(): encodes only the documents of a show that differ from stored digests,
        optionally among named paths
    EncodeCache.seed(): records the digests of a decoded show, where its documents encode back
"""

import threading
import weakref
from collections import OrderedDict, deque
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from functools import partial
from typing import NamedTuple

from e8s.choreo.form_models import Form
from e8s.choreo.models import Set
from e8s.choreo.path_models import TransitionSpec
from e8s.core.caps import MAX_SETS
from e8s.core.types import FrozenModel
from e8s.show.blob_digests import blob_digest
from e8s.show.document_dump import dump_dumped_json, dump_show_doc
from e8s.show.document_paths import (
    CAST_DOC,
    CAST_FIELD,
    ROLE_NAMES,
    SET_DOC_NAME,
    SET_ORDER_FIELD,
    SHEET_DOC,
    SPLIT_FIELDS,
    TIMELINE_DOC,
    forms_doc,
    paths_doc,
    role_docs,
    set_doc,
)
from e8s.show.migrate import SHOW_DOC, format_header
from e8s.show.models import Show
from e8s.show.role_documents import set_documents
from e8s.show.set_keys import set_key
from e8s.show.storable import require_storable

# Groups of one show at MAX_SETS: show.json, sheet, timeline and cast, then a set group and a
# forms group per set and a paths group per consecutive pair.
MAX_SHOW_GROUPS = 4 + 3 * MAX_SETS
ENCODE_CACHE_GROUPS = 4 * MAX_SHOW_GROUPS
SHOW_DOC_ENTRIES = 4
SET_PARTS = (SET_DOC_NAME, *ROLE_NAMES)
SETS_PREFIX = "/sets/"
TRANSITIONS_PREFIX = "/transitions/"
SHOW_FIELDS = tuple(n for n in Show._field_names() if n not in SPLIT_FIELDS and n != CAST_FIELD)


class DocumentGroup(NamedTuple):
    """Names the documents a group of sources encodes to, and how to encode them.

    Attributes:
        key: The paths, the identities of the sources and any inputs compared by value.
        sources: Objects the documents are encoded from.
        paths: Stored paths of the documents, in the order `encode` returns them.
        encode: Encodes the documents, one bytes value per path.
        inputs: Values decoding takes from outside the documents, such as the counts a
            transition is given from its destination set; part of the content a seed matches.
        reads: Other stored paths whose bytes shape the decoded sources, such as the forms
            document a set's form list is relisted from; their digests join that content.
        is_weakly_held: Whether a cache entry references the sources weakly; show.json's field
            values cannot be, so its entries hold them.
    """

    key: Hashable
    sources: tuple[object, ...]
    paths: tuple[str, ...]
    encode: Callable[[], tuple[bytes, ...]]
    inputs: tuple[str, ...] = ()
    reads: tuple[str, ...] = ()
    is_weakly_held: bool = True


def _group(
    paths: tuple[str, ...], sources: Sequence[object], encode: Callable[[], tuple[bytes, ...]]
) -> DocumentGroup:
    return DocumentGroup((paths, tuple(map(id, sources))), tuple(sources), paths, encode)


def _dump_models(models: Sequence[FrozenModel]) -> tuple[bytes, ...]:
    return (dump_dumped_json([m.to_json() for m in models]),)


def _dump_model(model: FrozenModel) -> tuple[bytes, ...]:
    return (dump_dumped_json(model.to_json()),)


def _model_group(path: str, model: FrozenModel) -> DocumentGroup:
    return _group((path,), (model,), partial(_dump_model, model))


def _dump_set(current: Set) -> tuple[bytes, ...]:
    split = set_documents(current)
    return tuple(dump_dumped_json(split[name]) for name in SET_PARTS)


def _dump_show_doc(show: Show, order: tuple[str, ...]) -> tuple[bytes, ...]:
    fields = show._json_dumped(include=set(SHOW_FIELDS))
    return (dump_show_doc({**format_header(), **fields, SET_ORDER_FIELD: list(order)}),)


def _show_group(show: Show, order: tuple[str, ...]) -> DocumentGroup:
    """Keys show.json on the identity of each of its fields, item by item for a mapping.

    Copying a show rebuilds its mapping fields around the same items, so a mapping is keyed
    by its keys and the identity of each value.
    """
    sources: list[object] = []
    shape: list[Hashable] = []
    for name in SHOW_FIELDS:
        value = getattr(show, name)
        if isinstance(value, Mapping):
            items = tuple(value.items())
            sources.extend(item for _, item in items)
            shape.append(tuple((key, id(item)) for key, item in items))
        else:
            sources.append(value)
            shape.append(id(value))
    encode = partial(_dump_show_doc, show, order)
    key = (SHOW_DOC, order, tuple(shape))
    return DocumentGroup(key, tuple(sources), (SHOW_DOC,), encode, is_weakly_held=False)


def _forms_by_set(show: Show, set_ids: Collection[str] | None = None) -> dict[str, list[Form]]:
    """Groups the forms of a show by set, each set's forms in form ID order; some sets only."""
    named = (
        show.forms.items()
        if set_ids is None
        else ((form_id, form) for form_id, form in show.forms.items() if form.set in set_ids)
    )
    by_set: dict[str, list[Form]] = {}
    for _, form in sorted(named):
        by_set.setdefault(form.set, []).append(form)
    return by_set


def _set_folders_in(paths: Collection[str]) -> frozenset[str]:
    """Returns the set folder of every path under `/sets/`."""
    return frozenset(p.split("/")[2] for p in paths if p.startswith(SETS_PREFIX))


def _model_groups(
    show: Show, order: tuple[str, ...], only: frozenset[str] | None
) -> list[DocumentGroup]:
    """Lists show.json's group, then the sheet's, timeline's and cast's, the named ones only."""
    groups = [_show_group(show, order)] if only is None or SHOW_DOC in only else []
    models = ((SHEET_DOC, show.sheet), (TIMELINE_DOC, show.timeline), (CAST_DOC, show.cast))
    groups.extend(
        _model_group(path, model) for path, model in models if only is None or path in only
    )
    return groups


def document_groups(show: Show, *, only: Collection[str] | None = None) -> list[DocumentGroup]:
    """Lists the document groups of a show under set keys; empty forms and paths are left out.

    show.json is first, then the sheet, timeline and cast, each set's set and role documents
    followed by its forms, and the paths of each stored transition. A show that cannot be
    stored raises, so every encode checks the whole show. With `only`, a group none of whose
    paths `only` names is not built: the groups listed are exactly those of the whole list
    that name one of its paths, so the work follows the paths named, not the size of the show.

    >>> from e8s.examples import two_set_show
    >>> [group.paths[0] for group in document_groups(two_set_show())][:3]
    ['/show/show.json', '/show/sheet.json', '/time/timeline.json']
    >>> [group.paths[0] for group in document_groups(two_set_show(), only=["/sets/2/drill.json"])]
    ['/sets/2/set.json']
    """
    require_storable(show)
    wanted = None if only is None else frozenset(only)
    keys = {s.id: set_key(s) for s in show.sets}
    groups = _model_groups(show, tuple(keys.values()), wanted)
    folders = None if wanted is None else _set_folders_in(wanted)
    owners = None if folders is None else [s for s in show.sets if keys[s.id] in folders]
    forms = _forms_by_set(show, None if owners is None else {s.id for s in owners})
    for current in show.sets if owners is None else owners:
        folder = keys[current.id]
        paths = (set_doc(folder), *role_docs(folder))
        group = _group(paths, (current,), partial(_dump_set, current))
        groups.append(group._replace(reads=(forms_doc(folder),)))
        if current.id in forms:
            found = forms[current.id]
            groups.append(_group((forms_doc(folder),), found, partial(_dump_models, found)))
    is_any_paths = wanted is None or any(p.startswith(TRANSITIONS_PREFIX) for p in wanted)
    for spec in show.transitions if is_any_paths else ():
        path = paths_doc((keys[spec.id[0]], keys[spec.id[1]]))
        if wanted is None or path in wanted:
            groups.append(_transition_group(spec, path))
    return [g for g in groups if wanted is None or not wanted.isdisjoint(g.paths)]


def _transition_group(spec: TransitionSpec, path: str) -> DocumentGroup:
    """Groups the paths stored at `path`; decoding gives them the destination set's counts."""
    group = _model_group(path, spec)
    return group._replace(inputs=(repr(spec.counts),))


def encode_groups(groups: Iterable[DocumentGroup]) -> dict[str, bytes]:
    """Encodes every document of some groups, without a cache.

    >>> from e8s.examples import two_set_show
    >>> sorted(encode_groups(document_groups(two_set_show())))[0]
    '/cast/cast.json'
    """
    return {
        path: raw for group in groups for path, raw in zip(group.paths, group.encode(), strict=True)
    }


class ShowEncoding(NamedTuple):
    """Holds every stored path of a show and the documents that differ from a stored tree.

    Attributes:
        paths: Every stored document path the show encodes to.
        changed: Path to canonical bytes, for each document whose digest the tree lacks.
    """

    paths: frozenset[str]
    changed: dict[str, bytes]


def _note_freed(freed: deque[Hashable], key: Hashable, _ref: "weakref.ref[object]") -> None:
    freed.append(key)


class _Entry(NamedTuple):
    """Holds a group's document digests and its sources: weak references, or the sources."""

    refs: tuple["weakref.ref[object]", ...]
    held: tuple[object, ...]
    digests: tuple[str, ...]

    def holds(self, sources: tuple[object, ...]) -> bool:
        """Tells whether the entry was made from exactly these source objects, all still live."""
        live = tuple(ref() for ref in self.refs) if self.refs else self.held
        return all(a is b for a, b in zip(live, sources, strict=True))

    def is_alive(self) -> bool:
        """Tells whether every source the entry references weakly is still live."""
        return all(ref() is not None for ref in self.refs)


def _content(group: DocumentGroup, digests: Mapping[str, str]) -> Hashable:
    """Names a group's documents and reads by digest, with its inputs; None if one is missing."""
    stored = tuple(digests.get(path) for path in group.paths)
    if None in stored:
        return None
    return (group.paths, stored, tuple(digests.get(path) for path in group.reads), group.inputs)


def _is_stored(paths: tuple[str, ...], digests: tuple[str, ...], stored: Mapping[str, str]) -> bool:
    return all(stored.get(path) == digest for path, digest in zip(paths, digests, strict=True))


class EncodeCache:
    """Remembers the digests of encoded documents by the identity of their sources.

    Attributes:
        max_groups: Most groups kept with weakly held sources; the least recently used leaves
            first. Sized so the groups of several shows at the caps fit.
        misses: Documents encoded so far because their group was not cached or its stored
            documents differ.
        checks: Documents encoded so far to check a seed against the stored bytes.
    """

    def __init__(self, max_groups: int = ENCODE_CACHE_GROUPS) -> None:
        self.max_groups = max_groups
        self.misses = 0
        self.checks = 0
        self._entries: OrderedDict[Hashable, _Entry] = OrderedDict()
        self._held: OrderedDict[Hashable, _Entry] = OrderedDict()
        self._checked: OrderedDict[Hashable, None] = OrderedDict()
        self._freed: deque[Hashable] = deque()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            self._purge()
            return len(self._entries) + len(self._held)

    def changed(
        self, show: Show, stored: Mapping[str, str], *, only: Collection[str] | None = None
    ) -> ShowEncoding:
        """Encodes only the documents of a show whose digests differ from the stored ones.

        A group whose sources are cached is compared by digest without encoding; any other
        group is encoded, and its digests are cached under its sources.

        Args:
            show: Show to encode; one that cannot be stored raises, cached or not.
            stored: Stored path to the blob digest of each document of the tree to compare with.
            only: Paths to compare, or None for every document; groups writing none are skipped.

        Returns:
            encoding: Every path of the show, and the bytes of each document `stored` lacks,
                equal to what encode_show() returns for it.

        >>> from e8s.examples import two_set_show
        >>> from e8s.show.integrity import blob_digest
        >>> cache, show = EncodeCache(), two_set_show()
        >>> docs = cache.changed(show, {}).changed
        >>> digests = {path: blob_digest(raw) for path, raw in docs.items()}
        >>> cache.changed(show, digests).changed, cache.misses
        ({}, 12)
        """
        with self._lock:
            self._purge()
        paths: list[str] = []
        changed: dict[str, bytes] = {}
        wanted = None if only is None else frozenset(only)
        for group in document_groups(show, only=wanted):
            paths.extend(group.paths)
            cached = self._cached(group)
            if cached is not None and _is_stored(group.paths, cached, stored):
                continue
            documents = group.encode()
            digests = tuple(blob_digest(raw) for raw in documents)
            with self._lock:
                self.misses += len(documents)
                self._store(group, digests)
            changed.update(
                (path, raw)
                for path, raw, digest in zip(group.paths, documents, digests, strict=True)
                if stored.get(path) != digest and (wanted is None or path in wanted)
            )
        return ShowEncoding(frozenset(paths), changed)

    def seed(self, show: Show, stored: Mapping[str, bytes], digests: Mapping[str, str]) -> None:
        """Records a decoded show's stored digests under its sources, where they encode back.

        A group is recorded only when its encoding equals the stored bytes: checked by encoding
        the first time its content is seen, and by content after that. A group with a document
        missing, or one that encodes otherwise, is left to encode on the next save.

        Args:
            show: The show decode_show() returned for the current-format documents `stored`.
            stored: Stored path to the bytes the show was decoded from.
            digests: Stored path to the blob digest of each of those documents.

        >>> from e8s.examples import two_set_show
        >>> from e8s.show.documents import decode_show, encode_show
        >>> from e8s.show.integrity import blob_digest
        >>> docs = encode_show(two_set_show())
        >>> digests = {p: blob_digest(raw) for p, raw in docs.items()}
        >>> cache, show = EncodeCache(), decode_show(docs)
        >>> cache.seed(show, docs, digests)
        >>> cache.changed(show, digests).changed, cache.misses
        ({}, 0)
        """
        with self._lock:
            self._purge()
        for group in document_groups(show):
            content = _content(group, digests)
            if content is None or self._cached(group) is not None:
                continue
            recorded = tuple(digests[path] for path in group.paths)
            with self._lock:
                is_checked = content in self._checked
                if is_checked:
                    self._store(group, recorded, content)
            if is_checked:
                continue
            documents = group.encode()
            matches = documents == tuple(stored[path] for path in group.paths)
            with self._lock:
                self.checks += len(documents)
                if matches:
                    self._store(group, recorded, content)

    def _cached(self, group: DocumentGroup) -> tuple[str, ...] | None:
        """Returns the digests cached for a group's very sources, or None."""
        with self._lock:
            table = self._entries if group.is_weakly_held else self._held
            entry = table.get(group.key)
            if entry is None or not entry.holds(group.sources):
                return None
            table.move_to_end(group.key)
            return entry.digests

    def _store(
        self, group: DocumentGroup, digests: tuple[str, ...], content: Hashable = None
    ) -> None:
        """Stores a group's digests, then evicts least recently used entries over the caps."""
        if group.is_weakly_held:
            freed = partial(_note_freed, self._freed, group.key)
            refs = tuple(weakref.ref(source, freed) for source in group.sources)
            table, bound, entry = self._entries, self.max_groups, _Entry(refs, (), digests)
        else:
            table, bound, entry = self._held, SHOW_DOC_ENTRIES, _Entry((), group.sources, digests)
        table[group.key] = entry
        table.move_to_end(group.key)
        while len(table) > bound:
            table.popitem(last=False)
        if content is not None:
            self._checked[content] = None
            self._checked.move_to_end(content)
            while len(self._checked) > self.max_groups:
                self._checked.popitem(last=False)

    def _purge(self) -> None:
        """Drops the entries whose sources were freed since the last call; holds the lock."""
        while self._freed:
            key = self._freed.popleft()
            entry = self._entries.get(key)
            if entry is not None and not entry.is_alive():
                del self._entries[key]
