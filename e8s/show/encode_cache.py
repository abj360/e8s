"""
encode_cache.py --- encodes a show document by document, re-encoding only documents that changed

Each stored document is encoded from a few source objects only: a set, the forms of one set, a
transition's paths, the cast, the sheet, the timeline, or show.json's own fields and the set order.
A paths document also takes its destination set's counts, which are part of its group's key. Models
are frozen, so while a source object lives its identity names its content. The cache remembers, per
group of sources, the blob digest of each document they encode to, and compares those digests with
the stored tree's: a one-spot edit builds one new set and shares every other object, so only that
set's documents are encoded, whatever the size of the show.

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
checked once per content, against the blob bytes the load already read and checked when the
workspace still holds them, else by the digests of the encoding, so seeding reads no stored
bytes again. Decoding is a function of the
documents' bytes and the inputs a group names, so a later decode of the same bytes with the
same inputs encodes to them too.

Contains:
    ENCODE_CACHE_GROUPS: default bound on the groups a cache keeps entries for
    SHOW_DOC_ENTRIES: bound on the show.json entries a cache keeps
    ShowEncoding: holds every stored path of a show and the documents that differ from a tree
    EncodeCache: bounded, thread-safe cache of document digests keyed by source identity
    EncodeCache.changed(): encodes only the documents of a show that differ from stored digests,
        optionally among named paths
    EncodeCache.encode_probes(): encodes the documents of some groups that differ from stored
        digests
    EncodeCache.seed(): records the digests of a decoded show, where its documents encode back,
        and tells whether the stored tree holds exactly the show's encoding
"""

import operator
import threading
import weakref
from collections import OrderedDict, deque
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from functools import partial
from typing import NamedTuple

from e8s.show.blob_digests import blob_digest
from e8s.show.document_grouping import (
    MAX_SHOW_GROUPS,
    DocumentGroup,
    GroupProbe,
    document_groups,
    group_probes,
)
from e8s.show.document_paths import is_show_doc
from e8s.show.models import Show

ENCODE_CACHE_GROUPS = 4 * MAX_SHOW_GROUPS
SHOW_DOC_ENTRIES = 4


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
    """Holds a group's paths and document digests, and its sources: weak references, or held."""

    refs: tuple["weakref.ref[object]", ...]
    held: tuple[object, ...]
    paths: tuple[str, ...]
    digests: tuple[str, ...]

    def holds(self, sources: tuple[object, ...]) -> bool:
        """Tells whether the entry was made from exactly these source objects, all still live."""
        live = [ref() for ref in self.refs] if self.refs else self.held
        return len(live) == len(sources) and all(map(operator.is_, live, sources))

    def is_alive(self) -> bool:
        """Tells whether every source the entry references weakly is still live."""
        return all(ref() is not None for ref in self.refs)


def _content(group: DocumentGroup, digests: Mapping[str, str]) -> Hashable:
    """Names a group's documents and reads by digest, with its inputs; None if one is missing."""
    stored = tuple(digests.get(path) for path in group.paths)
    if None in stored:
        return None
    return (group.paths, stored, tuple(digests.get(path) for path in group.reads), group.inputs)


def _encodes_to(raw: bytes, digest: str, held: Callable[[str], bytes | None] | None) -> bool:
    """Tells whether an encoding is the stored blob: by its checked bytes when held, else hashed."""
    stored = None if held is None else held(digest)
    return blob_digest(raw) == digest if stored is None else raw == stored


def _is_stored(paths: tuple[str, ...], digests: tuple[str, ...], stored: Mapping[str, str]) -> bool:
    return tuple(map(stored.get, paths)) == digests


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

        A group whose sources are cached is compared by digest, found by its key and sources
        without building the group or encoding; any other group is built and encoded, and its
        digests are cached under its sources.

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
        wanted = None if only is None else frozenset(only)
        return self.encode_probes(group_probes(show, only=wanted), stored, only=wanted)

    def encode_probes(
        self,
        probes: Sequence[GroupProbe],
        stored: Mapping[str, str],
        *,
        only: frozenset[str] | None = None,
    ) -> ShowEncoding:
        """Encodes the documents of some groups whose digests differ from the stored ones.

        Args:
            probes: The groups, unbuilt.
            stored: Path to the stored blob digest.
            only: Paths to encode; None for every path of the groups.

        Returns:
            encoding: The paths of the groups, among `only`, and the documents that differ.

        >>> from e8s.examples import two_set_show
        >>> from e8s.show.document_grouping import group_probes
        >>> encoded = EncodeCache().encode_probes(group_probes(two_set_show())[:1], {})
        >>> sorted(encoded.changed)
        ['/show/show.json']
        """
        with self._lock:
            self._purge()
        paths: list[str] = []
        changed: dict[str, bytes] = {}
        wanted = only
        with self._lock:
            hits = [self._stored_hit(probe, stored) for probe in probes]
        for probe, hit in zip(probes, hits, strict=True):
            if hit is not None:
                paths.extend(hit if wanted is None or not wanted.isdisjoint(hit) else ())
                continue
            group = probe.build()
            if wanted is not None and wanted.isdisjoint(group.paths):
                continue
            paths.extend(group.paths)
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

    def seed(
        self,
        show: Show,
        digests: Mapping[str, str],
        *,
        held: Callable[[str], bytes | None] | None = None,
    ) -> bool:
        """Records a decoded show's stored digests under its sources, where they encode back.

        A group is recorded only when its encoding equals the stored bytes: checked by encoding
        the first time its content is seen and comparing each document with the checked bytes
        `held` returns for its digest, or, when it returns none, the digest of the encoding with
        the stored one; by content after that. A group with a document missing, or one that
        encodes otherwise, is left to encode on the next save.

        Args:
            show: The show decode_show() returned for current-format documents whose bytes hash
                to `digests`.
            digests: Stored path to the blob digest of each of those documents.
            held: Returns the bytes already read and checked for a digest, or None, without
                reading; None hashes every encoding.

        Returns:
            is_exact: Whether the stored show documents are exactly the show's encoding: every
                group encodes to its stored bytes and no other show document is stored.

        >>> from e8s.examples import two_set_show
        >>> from e8s.show.documents import decode_show, encode_show
        >>> from e8s.show.integrity import blob_digest
        >>> docs = encode_show(two_set_show())
        >>> digests = {p: blob_digest(raw) for p, raw in docs.items()}
        >>> cache, show = EncodeCache(), decode_show(docs)
        >>> cache.seed(show, digests)
        True
        >>> cache.changed(show, digests).changed, cache.misses
        ({}, 0)
        """
        with self._lock:
            self._purge()
        encoded = 0
        is_exact = True
        for group in document_groups(show):
            encoded += len(group.paths)
            is_exact = self._seed_group(group, digests, held) and is_exact
        return is_exact and encoded == sum(1 for path in digests if is_show_doc(path))

    def _seed_group(
        self,
        group: DocumentGroup,
        digests: Mapping[str, str],
        held: Callable[[str], bytes | None] | None,
    ) -> bool:
        """Records one group's stored digests where it encodes back; True when it does."""
        content = _content(group, digests)
        if content is None:
            return False
        with self._lock:
            entry = self._cached(group)
            if entry is not None:
                return _is_stored(entry.paths, entry.digests, digests)
        recorded = tuple(digests[path] for path in group.paths)
        with self._lock:
            is_checked = content in self._checked
            if is_checked:
                self._store(group, recorded, content)
        if is_checked:
            return True
        documents = group.encode()
        matches = all(map(partial(_encodes_to, held=held), documents, recorded))
        with self._lock:
            self.checks += len(documents)
            if matches:
                self._store(group, recorded, content)
        return matches

    def _cached(self, group: DocumentGroup | GroupProbe) -> _Entry | None:
        """Returns the entry cached for a group's very sources, or None; holds the lock."""
        table = self._entries if group.is_weakly_held else self._held
        entry = table.get(group.key)
        if entry is None or not entry.holds(group.sources):
            return None
        table.move_to_end(group.key)
        return entry

    def _stored_hit(self, probe: GroupProbe, stored: Mapping[str, str]) -> tuple[str, ...] | None:
        """Returns the paths of a group cached for its sources with the stored digests; locked."""
        entry = self._cached(probe)
        if entry is None or not _is_stored(entry.paths, entry.digests, stored):
            return None
        return entry.paths

    def _store(
        self, group: DocumentGroup, digests: tuple[str, ...], content: Hashable = None
    ) -> None:
        """Stores a group's digests, then evicts least recently used entries over the caps."""
        if group.is_weakly_held:
            freed = partial(_note_freed, self._freed, group.key)
            refs = tuple(weakref.ref(source, freed) for source in group.sources)
            entry = _Entry(refs, (), group.paths, digests)
            table, bound = self._entries, self.max_groups
        else:
            entry = _Entry((), group.sources, group.paths, digests)
            table, bound = self._held, SHOW_DOC_ENTRIES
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
