"""
decode_cache.py --- keeps decoded documents by path and digest so unchanged ones decode once

A cache keeps two kinds of entries. Seeded entries are the documents a loaded show was decoded from,
held by weak references: each stays while its decoded objects are alive, held by the loaded show, a
show derived from it with replace(), or a workspace, whatever its size, and leaves once they are
freed, so a dropped show leaves nothing behind. A seeded document that cannot be weakly referenced
(show.json's parsed object, an empty tuple) is held strongly for as long as any weakly held document
seeded with it lives. The cache's own entries, the documents it decoded itself on a miss, are
bounded by entries and by an estimate of the bytes they keep alive, and the least recently used
leave first. Each entry carries the weight its reader gives it, an estimate of the decoded
document's size (`decoded_sizes.decoded_bytes`: the stored bytes the decode parsed times a factor
measured for the document's kind), or UNSIZED_ENTRY_BYTES when the reader gives none; an entry
heavier than the whole byte budget is never kept. Leaving only costs decode time: a document that
left is decoded and checked again from its bytes.

A cache may read through a shared cache of the same validation context: on a miss it takes the
document the shared cache was seeded with, while its objects live, and keeps it as its own instead
of decoding it. It never writes to the shared cache, so it adds nothing the shared cache keeps.

A lookup returns strong references, taken under the cache's lock, so a document a caller holds
cannot be freed mid-read. A freed document's weak reference callback may run in any thread,
inside a garbage collection that interrupts code holding the lock; it only queues the entry's
key, and the next call that takes the lock drops the entry.

Contains:
    DECODE_CACHE_SIZE: default bound on the documents a cache decodes and keeps itself
    DECODE_CACHE_BYTES: default bound on the estimated bytes of those documents
    UNSIZED_ENTRY_BYTES: weight of an entry whose reader gives none
    DecodedEntry: path, key, decoded document and weight of one cache entry
    DocumentCache: the lookup a decode reads documents through
    DocumentCache.get_or_decode(): returns a document for (path, key), decoding it when needed
    DecodeCache: thread-safe cache of decoded documents keyed by path and blob digest
    DecodeCache.get_or_decode(): returns a cached document or decodes and stores it
    DecodeCache.weight_of(): returns the weight of a cached entry, or None
    DecodeCache.nbytes: returns the estimated bytes of the documents the cache keeps itself
    DecodeCache.seeded_nbytes: returns the estimated bytes of the live seeded documents
    DecodeCache.seed(): keeps documents another cache decoded for as long as they are alive
    DecodeCache.seeded(): returns a live seeded document and its weight, or None
    DecodeRecording: reads through another cache and lists every document it returns
    DecodeRecording.entries: returns the documents read so far, keyed as the cache keys them
"""

import threading
import weakref
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable
from functools import partial
from typing import NamedTuple, Protocol, cast

# With three documents per set (set, forms, paths), 4096 holds about 1,300 sets.
DECODE_CACHE_SIZE = 4096
# Bounds only what the cache keeps itself, mostly the documents commit checks decode, which a
# one-spot save keeps small: the changed set of a 5,000-spot show is estimated at about 6.5 MiB.
# Seeded documents are not counted; they leave when their objects are freed.
DECODE_CACHE_BYTES = 64 * 2**20
# Format and font checks cache None; parsed sources give no stored size.
UNSIZED_ENTRY_BYTES = 1024

type DecodedEntry = tuple[str, str, object, int]
type _Key = tuple[str, str]


class _Entry(NamedTuple):
    document: object
    weight: int


class _WeakEntry(NamedTuple):
    """Holds a seeded document by weak references: the object, or each element of a tuple."""

    refs: tuple["weakref.ref[object]", ...]
    is_tuple: bool
    weight: int
    batch: int

    def is_of(self, document: object) -> bool:
        """Tells whether the entry refers to exactly these objects."""
        items = document if isinstance(document, tuple) else (document,)
        found = [ref() for ref in self.refs]
        return len(found) == len(items) and all(a is b for a, b in zip(found, items, strict=True))

    def document(self) -> object | None:
        """Returns the document while every object it holds is alive, else None."""
        found = [ref() for ref in self.refs]
        if any(item is None for item in found):
            return None
        return tuple(found) if self.is_tuple else found[0]


class _HeldEntry(NamedTuple):
    """Holds a seeded document no weak reference can hold, for as long as its batch lives."""

    entry: _Entry
    batch: int


class _Batch:
    """Counts the live weak entries of one seed call and lists the entries it holds strongly."""

    def __init__(self) -> None:
        self.live = 0
        self.held: list[_Key] = []


class DocumentCache(Protocol):
    """Looks up decoded documents by path and key; DecodeCache and DecodeRecording both do."""

    def get_or_decode[T](
        self,
        path: str,
        digest: str,
        decode: Callable[[], T],
        weight: Callable[[], int | None] | None = None,
    ) -> T:
        """Returns the document for (path, digest), calling `decode` when it is not cached."""
        ...


def _weighed(weight: Callable[[], int | None] | None) -> int:
    size = None if weight is None else weight()
    return UNSIZED_ENTRY_BYTES if size is None else size


def _note_freed(freed: deque[_Key], key: _Key, _ref: "weakref.ref[object]") -> None:
    """Queues the key of a seeded document whose object was freed; takes no lock."""
    freed.append(key)


def _weak_refs(
    document: object, on_free: Callable[["weakref.ref[object]"], None]
) -> tuple[tuple["weakref.ref[object]", ...], bool] | None:
    """Returns weak references to a document, or to each element of a tuple, else None."""
    items = document if isinstance(document, tuple) else (document,)
    if not items:
        return None
    try:
        refs = tuple(weakref.ref(item, on_free) for item in items)
    except TypeError:
        return None
    return refs, isinstance(document, tuple)


class DecodeCache:
    """Remembers decoded immutable documents; the key is the path plus the blob digest.

    The path is part of the key because a document's checks depend on where it sits: the same
    bytes can be valid at one path and refused at another. The validation context is not part of
    the key, so one cache serves exactly one validation context.

    Attributes:
        max_entries: Most documents the cache keeps itself.
        max_bytes: Most estimated bytes of those documents, or None for no byte bound.
        shared: Cache of the same validation context whose live seeded documents a miss takes
            before decoding, or None.
        misses: Documents decoded so far because they were not cached.
    """

    def __init__(
        self,
        max_entries: int = DECODE_CACHE_SIZE,
        max_bytes: int | None = DECODE_CACHE_BYTES,
        *,
        shared: "DecodeCache | None" = None,
    ) -> None:
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.shared = shared
        self.misses = 0
        self._entries: OrderedDict[_Key, _Entry] = OrderedDict()
        self._nbytes = 0
        self._seeded: dict[_Key, _WeakEntry] = {}
        self._held: dict[_Key, _HeldEntry] = {}
        self._batches: dict[int, _Batch] = {}
        self._next_batch = 0
        self._seeded_nbytes = 0
        self._freed: deque[_Key] = deque()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            self._drop_freed()
            return len(self._entries) + len(self._seeded) + len(self._held)

    @property
    def nbytes(self) -> int:
        """Returns the estimated bytes of the documents the cache keeps itself."""
        with self._lock:
            return self._nbytes

    @property
    def seeded_nbytes(self) -> int:
        """Returns the estimated bytes of the seeded documents still alive."""
        with self._lock:
            self._drop_freed()
            return self._seeded_nbytes

    def get_or_decode[T](
        self,
        path: str,
        digest: str,
        decode: Callable[[], T],
        weight: Callable[[], int | None] | None = None,
    ) -> T:
        """Returns the document cached for (path, digest), decoding it on a miss.

        A miss first takes the document the shared cache was seeded with, if it lives, and
        counts no miss. A decode that raises stores nothing. Two threads may decode the same
        miss; the results are equal, so the later store wins.

        Args:
            path: Document path.
            digest: Digest of the document bytes.
            decode: Builds the immutable decoded document from its bytes.
            weight: Estimates the decoded document's bytes after a miss; None weighs it as
                UNSIZED_ENTRY_BYTES.

        Returns:
            document: The decoded document.

        >>> cache = DecodeCache()
        >>> cache.get_or_decode("/a", "d1", lambda: 1), cache.get_or_decode("/a", "d1", lambda: 2)
        (1, 1)
        """
        key = (path, digest)
        with self._lock:
            found = self._lookup(key)
            if found is not None:
                return cast(T, found.document)
        taken = None if self.shared is None else self.shared.seeded(path, digest)
        if taken is not None:
            with self._lock:
                self._store(key, _Entry(*taken))
            return cast(T, taken[0])
        document = decode()
        size = _weighed(weight)
        with self._lock:
            self.misses += 1
            self._store(key, _Entry(document, size))
        return document

    def weight_of(self, path: str, digest: str) -> int | None:
        """Returns the weight of the entry cached for (path, digest), or None when none is.

        >>> cache = DecodeCache()
        >>> _ = cache.get_or_decode("/a", "d1", lambda: 1, lambda: 300)
        >>> cache.weight_of("/a", "d1"), cache.weight_of("/a", "d2"), cache.nbytes
        (300, None, 300)
        """
        with self._lock:
            found = self._lookup((path, digest))
            return None if found is None else found.weight

    def seed(self, entries: Iterable[DecodedEntry]) -> None:
        """Keeps documents another cache decoded for as long as their objects are alive.

        Only documents decoded in this cache's validation context, under the keys get_or_decode
        was given, may be seeded: an entry is then exactly what a miss would decode; a key
        named twice keeps its first document. A seeded
        entry holds its document weakly and is never evicted by the bounds; it leaves once an
        object it holds is freed. A document no weak reference can hold stays while any weakly
        held document of the same call lives; with none, it is stored as the cache's own,
        within the bounds.

        Args:
            entries: Path, key, decoded document and weight of each entry, as DecodeRecording
                lists them.

        >>> from e8s.examples import two_set_show
        >>> cache, sheet = DecodeCache(max_bytes=10), two_set_show().sheet
        >>> cache.seed([("/show/sheet.json", "d1", sheet, 600)])
        >>> cache.get_or_decode("/show/sheet.json", "d1", lambda: 0) is sheet, cache.seeded_nbytes
        (True, 600)
        >>> del sheet
        >>> cache.seeded_nbytes, len(cache)
        (0, 0)
        """
        with self._lock:
            self._drop_freed()
            batch_id, batch = self._next_batch, _Batch()
            self._next_batch += 1
            seen: set[_Key] = set()
            for path, digest, document, weight in entries:
                key = (path, digest)
                if key not in seen and not self._holds(key, document):
                    self._seed_one(key, _Entry(document, weight), batch_id, batch)
                seen.add(key)
            if batch.live:
                self._batches[batch_id] = batch
                return
            for key in batch.held:
                held = self._held.pop(key)
                self._seeded_nbytes -= held.entry.weight
                self._store(key, held.entry)

    def seeded(self, path: str, digest: str) -> tuple[object, int] | None:
        """Returns the document seeded for (path, digest) and its weight while it lives, else None.

        Documents the cache decoded itself are not returned.

        >>> from e8s.examples import two_set_show
        >>> cache, sheet = DecodeCache(), two_set_show().sheet
        >>> cache.seed([("/show/sheet.json", "d1", sheet, 600)])
        >>> cache.seeded("/show/sheet.json", "d1") == (sheet, 600)
        True
        >>> _ = cache.get_or_decode("/a", "d2", lambda: 1)
        >>> cache.seeded("/a", "d2") is None
        True
        """
        with self._lock:
            self._drop_freed()
            found = self._live_seed((path, digest))
        return None if found is None else (found.document, found.weight)

    def _holds(self, key: _Key, document: object) -> bool:
        """Tells whether a key is seeded with these very objects; holds the lock."""
        held = self._held.get(key)
        if held is not None:
            return held.entry.document is document
        seeded = self._seeded.get(key)
        return seeded is not None and seeded.is_of(document)

    def _seed_one(self, key: _Key, entry: _Entry, batch_id: int, batch: _Batch) -> None:
        """Seeds one entry, weakly when its document allows it, else held with its batch.

        An entry seeded earlier under the key, for objects that may still live, gives way: the
        newest load's objects are the ones its save will look up.
        """
        old = self._entries.pop(key, None)
        if old is not None:
            self._nbytes -= old.weight
        if key in self._seeded:
            self._drop_seeded(key)
        replaced = self._held.pop(key, None)
        if replaced is not None:
            self._seeded_nbytes -= replaced.entry.weight
        self._seeded_nbytes += entry.weight
        refs = _weak_refs(entry.document, partial(_note_freed, self._freed, key))
        if refs is None:
            self._held[key] = _HeldEntry(entry, batch_id)
            batch.held.append(key)
            return
        self._seeded[key] = _WeakEntry(*refs, entry.weight, batch_id)
        batch.live += 1

    def _live_seed(self, key: _Key) -> _Entry | None:
        """Returns the live seeded entry for a key as strong references; holds the lock."""
        seeded = self._seeded.get(key)
        if seeded is not None:
            document = seeded.document()
            if document is not None:
                return _Entry(document, seeded.weight)
            self._drop_seeded(key)
        held = self._held.get(key)
        return None if held is None else held.entry

    def _lookup(self, key: _Key) -> _Entry | None:
        """Returns the live entry for a key as strong references; holds the lock."""
        self._drop_freed()
        found = self._live_seed(key)
        if found is not None:
            return found
        entry = self._entries.get(key)
        if entry is not None:
            self._entries.move_to_end(key)
        return entry

    def _drop_freed(self) -> None:
        """Drops the seeded entries whose objects were freed since the last call; holds the lock."""
        while self._freed:
            key = self._freed.popleft()
            seeded = self._seeded.get(key)
            if seeded is not None and seeded.document() is None:
                self._drop_seeded(key)

    def _drop_seeded(self, key: _Key) -> None:
        """Drops a freed seeded entry, and its batch's held entries once none of it lives."""
        dropped = self._seeded.pop(key)
        self._seeded_nbytes -= dropped.weight
        batch = self._batches[dropped.batch]
        batch.live -= 1
        if batch.live:
            return
        del self._batches[dropped.batch]
        for key_held in batch.held:
            held = self._held.get(key_held)
            if held is not None and held.batch == dropped.batch:
                self._seeded_nbytes -= self._held.pop(key_held).entry.weight

    def _store(self, key: _Key, entry: _Entry) -> None:
        """Stores an entry the cache keeps itself, then evicts until both bounds hold.

        Holds the lock. An entry heavier than the whole byte budget is not kept.
        """
        old = self._entries.pop(key, None)
        if old is not None:
            self._nbytes -= old.weight
        if self.max_bytes is None or entry.weight <= self.max_bytes:
            self._entries[key] = entry
            self._nbytes += entry.weight
        while len(self._entries) > self.max_entries or (
            self.max_bytes is not None and self._nbytes > self.max_bytes
        ):
            _, evicted = self._entries.popitem(last=False)
            self._nbytes -= evicted.weight


class DecodeRecording:
    """Reads through another cache and lists every document it returns, hit or miss.

    A decode run through it leaves the documents it read, keyed and weighed as the cache keys
    and weighs them, so a second cache of the same validation context can be seeded with them.
    It keeps no entries of its own and counts no misses; the cache it reads through does both.
    """

    def __init__(self, inner: DecodeCache) -> None:
        self._inner = inner
        self._read: list[DecodedEntry] = []

    @property
    def entries(self) -> tuple[DecodedEntry, ...]:
        """Returns the documents read so far, in the order they were read."""
        return tuple(self._read)

    def get_or_decode[T](
        self,
        path: str,
        digest: str,
        decode: Callable[[], T],
        weight: Callable[[], int | None] | None = None,
    ) -> T:
        """Returns the inner cache's document for (path, digest) and lists it with its weight.

        >>> inner = DecodeCache()
        >>> recording = DecodeRecording(inner)
        >>> recording.get_or_decode("/a", "d1", lambda: 1, lambda: 50), inner.misses
        (1, 1)
        >>> recording.entries
        (('/a', 'd1', 1, 50),)
        """
        document = self._inner.get_or_decode(path, digest, decode, weight)
        size = self._inner.weight_of(path, digest)
        self._read.append((path, digest, document, _weighed(weight) if size is None else size))
        return document
