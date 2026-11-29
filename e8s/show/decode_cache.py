"""
decode_cache.py --- keeps decoded documents by path and digest so unchanged ones decode once

A cache is bounded twice: by entries and by an estimate of the bytes its decoded documents keep
alive. Each entry carries the weight its reader gives it, an estimate of the decoded document's
size (`decoded_sizes.decoded_bytes`: the stored bytes the decode parsed times a factor measured
for the document's kind), or UNSIZED_ENTRY_BYTES when the reader gives none. Past either bound
the least recently used entries leave; an entry heavier than the whole byte budget is never
kept, so its document decodes again the next time it is asked for. Eviction only costs decode
time: a document that left is decoded and checked again from its bytes.

Contains:
    DECODE_CACHE_SIZE: default bound on cached documents
    DECODE_CACHE_BYTES: default bound on the estimated bytes a repository's cache keeps alive
    UNSIZED_ENTRY_BYTES: weight of an entry whose reader gives none
    DecodedEntry: path, key, decoded document and weight of one cache entry
    DocumentCache: the lookup a decode reads documents through
    DocumentCache.get_or_decode(): returns a document for (path, key), decoding it when needed
    DecodeCache: bounded, thread-safe LRU of decoded documents keyed by path and blob digest
    DecodeCache.get_or_decode(): returns a cached document or decodes and stores it
    DecodeCache.weight_of(): returns the weight of a cached entry, or None
    DecodeCache.nbytes: returns the estimated bytes the cached documents keep alive
    DecodeCache.seed(): stores documents another cache of the same validation context decoded
    DecodeRecording: reads through another cache and lists every document it returns
    DecodeRecording.entries: returns the documents read so far, keyed as the cache keys them
"""

import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable
from typing import NamedTuple, Protocol, cast

# Default for a repository-wide cache shared by every show it stores, filled by commit checks and
# seeded by each load_show: with three documents per set (set, forms, paths), 4096 holds about
# 1,300 sets, 20 shows of 60, or one show at MAX_SETS with every document.
DECODE_CACHE_SIZE = 4096
# A 300-spot, 60-set show decodes to about 62 MiB, so 128 MiB keeps one such show and the
# revisions saved after it. A show at the caps decodes to about 1 GiB and is not kept whole: its
# first save after a load decodes the documents that left the cache.
DECODE_CACHE_BYTES = 128 * 2**20
# Format and font checks cache None; parsed sources give no stored size.
UNSIZED_ENTRY_BYTES = 1024

type DecodedEntry = tuple[str, str, object, int]


class _Entry(NamedTuple):
    document: object
    weight: int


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


class DecodeCache:
    """Remembers decoded immutable documents; the key is the path plus the blob digest.

    The path is part of the key because a document's checks depend on where it sits: the same
    bytes can be valid at one path and refused at another. The validation context is not part of
    the key, so one cache serves exactly one validation context.

    Attributes:
        max_entries: Most documents kept; the least recently used one leaves first.
        max_bytes: Most estimated bytes kept, or None for no byte bound.
        misses: Documents decoded so far because they were not cached.
    """

    def __init__(
        self, max_entries: int = DECODE_CACHE_SIZE, max_bytes: int | None = DECODE_CACHE_BYTES
    ) -> None:
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.misses = 0
        self._entries: OrderedDict[tuple[str, str], _Entry] = OrderedDict()
        self._nbytes = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def nbytes(self) -> int:
        """Returns the estimated bytes the cached documents keep alive."""
        with self._lock:
            return self._nbytes

    def get_or_decode[T](
        self,
        path: str,
        digest: str,
        decode: Callable[[], T],
        weight: Callable[[], int | None] | None = None,
    ) -> T:
        """Returns the document cached for (path, digest), decoding it on a miss.

        A decode that raises stores nothing. Two threads may decode the same miss; the results
        are equal, so the later store wins.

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
            if key in self._entries:
                self._entries.move_to_end(key)
                return cast(T, self._entries[key].document)
        document = decode()
        size = _weighed(weight)
        with self._lock:
            self.misses += 1
            self._store(key, _Entry(document, size))
            self._evict()
        return document

    def weight_of(self, path: str, digest: str) -> int | None:
        """Returns the weight of the entry cached for (path, digest), or None when none is.

        >>> cache = DecodeCache()
        >>> _ = cache.get_or_decode("/a", "d1", lambda: 1, lambda: 300)
        >>> cache.weight_of("/a", "d1"), cache.weight_of("/a", "d2"), cache.nbytes
        (300, None, 300)
        """
        with self._lock:
            entry = self._entries.get((path, digest))
            return None if entry is None else entry.weight

    def seed(self, entries: Iterable[DecodedEntry]) -> None:
        """Stores documents another cache decoded, without counting them as misses.

        Only documents decoded in this cache's validation context, under the keys get_or_decode
        was given, may be seeded: an entry is then exactly what a miss would decode. An entry
        already cached keeps its document and becomes the most recently used. The bounds apply
        as for misses, so seeding more than they hold keeps the entries seeded last.

        Args:
            entries: Path, key, decoded document and weight of each entry, as DecodeRecording
                lists them.

        >>> cache = DecodeCache(max_bytes=100)
        >>> cache.seed([("/a", "d1", 1, 60), ("/b", "d2", 2, 60), ("/c", "d3", 3, 200)])
        >>> cache.get_or_decode("/b", "d2", lambda: 0), cache.weight_of("/a", "d1"), cache.misses
        (2, None, 0)
        """
        with self._lock:
            for path, digest, document, weight in entries:
                key = (path, digest)
                if key in self._entries:
                    self._entries.move_to_end(key)
                else:
                    self._store(key, _Entry(document, weight))
                self._evict()

    def _store(self, key: tuple[str, str], entry: _Entry) -> None:
        """Stores an entry under the lock, unless it alone outweighs the byte budget."""
        old = self._entries.pop(key, None)
        if old is not None:
            self._nbytes -= old.weight
        if self.max_bytes is not None and entry.weight > self.max_bytes:
            return
        self._entries[key] = entry
        self._nbytes += entry.weight

    def _evict(self) -> None:
        """Drops least recently used entries under the lock until both bounds hold."""
        while len(self._entries) > self.max_entries or (
            self.max_bytes is not None and self._nbytes > self.max_bytes
        ):
            _, entry = self._entries.popitem(last=False)
            self._nbytes -= entry.weight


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
