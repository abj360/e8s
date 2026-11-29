"""
decode_cache.py --- keeps decoded documents by path and digest so unchanged ones decode once

Contains:
    DECODE_CACHE_SIZE: default bound on cached documents
    DecodedEntry: path, key and decoded document of one cache entry
    DocumentCache: the lookup a decode reads documents through
    DocumentCache.get_or_decode(): returns a document for (path, key), decoding it when needed
    DecodeCache: bounded, thread-safe LRU of decoded documents keyed by path and blob digest
    DecodeCache.get_or_decode(): returns a cached document or decodes and stores it
    DecodeCache.seed(): stores documents another cache of the same validation context decoded
    DecodeRecording: reads through another cache and lists every document it returns
    DecodeRecording.entries: returns the documents read so far, keyed as the cache keys them
"""

import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable
from typing import Protocol, cast

# Default for a repository-wide cache shared by every show it stores, filled by commit checks and
# seeded by each load_show: with three documents per set (set, forms, paths), 4096 holds about
# 1,300 sets, 20 shows of 60, or one show at MAX_SETS with every document.
DECODE_CACHE_SIZE = 4096

type DecodedEntry = tuple[str, str, object]


class DocumentCache(Protocol):
    """Looks up decoded documents by path and key; DecodeCache and DecodeRecording both do."""

    def get_or_decode[T](self, path: str, digest: str, decode: Callable[[], T]) -> T:
        """Returns the document for (path, digest), calling `decode` when it is not cached."""
        ...


class DecodeCache:
    """Remembers decoded immutable documents; the key is the path plus the blob digest.

    The path is part of the key because a document's checks depend on where it sits: the same
    bytes can be valid at one path and refused at another. The validation context is not part of
    the key, so one cache serves exactly one validation context.

    Attributes:
        max_entries: Most documents kept; the least recently used one leaves first.
        misses: Documents decoded so far because they were not cached.
    """

    def __init__(self, max_entries: int = DECODE_CACHE_SIZE) -> None:
        self.max_entries = max_entries
        self.misses = 0
        self._entries: OrderedDict[tuple[str, str], object] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get_or_decode[T](self, path: str, digest: str, decode: Callable[[], T]) -> T:
        """Returns the document cached for (path, digest), decoding it on a miss.

        A decode that raises stores nothing. Two threads may decode the same miss; the results
        are equal, so the later store wins.

        Args:
            path: Document path.
            digest: Digest of the document bytes.
            decode: Builds the immutable decoded document from its bytes.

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
                return cast(T, self._entries[key])
        document = decode()
        with self._lock:
            self.misses += 1
            self._entries[key] = document
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
        return document

    def seed(self, entries: Iterable[DecodedEntry]) -> None:
        """Stores documents another cache decoded, without counting them as misses.

        Only documents decoded in this cache's validation context, under the keys get_or_decode
        was given, may be seeded: an entry is then exactly what a miss would decode. An entry
        already cached keeps its document and becomes the most recently used.

        Args:
            entries: Path, key and decoded document of each entry, as DecodeRecording lists them.

        >>> cache = DecodeCache()
        >>> cache.seed([("/a", "d1", 1)])
        >>> cache.get_or_decode("/a", "d1", lambda: 2), cache.misses
        (1, 0)
        """
        with self._lock:
            for path, digest, document in entries:
                key = (path, digest)
                self._entries.setdefault(key, document)
                self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)


class DecodeRecording:
    """Reads through another cache and lists every document it returns, hit or miss.

    A decode run through it leaves the documents it read, keyed as the cache keys them, so a
    second cache of the same validation context can be seeded with them. It keeps no entries of
    its own and counts no misses; the cache it reads through does both.
    """

    def __init__(self, inner: DecodeCache) -> None:
        self._inner = inner
        self._read: list[DecodedEntry] = []

    @property
    def entries(self) -> tuple[DecodedEntry, ...]:
        """Returns the documents read so far, in the order they were read."""
        return tuple(self._read)

    def get_or_decode[T](self, path: str, digest: str, decode: Callable[[], T]) -> T:
        """Returns the inner cache's document for (path, digest) and lists it.

        >>> inner = DecodeCache()
        >>> recording = DecodeRecording(inner)
        >>> recording.get_or_decode("/a", "d1", lambda: 1), recording.entries, inner.misses
        (1, (('/a', 'd1', 1),), 1)
        """
        document = self._inner.get_or_decode(path, digest, decode)
        self._read.append((path, digest, document))
        return document
