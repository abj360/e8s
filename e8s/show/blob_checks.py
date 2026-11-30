"""
blob_checks.py --- the layout-2 file backend's checks on stored blobs: verified reads, unsent blobs

Contains:
    verified_blob(): reads a stored blob, raising CORRUPT unless its bytes hash to its file name
    stored_blob(): returns the verified bytes of a blob a read names by its digest
    RememberedTrees: remembers the blob digests of the last tree a backend read, per show
    RememberedTrees.remember(): records a landed revision's tree digests for its show
    RememberedTrees.digests(): returns a landed revision's tree digests, reading them if not known
    require_unsent_blobs(): requires every tree blob a commit does not send to be stored for the
        show, before anything is written
"""

import threading
from collections import OrderedDict
from collections.abc import Callable, Collection, Mapping
from pathlib import Path

from e8s.show import durable_io
from e8s.show.backend import REVISION_ID_PATTERN
from e8s.show.backend_checks import (
    Record,
    corrupt,
    missing_file,
    require_blob_digest,
    unstored_blobs,
)
from e8s.show.durable_reads import lstat_mode, read_capped
from e8s.show.layout1 import BLOB_MAX_BYTES
from e8s.show.storage import ROOT_REVISION

REMEMBERED_SHOWS = 4


class RememberedTrees:
    """Remembers the blob digests of the last tree a backend read, for a few shows.

    A landed revision's record never changes, and the backend verifies it when it reads it, so
    the digests of a tree it read are what the record holds. A transaction reads its parent's
    tree, then commits; the commit reads the parent's record again only when the parent is not
    the last tree the backend read for the show. A landing is not remembered, so a caller that
    commits without reading the tree first has the record read at that commit.
    Memory: one frozenset of digests per show, for the `max_shows` shows read last.
    """

    def __init__(self, max_shows: int = REMEMBERED_SHOWS) -> None:
        self._max_shows = max_shows
        self._trees: OrderedDict[str, tuple[str, frozenset[str]]] = OrderedDict()
        self._lock = threading.Lock()

    def remember(self, show_id: str, revision_id: str, tree: Mapping[str, str]) -> None:
        """Records the digests of a landed revision's tree as the show's last one seen."""
        digests = frozenset(tree.values())
        with self._lock:
            self._trees[show_id] = (revision_id, digests)
            self._trees.move_to_end(show_id)
            while len(self._trees) > self._max_shows:
                self._trees.popitem(last=False)

    def digests(
        self, show_id: str, revision_id: str, read: Callable[[str], Record]
    ) -> Collection[str]:
        """Returns the digests of a landed revision's tree; `read` reads one not remembered.

        >>> trees = RememberedTrees()
        >>> trees.remember("s", "r1", {"/a": "d1"})
        >>> sorted(trees.digests("s", "r1", lambda revision: None))
        ['d1']
        """
        with self._lock:
            found = self._trees.get(show_id)
        if found is not None and found[0] == revision_id:
            return found[1]
        return read(revision_id).tree.values()


def verified_blob(show_id: str, path: Path) -> bytes:
    """Reads a stored blob, raising CORRUPT unless its bytes hash to its file name.

    Args:
        show_id: Show the blob belongs to, named in the error.
        path: The stored blob file, named by its digest.

    Returns:
        data: The blob's bytes.
    """
    data = read_capped(
        path, "blob", BLOB_MAX_BYTES, lambda source, why: corrupt(show_id, source, why)
    )
    require_blob_digest(show_id, path, data)
    return data


def stored_blob(show_id: str, objects: Path, digest: str) -> bytes:
    """Returns the verified bytes of a blob a read names by its digest.

    Args:
        show_id: Show the blob belongs to, named in the error.
        objects: The show's blob folder.
        digest: The blob's 64-digit hex digest.

    Returns:
        data: The blob's bytes, checked against the digest.
    """
    if not REVISION_ID_PATTERN.fullmatch(digest):
        raise corrupt(show_id, objects, f"{digest!r} is not a 64-digit hex id")
    if lstat_mode(show_id, objects / digest) is None:
        raise missing_file(show_id, objects / digest, "a tree names this blob")
    return verified_blob(show_id, objects / digest)


def require_unsent_blobs(
    show_id: str,
    objects: Path,
    parent: str,
    tree: Mapping[str, str],
    blobs: Mapping[str, bytes],
    parent_digests: Callable[[str], Collection[str]],
) -> None:
    """Requires every tree blob not sent to be stored for this show, before anything is written.

    A blob the parent's tree names is reached by a landed slot, so gc keeps it. Any other one
    is freshened, then read and checked against its digest: gc removes only a file that is old
    and unchanged since it listed it, so a freshened blob stays until this commit's slot lands,
    and one gc already moved aside fails the freshen and refuses the commit.

    Args:
        show_id: Show the commit lands in.
        objects: The show's blob folder.
        parent: The commit's parent revision; its record is read only when a blob is not sent.
        tree: Path to blob digest of the commit's tree.
        blobs: Digest to bytes of the blobs the commit sends.
        parent_digests: Returns the blob digests of a landed revision's tree.
    """
    unsent = {digest for digest in tree.values() if digest not in blobs}
    if not unsent:
        return
    if parent != ROOT_REVISION:
        unsent.difference_update(parent_digests(parent))
    missing = sorted(digest for digest in unsent if not durable_io.freshen(objects / digest))
    if missing:
        raise unstored_blobs(show_id, missing)
    for digest in sorted(unsent):
        verified_blob(show_id, objects / digest)
