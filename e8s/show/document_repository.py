"""
document_repository.py --- implements the Repository protocol over a storage backend

Contains:
    SHOW_ID_PATTERN: matches the show IDs a repository can store
    REVISION_HASH_DOMAIN: names the hash domain every stored revision ID is computed under
    FOLDER_INDEXES: bound on the shows whose head folder index a repository keeps
    revision_id(): computes a revision's ID from its parent, time and changed digests
    require_new_show_id(): refuses an ID no new show may take
    DocumentRepository: implements Repository over a backend of revisions, trees and blobs
    encode_cache_of(): returns the encode cache a repository shares across its saves
    decode_cache_of(): returns the decode cache a repository's commit check reads through
    decoded_bases_of(): returns the shows a repository's commit check may assemble a commit from
"""

import functools
import re
import threading
from collections import OrderedDict
from collections.abc import Collection, Mapping
from datetime import datetime

from e8s.core.error_codes import ErrorCode
from e8s.core.errors import (
    SchemaError,
    StorageError,
    UnknownRefError,
)
from e8s.core.ids import WINDOWS_DEVICE_NAMES, check_id, is_device_name
from e8s.core.util import close_matches, content_hash
from e8s.show.backend import (
    RepositoryBackend,
    conflict_error,
    digest,
)
from e8s.show.commit_decode import DecodedBases
from e8s.show.decode_cache import DecodeCache
from e8s.show.documents import (
    decode_show,
    split_path,
)
from e8s.show.encode_cache import EncodeCache
from e8s.show.files import show_changes
from e8s.show.history_models import Revision
from e8s.show.integrity import (
    LazyBlobs,
    require_known_path,
    require_valid_digests,
)
from e8s.show.models import Show
from e8s.show.set_folder_checks import FolderChange, SetFolderIndex
from e8s.show.storage import ROOT_REVISION
from e8s.show.tree_parts import TreeParts

SHOW_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
# Frozen at the old library name: every stored revision ID is hashed under it.
REVISION_HASH_DOMAIN = "showpy.revision"
# Shows whose head folder index a repository keeps; each holds a few counters per set.
FOLDER_INDEXES = 64


def revision_id(parent: str, at: datetime, changes: Mapping[str, str | None]) -> str:
    """Computes a revision's ID from its parent, time and the blob digest of each changed path.

    Args:
        parent: ID of the previous revision; empty for the first.
        at: When the revision was saved.
        changes: Each changed path with its new blob digest, or None when the path was deleted.

    Returns:
        revision_id: The 64-digit hex ID every stored revision is named by.

    >>> from datetime import UTC
    >>> len(revision_id("", datetime(2026, 11, 24, tzinfo=UTC), {"/a.txt": "0" * 64}))
    64
    """
    body = {"parent": parent, "at": at.isoformat(), "changes": dict(changes)}
    return content_hash(body, domain=REVISION_HASH_DOMAIN)


def _require_show_id(show_id: str) -> None:
    if not SHOW_ID_PATTERN.fullmatch(show_id) or ".." in show_id:
        raise StorageError(
            f"show id {show_id!r} cannot be stored",
            hint="use letters, digits, _, . and - only, starting with a letter or digit",
            context={"show": show_id},
            code=ErrorCode.BAD_PATH,
        )


def _require_not_device_name(show_id: str) -> None:
    """Refuses a Windows device name for a new show before its folder is looked up.

    On Windows that lookup opens the device itself. Shows already stored under such a name still
    load and take commits on their head.
    """
    if is_device_name(show_id):
        raise StorageError(
            f"show id {show_id!r} is a Windows device name and cannot start a new show",
            hint=f"pick another ID: {', '.join(sorted(WINDOWS_DEVICE_NAMES))}, alone or before a"
            " dot, name devices on Windows",
            context={"show": show_id},
            code=ErrorCode.BAD_PATH,
        )


def _id_rule_refusal(show_id: str) -> StorageError | None:
    """Returns the refusal for a show ID that fails the ID rule or is not NFC, else None."""
    try:
        normalized = check_id(show_id, kind="show")
    except SchemaError as error:
        refusal = StorageError(
            f"show id {show_id!r} cannot start a new show",
            hint=error.hint,
            context={"show": show_id},
            code=ErrorCode.BAD_PATH,
        )
        refusal.__cause__ = error
        return refusal
    if normalized == show_id:
        return None
    return StorageError(
        f"show id {show_id!r} is not in NFC form and cannot start a new show",
        hint=f"use the NFC form {normalized!r}",
        context={"show": show_id},
        code=ErrorCode.BAD_PATH,
    )


def require_new_show_id(show_id: str) -> None:
    """Refuses an ID no new show may take: a Windows device name, outside the ID rule, or not NFC.

    Args:
        show_id: ID of a show that is not stored yet.

    >>> require_new_show_id("show_1")
    >>> try:
    ...     require_new_show_id("show-1")
    ... except StorageError as error:
    ...     print(error.code)
    BAD_PATH
    """
    _require_not_device_name(show_id)
    refusal = _id_rule_refusal(show_id)
    if refusal is not None:
        raise refusal


def _require_revision_lookup(backend: object) -> None:
    """Refuses a backend written before revision() joined the protocol, naming the fix."""
    if callable(getattr(backend, "revision", None)):
        return
    name = type(backend).__name__
    raise StorageError(
        f"backend {name} has no revision() method",
        hint="add revision(show_id, revision_id); a backend with no faster lookup can return"
        " revision_in_log(show_id, self.log(show_id), revision_id)",
        context={"backend": name},
        code=ErrorCode.STORAGE,
    )


class DocumentRepository:
    """Implements Repository over a backend that stores revisions, trees and blobs.

    Every write checks validity: known paths, decodable structured files and a show that
    decodes. No write checks pins or locks. Edit functions enforce those for every caller, the
    designer included; a host that writes raw documents owns them.

    Attributes:
        backend: Where revisions, trees and blobs live; read-only.
    """

    def __init__(self, backend: RepositoryBackend):
        _require_revision_lookup(backend)
        self._backend = backend
        self._decode_cache = DecodeCache()
        self._encode_cache = EncodeCache()
        self._decoded_bases = DecodedBases()
        self._folder_indexes: OrderedDict[str, tuple[str, SetFolderIndex]] = OrderedDict()
        self._index_lock = threading.Lock()
        self._heads: dict[str, Revision] = {}

    @property
    def backend(self) -> RepositoryBackend:
        """Returns the backend that stores revisions, trees and blobs; it is fixed at creation."""
        return self._backend

    def shows(self) -> list[str]:
        """Returns the IDs of stored shows, sorted."""
        return sorted(self._backend.shows())

    def revisions(self, show_id: str) -> list[Revision]:
        """Returns every revision of a show, oldest first; the cost grows with the history."""
        _require_show_id(show_id)
        return self._backend.log(show_id)

    def head(self, show_id: str) -> str:
        """Returns the head revision ID, or ROOT_REVISION before the first save."""
        _require_show_id(show_id)
        return self._backend.head(show_id)

    def get_revision(self, show_id: str, revision_id: str) -> Revision:
        """Returns one revision, raising UnknownRefError with close matches.

        The backend reads it without reading the log, so the cost does not grow with the
        history. An unknown revision, and one whose record names a slot that does not hold it,
        read the whole log, so they fail as a log lookup does, close matches included. Damage to
        the revision's own slot or record fails CORRUPT or TORN_SLOT; damage elsewhere is
        reported by revisions() and fsck, not here.
        """
        _require_show_id(show_id)
        return self._backend.revision(show_id, revision_id)

    def _tree(self, show_id: str, revision: str | None) -> Mapping[str, str]:
        rev = self.head(show_id) if revision is None else revision
        if rev == ROOT_REVISION:
            return {}
        return self._backend.tree(show_id, rev)

    def paths(self, show_id: str, revision: str | None = None) -> list[str]:
        """Returns the stored document paths at a revision (default head), sorted."""
        return sorted(self._tree(show_id, revision))

    def read(self, show_id: str, path: str, revision: str | None = None) -> bytes | None:
        """Returns a document at a revision (default head), or None when absent."""
        digest = self._tree(show_id, revision).get(path)
        return None if digest is None else self._backend.blob(show_id, digest)

    def documents(self, show_id: str, revision: str | None = None) -> Mapping[str, bytes]:
        """Returns the stored documents at a revision (default head), reading blobs on lookup.

        The revision is resolved once; each blob is read the first time a path holding it is
        looked up, so listing paths or decoding the show never loads renders or exports.

        >>> from datetime import UTC, datetime
        >>> from e8s.show.memory_backend import InMemoryRepository
        >>> repo = InMemoryRepository()
        >>> at = datetime(2026, 11, 11, tzinfo=UTC)
        >>> _ = repo.transaction("s", {"/renders/a.txt": b"hi"}, expected_revision="", at=at)
        >>> repo.documents("s")["/renders/a.txt"]
        b'hi'
        """
        load = functools.partial(self._backend.blob, show_id)
        return LazyBlobs(self._tree(show_id, revision), functools.cache(load), uncached=load)

    def _require_new_show_id(self, show_id: str) -> None:
        """Refuses a write from the root under an ID a new show may not take.

        The device check touches no path. The ID rule refuses only a show that is not stored:
        a show stored under an older ID, written from the root, gets the ConflictError of any
        stale write. A head lookup that fails for such an ID, such as a name too long for the
        file system, counts as not stored.
        """
        _require_not_device_name(show_id)
        refusal = _id_rule_refusal(show_id)
        if refusal is None:
            return
        try:
            is_stored = self.head(show_id) != ROOT_REVISION
        except StorageError as error:
            raise refusal from error
        if not is_stored:
            raise refusal

    def _require_head(self, show_id: str, expected: str) -> str:
        head = self.head(show_id)
        if head != expected:
            raise conflict_error(show_id, expected, self._backend.log(show_id, since=expected))
        return head

    def _head_revision(self, show_id: str, head: str) -> Revision:
        """Returns the head revision from the last one this repository landed or read."""
        remembered = self._heads.get(show_id)
        if remembered is None or remembered.id != head:
            remembered = self.get_revision(show_id, head)
            self._heads[show_id] = remembered
        return remembered

    def _require_valid_tree(
        self,
        show_id: str,
        old: Mapping[str, str],
        new: Mapping[str, str],
        added: Mapping[str, bytes],
        changed: Collection[str] | None = None,
        base_revision: str | None = None,
        folders: FolderChange | None = None,
    ) -> Show | None:
        """Checks a commit's trees; returns the show it leaves when a show document changed."""

        def blob(blob_digest: str) -> bytes:
            return (
                added[blob_digest]
                if blob_digest in added
                else self._backend.blob(show_id, blob_digest)
            )

        base = None if base_revision is None else self._decoded_bases.get(show_id, base_revision)
        return require_valid_digests(
            old, new, blob, self._decode_cache, changed=changed, base=base, folders=folders
        )

    def transaction(
        self,
        show_id: str,
        changes: Mapping[str, bytes | None],
        *,
        expected_revision: str,
        at: datetime,
    ) -> Revision:
        """Writes or deletes documents atomically as one revision with a deterministic ID.

        Args:
            show_id: Show written.
            changes: Path to new bytes, or None to delete.
            expected_revision: Head the caller read at; ConflictError when the head moved.
            at: Time stamp.

        Returns:
            revision: The new head, or the unchanged head when nothing differs.

        >>> from datetime import UTC, datetime
        >>> from e8s.show.memory_backend import InMemoryRepository
        >>> repo = InMemoryRepository()
        >>> at = datetime(2026, 11, 11, tzinfo=UTC)
        >>> rev = repo.transaction("s", {"/renders/a.txt": b"hi"}, expected_revision="", at=at)
        >>> repo.transaction("s", {"/renders/a.txt": b"hi"}, expected_revision=rev.id, at=at) == rev
        True
        """
        # A copy, so a caller editing a bytearray afterwards cannot change what was stored.
        changes = {path: None if raw is None else bytes(raw) for path, raw in changes.items()}
        for path, data in changes.items():
            split_path(path)
            require_known_path(path, is_write=data is not None)
        if expected_revision == ROOT_REVISION:
            self._require_new_show_id(show_id)
        head = self._require_head(show_id, expected_revision)
        old = self._tree(show_id, expected_revision)
        blobs = {digest(d): d for d in changes.values() if d is not None}
        new = {**old, **{p: digest(d) for p, d in changes.items() if d is not None}}
        for path in (p for p, d in changes.items() if d is None):
            new.pop(path, None)
        # A path the changes do not name keeps its old digest, so only named paths can differ.
        changed = tuple(sorted(p for p in changes if old.get(p) != new.get(p)))
        if not changed:
            if head == ROOT_REVISION:
                raise StorageError(
                    f"nothing to save for {show_id}",
                    hint="write at least one document",
                    context={"show": show_id},
                )
            return self._head_revision(show_id, head)
        revision = Revision(
            id=revision_id(expected_revision, at, {p: new.get(p) for p in changed}),
            parent=expected_revision,
            at=at,
            changed=changed,
        )
        index = self._folder_index(show_id, expected_revision, old)
        folders = index.change(old, new, changed)
        checked = self._require_valid_tree(
            show_id,
            old,
            new,
            blobs,
            changed=changed,
            base_revision=expected_revision,
            folders=folders,
        )
        self._backend.commit(show_id, revision, new, blobs)
        self._heads[show_id] = revision
        is_checked = checked is not None
        self._decoded_bases.carry(show_id, expected_revision, revision.id, is_checked=is_checked)
        if checked is not None:
            self._decoded_bases.remember_checked(show_id, revision.id, checked)
        folders.apply()
        self._keep_folder_index(show_id, revision.id, index)
        return revision

    def _folder_index(self, show_id: str, revision: str, tree: Mapping[str, str]) -> SetFolderIndex:
        """Takes the set folder index of a show's tree at a revision, building it when absent.

        The index is taken out while a commit uses it, so a commit that fails leaves none and a
        commit running beside it builds its own; a landed commit puts back the moved index.
        """
        with self._index_lock:
            kept = self._folder_indexes.pop(show_id, None)
        if kept is not None and kept[0] == revision:
            return kept[1]
        return SetFolderIndex.of(tree)

    def _keep_folder_index(self, show_id: str, revision: str, index: SetFolderIndex) -> None:
        """Keeps a show's moved folder index; past FOLDER_INDEXES shows, the oldest leaves."""
        with self._index_lock:
            self._folder_indexes[show_id] = (revision, index)
            self._folder_indexes.move_to_end(show_id)
            while len(self._folder_indexes) > FOLDER_INDEXES:
                self._folder_indexes.popitem(last=False)

    def get_show(self, show_id: str, revision: str | None = None) -> Show:
        """Returns the whole show at a revision (default head)."""
        rev = self.head(show_id) if revision is None else revision
        docs = self.documents(show_id, rev)
        if not docs:
            close = close_matches(show_id, self.shows())
            raise UnknownRefError(
                f"show {show_id} has no saved revision",
                hint=f"did you mean {', '.join(close)}?" if close else "save it with put_show()",
                context={"show": show_id},
            )
        return decode_show(docs, rev)

    def put_show(
        self,
        show_id: str,
        show: Show,
        *,
        expected_revision: str,
        at: datetime,
    ) -> Revision:
        """Writes the whole show, deleting documents of sets and paths it no longer has.

        Checks validity only, never pins or locks; edit functions enforce those.
        """
        return self.transaction(
            show_id,
            _show_changes(show, self.documents(show_id, expected_revision), self._encode_cache),
            expected_revision=expected_revision,
            at=at,
        )


def _show_changes(
    show: Show, base: Mapping[str, bytes], cache: EncodeCache
) -> dict[str, bytes | None]:
    """Lists the writes storing `show` over the base documents, reading base sets from them."""
    digests = base.digests if isinstance(base, LazyBlobs) else None
    return show_changes(show, base, base=TreeParts(base), cache=cache, digests=digests)


def encode_cache_of(repo: object) -> EncodeCache | None:
    """Returns the encode cache every save through a DocumentRepository shares, else None.

    >>> from e8s.show.memory_backend import InMemoryRepository
    >>> encode_cache_of(InMemoryRepository()) is not None, encode_cache_of(object())
    (True, None)
    """
    return repo._encode_cache if isinstance(repo, DocumentRepository) else None


def decode_cache_of(repo: object) -> DecodeCache | None:
    """Returns the decode cache a DocumentRepository's commit check reads through, else None.

    >>> from e8s.show.memory_backend import InMemoryRepository
    >>> decode_cache_of(InMemoryRepository()) is not None, decode_cache_of(object())
    (True, None)
    """
    return repo._decode_cache if isinstance(repo, DocumentRepository) else None


def decoded_bases_of(repo: object) -> DecodedBases | None:
    """Returns the decoded shows a DocumentRepository's commit check builds on, else None.

    >>> from e8s.show.memory_backend import InMemoryRepository
    >>> decoded_bases_of(InMemoryRepository()) is not None, decoded_bases_of(object())
    (True, None)
    """
    return repo._decoded_bases if isinstance(repo, DocumentRepository) else None
