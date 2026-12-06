"""
workspace.py --- the file view of one show at one revision, with its commit and write paths

A workspace keeps per-revision caches and is not thread-safe: use one workspace per thread.

Contains:
    WORKSPACE_DECODE_CACHE_SIZE: bounds the documents one workspace keeps decoded
    WORKSPACE_TREES: bounds the revision trees one workspace keeps
    WORKSPACE_VIEWS: bounds the migrated views one workspace keeps
    WORKSPACE_SHOWS: bounds the decoded shows one workspace keeps
    WORKSPACE_BLOB_BYTES: bounds the blob bytes one workspace keeps
    WORKSPACE_CANONICAL_REVISIONS: bounds the revisions remembered as already canonical
    Workspace: exposes one show as files, reading at its own revision like a working copy
    Workspace.read(): returns a file's text or bytes
    Workspace.write(): validates and saves one file
    Workspace.ls(): lists a directory
    Workspace.commit(): saves a batch of file changes addressed by set ID as one revision
    Workspace.refresh(): moves the workspace to the head revision
    Workspace.show_at(): returns the show at a revision, or None before the first save
    Workspace.tree_at(): returns the stored documents at a revision
    Workspace.parts_at(): returns the show at a revision read part by part
    open_workspace(): opens a workspace at the head revision
"""

from collections.abc import Collection, Mapping
from datetime import datetime
from typing import NamedTuple

from e8s.core.errors import UnknownRefError
from e8s.core.util import close_matches
from e8s.show.commit_decode import holding_checked_shows
from e8s.show.decode_cache import DecodeCache, DecodedEntry, DecodeRecording
from e8s.show.document_reading import read_migrated
from e8s.show.document_repository import decode_cache_of, decoded_bases_of, encode_cache_of
from e8s.show.documents import (
    SHOW_DOC,
    MigratedRead,
    MigratedView,
    decode_show,
    encode_documents,
    is_older_tree,
    is_show_doc,
    migrated_view,
    split_path,
)
from e8s.show.encode_cache import EncodeCache
from e8s.show.files import (
    all_files,
    directories,
    read_file,
    staged_changes,
)
from e8s.show.history_models import Revision
from e8s.show.integrity import LazyBlobs
from e8s.show.models import Show
from e8s.show.set_keys import SetFolders
from e8s.show.storage import ROOT_REVISION, Repository
from e8s.show.tree_parts import TreeParts
from e8s.show.workspace_caches import BlobCache, RevisionCache

# A tree keeps three documents per set (set, forms, paths): two trees of a 60-set show are about
# 360 documents, so 512 holds the revision being read and its parent, about 35 MB at 300 spots.
WORKSPACE_DECODE_CACHE_SIZE = 512
# Blame, diff and revert read a revision and its parent, so a few trees stay cached together;
# a tree holds digests only, never document bytes.
WORKSPACE_TREES = 8
WORKSPACE_VIEWS = 2
WORKSPACE_SHOWS = 2
# Bounds the blob bytes read through trees, counting blob payload only (not keys or tree
# records); the 300-spot benchmark show stores 14.7 MiB of documents, so 64 MiB holds it and
# its parent.
WORKSPACE_BLOB_BYTES = 64 * 2**20
WORKSPACE_CANONICAL_REVISIONS = 256


class _DecodedShow(NamedTuple):
    """Holds a revision's show and the cached documents its decode read, hit or miss.

    Attributes:
        show: The show at the revision, or None before the first save.
        entries: Path, cache key and decoded document of each entry the decode read; none for a
            show migrated from an older format.
    """

    show: Show | None
    entries: tuple[DecodedEntry, ...] = ()


class Workspace:
    """Exposes one show as files, addressing sets by display ID.

    Paths such as `/sets/2/set.py` map to the stored folder of the set's key and back, so a
    renumber moves no file. The workspace reads at its own revision, like a working
    copy. Writes default to expecting
    that revision, so an edit made against a stale view raises ConflictError instead of
    overwriting a newer save. `refresh()` moves to the head; each successful write moves to
    the revision it created. Who may write what is the host's decision.

    Attributes:
        repo: Storage backend.
        show_id: Show being edited.
    """

    def __init__(self, repo: Repository, show_id: str, revision: str):
        self.repo = repo
        self.show_id = show_id
        self._revision = revision
        self._trees = RevisionCache[Mapping[str, bytes]](WORKSPACE_TREES)
        self._views = RevisionCache[Mapping[str, bytes]](WORKSPACE_VIEWS)
        self._reads = RevisionCache[MigratedRead](WORKSPACE_SHOWS)
        self._shows = RevisionCache[_DecodedShow](WORKSPACE_SHOWS)
        self._parts = RevisionCache[TreeParts](WORKSPACE_SHOWS)
        self._blobs = BlobCache(WORKSPACE_BLOB_BYTES)
        # Serves show_at and the part reader, which validate with one context, so entries never
        # mix contexts. Bounded by entries only; the weights it records go to the repository's
        # cache, which load_show seeds within that cache's byte budget. The repository's commit
        # check decodes in the same context, so a miss takes what a load seeded there.
        self._decode_cache = DecodeCache(
            WORKSPACE_DECODE_CACHE_SIZE, max_bytes=None, shared=decode_cache_of(repo)
        )
        self._canonical_revisions = RevisionCache[bool](WORKSPACE_CANONICAL_REVISIONS)
        self._exact = RevisionCache[Show](WORKSPACE_SHOWS)
        # Keeps the shows this workspace's commit checks decoded, which the repository holds only
        # weakly, so the next save's check starts from them.
        self._checked = RevisionCache[Show](WORKSPACE_SHOWS)

    @property
    def revision(self) -> str:
        """Returns the revision this workspace reads at."""
        return self._revision

    def refresh(self) -> str:
        """Moves the workspace to the head revision and returns it."""
        self._revision = self.repo.head(self.show_id)
        return self._revision

    def tree_at(self, revision: str) -> Mapping[str, bytes]:
        """Returns the stored documents at a revision, reading each file's bytes on lookup.

        Revisions never change, so recently read trees are cached, and so are the blobs read
        through them.
        """
        if revision == ROOT_REVISION:
            return {}
        if revision not in self._trees:
            tree = self.repo.documents(self.show_id, revision)
            self._trees[revision] = (
                tree.cached(self._blobs) if isinstance(tree, LazyBlobs) else tree
            )
        return self._trees[revision]

    def show_at(self, revision: str) -> Show | None:
        """Returns the show at a revision, or None before the first save; cached like trees.

        Documents whose content digest an earlier call already decoded are reused, so stepping
        through revisions decodes only what each one changed; the show is still validated whole.
        """
        return self._decoded_show(revision).show

    def _decoded_documents(self, revision: str) -> tuple[DecodedEntry, ...]:
        """Returns the cached documents the show at a revision was decoded from, decoding it once.

        Each entry is a path, the key the decode cache stored the document under, and the
        decoded document; a show migrated from an older format, or read from a tree that holds
        no digests, lists none. Both this workspace and a repository's commit check decode in the
        current format's ID context, so the repository's decode cache can be seeded with them.
        """
        return self._decoded_show(revision).entries

    def _remember_exact(self, revision: str, show: Show) -> None:
        """Remembers a loaded or saved show whose stored documents are exactly its encoding.

        Its sets list only forms they place, so the revision is canonical, and a save of a show
        edited from it lists the changes from what the edit replaced.
        """
        self._exact[revision] = show
        self._canonical_revisions[revision] = True

    def _exact_base(self, revision: str) -> Show | None:
        """Returns the remembered show stored exactly at a revision, or None."""
        if revision not in self._exact:
            return None
        return self._exact[revision]

    def _decoded_show(self, revision: str) -> _DecodedShow:
        if revision not in self._shows:
            self._shows[revision] = self._decode_at(revision)
        return self._shows[revision]

    def parts_at(self, revision: str) -> TreeParts:
        """Returns the show at a revision read part by part, sharing show_at's decode cache.

        Each part is decoded and checked only when asked for, so a caller that needs a few sets
        decodes no whole show; cached like trees.

        >>> from datetime import UTC, datetime
        >>> from e8s.examples import two_set_show
        >>> from e8s.show.memory_backend import InMemoryRepository
        >>> repo = InMemoryRepository()
        >>> head = repo.put_show("show_1", two_set_show(), expected_revision="",
        ...                      at=datetime(2026, 11, 27, tzinfo=UTC)).id
        >>> open_workspace(repo, "show_1").parts_at(head).set("2").counts
        8.0
        """
        if revision not in self._parts:
            self._parts[revision] = TreeParts(self.tree_at(revision), self._decode_cache)
        return self._parts[revision]

    def _decode_at(self, revision: str) -> _DecodedShow:
        """Returns the show at a revision, taken from its migration when it needs a rewrite."""
        tree = self.tree_at(revision)
        if SHOW_DOC not in tree:
            return _DecodedShow(None)
        if is_older_tree(tree):
            return _DecodedShow(self._older_read(revision, tree)[0].replace(revision=revision))
        view = self._view_at(revision)
        if isinstance(view, MigratedView) and view.show is not None:
            return _DecodedShow(view.show.replace(revision=revision))
        return self._decoded(tree, revision)

    def _older_read(self, revision: str, tree: Mapping[str, bytes]) -> MigratedRead:
        """Migrates an older tree once, so the show and the view share one reading.

        The show needs no canvas files, so a malformed one stops only the view.
        """
        if revision not in self._reads:
            self._reads[revision] = read_migrated(tree)
        return self._reads[revision]

    def _decoded(self, tree: Mapping[str, bytes], revision: str) -> _DecodedShow:
        """Decodes a tree, reusing documents whose blob digest an earlier revision decoded."""
        digests = tree.digests if isinstance(tree, LazyBlobs) else None
        recording = DecodeRecording(self._decode_cache)
        show = decode_show(tree, revision, cache=recording, digests=digests)
        bases = decoded_bases_of(self.repo)
        if bases is not None and digests is not None:
            bases.remember(self.show_id, revision, show)
        return _DecodedShow(show, recording.entries)

    def _show(self) -> Show | None:
        return self.show_at(self._revision)

    def _tree(self) -> Mapping[str, bytes]:
        return self.tree_at(self._revision)

    def _view(self) -> Mapping[str, bytes]:
        """Returns the tree at the workspace revision as the first save would store it."""
        return self._view_at(self._revision)

    def _view_at(self, revision: str) -> Mapping[str, bytes]:
        """Returns a revision's tree as the first save would store it, migrating it once."""
        if revision not in self._views:
            tree = self.tree_at(revision)
            read = self._older_read(revision, tree) if is_older_tree(tree) else None
            self._views[revision] = migrated_view(tree, read)
        return self._views[revision]

    def read(self, path: str) -> str | bytes:
        """Returns a file: text for documents, bytes for binary renders and exports.

        At a revision of an older format version, files read where the first save stores them,
        so a set's files read from the folder its migrated key names.

        >>> from e8s.show.memory_backend import InMemoryRepository
        >>> from e8s.examples import two_set_show
        >>> from datetime import datetime, UTC
        >>> repo = InMemoryRepository()
        >>> _ = repo.put_show("show_1", two_set_show(), expected_revision="",
        ...                   at=datetime(2026, 11, 11, tzinfo=UTC))
        >>> open_workspace(repo, "show_1").read("/sets/2/placements.csv").splitlines()[1]
        'T1,0.0,9.0,0.0,,,False,True,'
        """
        split_path(path)
        return read_file(path, self._show(), self._view())

    def ls(self, path: str = "/") -> list[str]:
        """Lists a directory: files by name, subdirectories with a trailing `/`."""
        segments = split_path(path)
        prefix = "/" + "".join(f"{s}/" for s in segments)
        show, tree = self._show(), self._view()
        known = directories(show, tree)
        if prefix not in known:
            close = close_matches(prefix, sorted(known))
            raise UnknownRefError(
                f"no directory {path}",
                hint=f"did you mean {', '.join(close)}?" if close else "ls('/') lists the top",
                context={"path": path},
            )
        children = {
            f.removeprefix(prefix).split("/")[0] + ("/" if "/" in f.removeprefix(prefix) else "")
            for f in [*all_files(show, tree), *known]
            if f.startswith(prefix) and f != prefix
        }
        return sorted(children)

    def commit(
        self,
        changes: Mapping[str, bytes | None],
        *,
        at: datetime,
        expected_revision: str | None = None,
    ) -> Revision:
        """Saves file changes addressed by display set ID as one revision.

        A folder that names no set but matches another set's key, ignoring case, is refused
        with StorageError code AMBIGUOUS_PATH rather than written into that set's folder.

        Args:
            changes: Workspace path to new bytes, or None to delete.
            at: Time stamp of the revision.
            expected_revision: Revision the change was made against; default the workspace's.

        Returns:
            revision: The new head; the workspace moves to it.
        """
        base = self._revision if expected_revision is None else expected_revision
        for path in changes:
            split_path(path)
        folders = SetFolders(self.show_at(base))
        stored = {folders.to_stored(path): data for path, data in changes.items()}
        return self._commit_normalizing(stored, at=at, expected_revision=base)

    def _commit_stored(
        self,
        changes: Mapping[str, bytes | None],
        *,
        at: datetime,
        expected_revision: str | None = None,
    ) -> Revision:
        """Saves stored-document changes, addressed by set key, as one revision.

        Args:
            changes: Stored path to new bytes, or None to delete.
            at: Time stamp of the revision.
            expected_revision: Revision the change was made against; default the workspace's.

        Returns:
            revision: The new head; the workspace moves to it.
        """
        base = self._revision if expected_revision is None else expected_revision
        with holding_checked_shows() as held:
            revision = self.repo.transaction(
                self.show_id,
                changes,
                expected_revision=base,
                at=at,
            )
        for _, checked_at, checked in held:
            self._checked[checked_at] = checked
        self._revision = revision.id
        return revision

    def _commit_normalizing(
        self,
        changes: Mapping[str, bytes | None],
        *,
        at: datetime,
        expected_revision: str | None = None,
        is_complete: bool = False,
    ) -> Revision:
        """Saves stored-document changes after re-encoding non-canonical documents on their own.

        When any stored show document of the base revision is not canonical, one revision holding
        only those re-encoded documents lands first and the change follows, so the change's own
        revision lists only what it edits and later writes add no second one. If the
        change then conflicts, the normalizing revision stays; it changes no content. A base of
        an older format version is migrated instead: the normalizing revision holds the whole
        migration, files of renamed set folders moved. A base that still stores layout-1 set or
        cast documents is re-encoded as role documents the same way. A revision found or made
        canonical is remembered, so the check runs once per revision.

        Args:
            changes: Stored path to new bytes, or None to delete.
            at: Time stamp of the revisions.
            expected_revision: Revision the change was made against; default the workspace's.
            is_complete: Whether `changes` holds every show document that differs from the
                canonical encoding of the edited show, as show_changes() lists them; then only
                those documents need re-encoding to find the non-canonical ones.

        Returns:
            revision: The new head; the workspace moves to it.
        """
        base = self._revision if expected_revision is None else expected_revision
        normalizing = self._normalizing_for(base, changes, is_complete=is_complete)
        if not normalizing:
            return self._remembered(
                self._commit_stored(changes, at=at, expected_revision=base),
                changes,
                is_complete=is_complete,
            )
        normalized = self._commit_stored(normalizing, at=at, expected_revision=base)
        self._canonical_revisions[normalized.id] = True
        stored = self.tree_at(normalized.id)
        remaining = {p: d for p, d in changes.items() if stored.get(p) != d}
        return self._remembered(
            self._commit_stored(remaining, at=at, expected_revision=normalized.id),
            changes,
            is_complete=is_complete,
        )

    def _normalizing_for(
        self, base: str, changes: Mapping[str, bytes | None], *, is_complete: bool
    ) -> dict[str, bytes | None]:
        """Lists the re-encodings a change over `base` needs first, empty for a known revision."""
        if base in self._canonical_revisions:
            return {}
        tree = self.tree_at(base)
        view = self._view_at(base)
        if isinstance(view, MigratedView):
            return dict(view.changes)
        if is_complete:
            paths = [p for p, d in changes.items() if d is not None and p in tree and tree[p] != d]
        else:
            paths = [p for p in tree if is_show_doc(p)]
        normalizing = _normalizing_changes(
            self.show_at(base), tree, paths, encode_cache_of(self.repo)
        )
        if not normalizing:
            self._canonical_revisions[base] = True
        return normalizing

    def _remembered(
        self, revision: Revision, changes: Mapping[str, bytes | None], *, is_complete: bool
    ) -> Revision:
        """Remembers a new revision as canonical when its change wrote only canonical documents."""
        if is_complete or not any(is_show_doc(p) for p in changes):
            self._canonical_revisions[revision.id] = True
        return revision

    def write(
        self,
        path: str,
        data: str | bytes,
        expected_revision: str | None = None,
        *,
        at: datetime,
    ) -> Revision:
        """Validates and saves one file.

        Args:
            path: Workspace path.
            data: New content; text files take UTF-8.
            expected_revision: Revision the edit was made against; default the workspace's.
            at: Time stamp of the revision.

        Returns:
            revision: The new head.
        """
        split_path(path)
        raw = data.encode() if isinstance(data, str) else data
        base = self._revision if expected_revision is None else expected_revision
        changes = staged_changes(path, raw, self.show_at(base), self.tree_at(base))
        return self._commit_normalizing(
            changes, at=at, expected_revision=base, is_complete=is_show_doc(path)
        )


def open_workspace(repo: Repository, show_id: str) -> Workspace:
    """Opens a workspace on a show at its head revision.

    >>> from e8s.show.memory_backend import InMemoryRepository
    >>> open_workspace(InMemoryRepository(), "new-show").revision
    ''
    """
    return Workspace(repo, show_id, repo.head(show_id))


def _normalizing_changes(
    stored: Show | None,
    tree: Mapping[str, bytes],
    paths: Collection[str],
    cache: EncodeCache | None = None,
) -> dict[str, bytes | None]:
    """Lists the named stored show documents whose bytes differ from their canonical encoding.

    Only documents are listed, never scripts or other files, and nothing is deleted, so the
    decoded show is the same before and after. With a cache and a digest tree, a document whose
    sources the cache holds is compared by digest without encoding.
    """
    if stored is None:
        return {}
    if cache is not None and isinstance(tree, LazyBlobs):
        return dict(cache.changed(stored, tree.digests, only=paths).changed)
    canonical = encode_documents(stored, paths)
    return {p: d for p, d in canonical.items() if tree[p] != d}
