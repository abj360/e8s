"""
show_io.py --- reads and writes a whole show through a workspace

Contains:
    load_show(): reads the whole show at the workspace revision
    load_show_at(): reads the whole show at a given revision without moving the workspace
    save_show(): writes the whole show and its text forms' fonts, refusing when another write
        landed meanwhile
"""

from datetime import datetime

from e8s.core.errors import ShowValidationError, StorageError
from e8s.geo.fonts import FontRegistry
from e8s.show.backend import SHORT_ID
from e8s.show.document_repository import decode_cache_of, encode_cache_of
from e8s.show.documents import is_older_tree
from e8s.show.files import (
    show_changes,
)
from e8s.show.font_documents import font_changes
from e8s.show.history_models import Revision
from e8s.show.integrity import LazyBlobs
from e8s.show.models import Show
from e8s.show.save_delta import changes_from_base
from e8s.show.storable import ShowBase, require_placed_forms
from e8s.show.workspace import Workspace


def load_show(ws: Workspace) -> Show:
    """Reads the whole show at the workspace revision; `show.revision` records it.

    A revision stored in an older format is migrated in memory and the show comes back in the
    current format, without the migration report; the next save normalizes the stored documents.
    migrate_documents() returns that report, with every renamed ID and dropped stored field, and
    the repository history keeps the older revision's bytes. Through a DocumentRepository, a
    show in the current format seeds its encode cache, so saving it after a small edit encodes
    only the documents whose sources the edit replaced, and its decode cache, so the commit
    check of that save decodes only the documents the edit changed, even on a repository object
    opened afresh.

    >>> from datetime import UTC, datetime
    >>> from e8s.examples import two_set_show
    >>> from e8s.show.memory_backend import InMemoryRepository
    >>> from e8s.show.workspace import open_workspace
    >>> ws = open_workspace(InMemoryRepository(), "show_1")
    >>> _ = save_show(ws, two_set_show(), datetime(2026, 11, 11, tzinfo=UTC))
    >>> load_show(ws).id
    'show-1'
    """
    return load_show_at(ws, ws.revision)


def load_show_at(ws: Workspace, revision: str) -> Show:
    """Reads the whole show at a revision; the workspace stays where it is.

    Raises StorageError when that revision holds no show yet.

    >>> from datetime import UTC, datetime
    >>> from e8s.examples import two_set_show
    >>> from e8s.show.memory_backend import InMemoryRepository
    >>> from e8s.show.workspace import open_workspace
    >>> ws = open_workspace(InMemoryRepository(), "show_1")
    >>> saved = save_show(ws, two_set_show(), datetime(2026, 11, 11, tzinfo=UTC))
    >>> load_show_at(ws, saved.id).revision == saved.id
    True
    """
    show = ws.show_at(revision)
    if show is None:
        raise StorageError(
            f"show {ws.show_id} holds no saved show at revision {revision[:SHORT_ID] or '(root)'}",
            hint="save a show first with save_show()",
            context={"show": ws.show_id},
        )
    _seed_encode_cache(ws, show, revision)
    _seed_decode_cache(ws, revision)
    return show


def _seed_encode_cache(ws: Workspace, show: Show, revision: str) -> None:
    """Seeds the repository's encode cache with a show decoded from current-format documents.

    The seed reads the tree of the revision the show was decoded at, never the workspace's
    head: digests of another revision would be recorded under the show's objects, and a later
    save of those objects would skip documents that differ. A show migrated from an older
    format was not decoded from the stored bytes, so it is left out. When the stored show
    documents are exactly the show's encoding and its sets list only forms they place, the
    workspace remembers the show, so a save of a show edited from it encodes and checks only
    what the edit replaced, and the revision is known canonical.
    """
    cache = encode_cache_of(ws.repo)
    tree = ws.tree_at(revision)
    if cache is None or not isinstance(tree, LazyBlobs) or is_older_tree(tree):
        return
    if cache.seed(show, tree.digests, held=ws._blobs.held) and _places_its_forms(show):
        ws._remember_exact(revision, show)


def _places_its_forms(show: Show) -> bool:
    """Tells whether every set of a loaded show lists only forms it places."""
    try:
        require_placed_forms(show, ShowBase(None))
    except ShowValidationError:
        return False
    return True


def _seed_decode_cache(ws: Workspace, revision: str) -> None:
    """Seeds the repository's decode cache with the documents the loaded show was decoded from.

    The commit check of the next save then decodes only the documents that save changes, and
    still validates the whole show; a workspace opened later on the repository takes them too,
    so a save through it decodes the loaded revision from them. Unchanged documents were read,
    checked against their digests and decoded by this load; neither reads them again. The cache
    holds them weakly, whatever their size: they stay while the loaded show, a show derived
    from it or the workspace keeps their objects alive, and leave once those are freed.
    """
    cache = decode_cache_of(ws.repo)
    if cache is not None:
        cache.seed(ws._decoded_documents(revision))


def save_show(
    ws: Workspace, show: Show, at: datetime, *, font_registry: FontRegistry | None = None
) -> Revision:
    """Writes the whole show against `show.revision`, the revision it was loaded at.

    Raises ConflictError listing every revision (short ID, time, paths) saved since, so the
    caller sees what changed meanwhile; reload, reapply and save again. Stored documents that
    are not canonical are re-encoded in a revision of their own first; if the edit
    then conflicts, that revision stays, it changes no content, and the retry builds on it.
    Through a DocumentRepository, saves share its encode cache, so a document is encoded again
    only when one of its source objects is new or its stored digest differs. The saved show is
    stored exactly as its encoding, so the workspace remembers it: saving a show edited from it,
    with `revision` set to the returned ID, encodes and checks only what that edit replaced.

    Each font of a text form that is not bundled is stored as `/assets/fonts/<sha256>.json` in
    the same revision as the form, and a stored font no text form uses is deleted; history keeps
    it. Fonts come from `font_registry`, or, when it is None, from the bundled fonts and the
    fonts already stored at `show.revision`. A font found nowhere raises MissingFontError.

    >>> from e8s.show.memory_backend import InMemoryRepository
    >>> from e8s.examples import two_set_show
    >>> from datetime import datetime, UTC
    >>> from e8s.show.workspace import open_workspace
    >>> ws = open_workspace(InMemoryRepository(), "show_1")
    >>> save_show(ws, two_set_show(), datetime(2026, 11, 11, tzinfo=UTC)).parent
    ''
    """
    tree = ws.tree_at(show.revision)
    base = ws.parts_at(show.revision)
    digests = tree.digests if isinstance(tree, LazyBlobs) else None
    cache = encode_cache_of(ws.repo)
    exact = ws._exact_base(show.revision)
    changes = None
    if exact is not None and cache is not None and digests is not None:
        changes = changes_from_base(show, exact, digests, base, cache)
    if changes is None:
        changes = show_changes(show, tree, base=base, cache=cache, digests=digests)
    changes |= font_changes(show, tree, font_registry)
    revision = ws._commit_normalizing(
        changes, at=at, expected_revision=show.revision, is_complete=True
    )
    ws._remember_exact(revision.id, show)
    return revision
