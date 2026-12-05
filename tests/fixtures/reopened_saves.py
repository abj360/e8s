#!/usr/bin/env python3

"""
reopened_saves.py --- edits, counts blob reads and damages blobs for the reopened-save tests

Contains:
    MOVED_X: the x a moved spot takes, a place no seeded show puts it
    moved_spot(): moves the first cast spot of one set to MOVED_X
    blob_reads(): records each blob digest a FileBackend reads
    damage_blob(): overwrites one stored document's blob with bytes that miss its digest
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from e8s.core.ids import SetId
from e8s.show.changes import apply_change
from e8s.show.collab_models import PlacementOp
from e8s.show.file_backend import OBJECT_DIR, FileBackend
from e8s.show.file_repository import FileRepository
from e8s.show.integrity import LazyBlobs
from e8s.show.models import Show
from tests.fixtures.fsck_repos import show_path

MOVED_X = -42.0
DAMAGED_BYTES = b"{}"
WRITABLE_MODE = 0o600


def moved_spot(show: Show, set_id: str) -> Show:
    """Moves the first cast spot of a set to MOVED_X, so a save changes that set's drill only.

    Args:
        show: The show to edit.
        set_id: ID of the set whose placement moves.

    Returns:
        edited: The show with the one placement moved.
    """
    spot = show.cast.ids()[0]
    stored = next(p for p in show.set(set_id).placements if p.entity == spot)
    moved = PlacementOp(set_id=SetId(set_id), placement=stored.replace(x=MOVED_X))
    return apply_change(show, [moved], force=True)


@contextmanager
def blob_reads(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Records each blob digest a FileBackend reads while the context is open."""
    digests: list[str] = []
    blob = FileBackend.blob

    def counting_blob(self: FileBackend, show_id: str, digest: str) -> bytes:
        digests.append(digest)
        return blob(self, show_id, digest)

    with monkeypatch.context() as patched:
        patched.setattr(FileBackend, "blob", counting_blob)
        yield digests


def damage_blob(root: Path, repo: FileRepository, show_id: str, revision: str, path: str) -> None:
    """Overwrites the stored blob of one document with bytes that do not hash to its digest.

    Args:
        root: The repository's root folder.
        repo: A repository on that root.
        show_id: The show holding the document.
        revision: A revision that stores the document.
        path: The document's stored path.
    """
    stored = repo.documents(show_id, revision)
    assert isinstance(stored, LazyBlobs)
    damaged = show_path(root, show_id) / OBJECT_DIR / stored.digests[path]
    damaged.chmod(WRITABLE_MODE)
    damaged.write_bytes(DAMAGED_BYTES)
