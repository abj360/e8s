"""
files.py --- maps workspace file paths to show documents: what each path reads, writes and owns

Workspace paths address sets by display ID; stored trees address them by key, and every
crossing goes through e8s.show.set_keys.

Contains:
    INDEX_DOC: names the derived set index table
    LIMITS_DOC: names the designer's limits file
    WAIVERS_DOC: names the designer's waivers file
    CLAIMS_DOC: names the published claims file
    all_files(): lists every readable file path
    directories(): lists every directory path, each ending in `/`
    read_file(): returns a file's text or bytes
    show_changes(): lists the stored-document writes and deletes that store a show
    require_writable(): refuses a write to a derived read-only table
    staged_changes(): validates one file write and returns the stored-document changes it makes
"""

import csv
import io
from collections.abc import Collection, Mapping

from e8s.choreo.models import Set
from e8s.core.csv_cells import neutralize_cell
from e8s.core.error_codes import ErrorCode
from e8s.core.errors import LockedError, StorageError, UnknownRefError
from e8s.core.ids import TransitionId
from e8s.core.selection import Selection
from e8s.core.util import close_matches
from e8s.show._notes_document import require_notes_of
from e8s.show.blob_digests import blob_digest
from e8s.show.document_paths import CAST_DOC, is_set_document
from e8s.show.documents import (
    FORMS_NAME,
    LEGACY_NOTES_DOC,
    NOTES_DOC,
    PATHS_NAME,
    PLACEMENTS_NAME,
    SCRIPT_NAME,
    SHEET_DOC,
    SHOW_DOC,
    TIMELINE_DOC,
    decode_show,
    dump_json,
    encode_documents,
    encode_show,
    forms_doc,
    is_show_doc,
    migration_changes,
    paths_doc,
    placements_doc,
    script_doc,
    split_path,
)
from e8s.show.encode_cache import EncodeCache
from e8s.show.migrate import require_current_show_doc
from e8s.show.models import Show
from e8s.show.set_keys import SetFolders, set_key, to_stored_path
from e8s.show.set_queries import index
from e8s.show.storable import BaseRevision, ShowBase, require_placed_forms
from e8s.show.structured import (
    COMMENTS_DOC,
    SELECTION_DOC,
    TEXT_SUFFIXES,
    decode_notes,
    decode_text,
    require_structured,
)

INDEX_DOC = "/show/index.csv"
LIMITS_DOC = "/config/limits.yaml"
WAIVERS_DOC = "/config/waivers.yaml"
CLAIMS_DOC = "/publish/claims.json"
FREE_ROOTS = ("/renders/", "/exports/", "/lib/drafts/")
FIXED_DIRS = (
    "/", "/canvas/", "/config/", "/exports/", "/lib/", "/lib/drafts/", "/publish/", "/renders/",
    "/sets/", "/show/", "/time/", "/transitions/",
)  # fmt: skip
INDEX_COLUMNS = ("set", "counts", "start_count", "measure", "seconds", "cue")
EMPTY_LIST = dump_json([])
DEFAULTS = {
    LIMITS_DOC: b"",
    WAIVERS_DOC: b"",
    SELECTION_DOC: dump_json(Selection(ids=()).to_json()),
    COMMENTS_DOC: EMPTY_LIST,
}


def _set_files(show: Show, tree: Mapping[str, bytes]) -> list[str]:
    folders = SetFolders(show)
    files: list[str] = []
    for set_id in show.set_ids():
        files += [forms_doc(set_id), placements_doc(set_id)]
        files += [script_doc(set_id)] if folders.to_stored(script_doc(set_id)) in tree else []
    return files


def all_files(show: Show | None, tree: Mapping[str, bytes]) -> list[str]:
    """Lists every readable file path: fixed files, per-set and per-transition files, stored files.

    >>> all_files(None, {"/renders/a.png": b""})
    ['/canvas/comments.json', '/canvas/selection.json', '/config/limits.yaml', \
'/config/waivers.yaml', '/renders/a.png']
    """
    files = sorted(DEFAULTS)
    files += [CLAIMS_DOC] if CLAIMS_DOC in tree else []
    files += [NOTES_DOC] if NOTES_DOC in tree else []
    files += sorted(p for p in tree if p.startswith(FREE_ROOTS))
    if show is None:
        return files
    files += [SHOW_DOC, INDEX_DOC, SHEET_DOC, TIMELINE_DOC, CAST_DOC]
    files += _set_files(show, tree)
    files += [paths_doc(tid) for tid in show.transition_ids()]
    return files


def directories(show: Show | None, tree: Mapping[str, bytes]) -> set[str]:
    """Lists every directory path, each ending in `/`.

    >>> sorted(directories(None, {"/lib/drafts/x/y.py": b""}))[:3]
    ['/', '/canvas/', '/config/']
    """
    found: set[str] = set(FIXED_DIRS)
    for path in all_files(show, tree):
        parts = path.split("/")[1:-1]
        found.update("/" + "".join(f"{p}/" for p in parts[:n]) for n in range(1, len(parts) + 1))
    return found


def _text_or_bytes(path: str, raw: bytes) -> str | bytes:
    return decode_text(path, raw) if path.endswith(TEXT_SUFFIXES) else raw


def _unknown(path: str, show: Show | None, tree: Mapping[str, bytes]) -> UnknownRefError:
    close = close_matches(path, all_files(show, tree))
    return UnknownRefError(
        f"no file {path}",
        hint=f"did you mean {', '.join(close)}?" if close else "ls('/') lists what exists",
        context={"path": path},
    )


def _is_directory(path: str) -> StorageError:
    return StorageError(
        f"{path} is a directory",
        hint="name a file path such as /renders/set-2.png; ls() lists directories",
        context={"path": path},
        code=ErrorCode.BAD_PATH,
    )


def _require_show(show: Show | None, path: str) -> Show:
    if show is None:
        raise StorageError(
            f"{path} needs a saved show",
            hint="save the show first with save_show()",
            context={"path": path},
        )
    return show


def _pair(show: Show, segment: str) -> TransitionId:
    for tid in show.transition_ids():
        if f"{tid[0]}-{tid[1]}" == segment:
            return tid
    names = [f"{a}-{b}" for a, b in show.transition_ids()]
    close = close_matches(segment, names)
    raise UnknownRefError(
        f"no transition {segment}",
        hint=f"did you mean {', '.join(close)}?" if close else f"known: {', '.join(names)}",
        context={"transition": segment},
    )


def _index_csv(show: Show) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(INDEX_COLUMNS)
    for e in index(show).entries:
        label = "" if e.measure is None else f"{e.measure.measure}:{e.measure.count_in_measure:g}"
        cells = [neutralize_cell(e.set), e.counts, e.start_count, label, e.seconds]
        writer.writerow([*cells, neutralize_cell(e.cue or "")])
    return out.getvalue().encode()


def _placements_csv(current: Set) -> bytes:
    table = current.table().map(
        lambda cell: neutralize_cell(cell) if isinstance(cell, str) else cell
    )
    return table.to_csv(index=False, lineterminator="\n").encode()


def _show_file(path: str, segments: list[str], show: Show) -> bytes | None:
    if path == INDEX_DOC:
        return _index_csv(show)
    if segments[0] == "sets" and len(segments) == 3:
        current = show.set(segments[1])
        if segments[2] == PLACEMENTS_NAME:
            return _placements_csv(current)
        if segments[2] == FORMS_NAME:
            stored = to_stored_path(path, show)
            return encode_documents(show, [stored]).get(stored, EMPTY_LIST)
    if segments[0] == "transitions" and len(segments) == 3 and segments[2] == PATHS_NAME:
        tid = _pair(show, segments[1])
        return dump_json(show.transition(tid).to_json())
    if path in (SHOW_DOC, SHEET_DOC, TIMELINE_DOC, CAST_DOC):
        return encode_documents(show, [path])[path]
    return None


def read_file(path: str, show: Show | None, tree: Mapping[str, bytes]) -> str | bytes:
    """Returns a file: derived tables are computed, missing designer files read as defaults.

    Args:
        path: Workspace path.
        show: Show at the workspace revision; None before the first save.
        tree: Stored documents at the workspace revision, addressed by set key.

    Returns:
        content: Text for text files, bytes otherwise.

    >>> read_file("/config/limits.yaml", None, {})
    ''
    """
    segments = split_path(path)
    if not segments:
        raise _is_directory(path)
    if segments[0] in ("show", "time", "cast", "sets", "transitions"):
        found = _show_file(path, segments, _require_show(show, path))
        if found is not None:
            return _text_or_bytes(path, found)
    stored = tree.get(to_stored_path(path, show), DEFAULTS.get(path))
    is_listed = path in DEFAULTS or path in (CLAIMS_DOC, NOTES_DOC) or path.startswith(FREE_ROOTS)
    if stored is None or not (is_listed or path.endswith(f"/{SCRIPT_NAME}")):
        raise _unknown(path, show, tree)
    return _text_or_bytes(path, stored)


class _ChangedOnly:
    """Reads base sets only for the sets whose stored documents a save writes or deletes.

    A set the save leaves unchanged stands as it stood at the base revision, so no form can
    have lost its spots there since.
    """

    def __init__(self, base: BaseRevision, changes: Mapping[str, bytes | None]) -> None:
        self._base = base
        self._keys = {path.split("/")[2] for path in changes if path.startswith("/sets/")}

    def stored_set(self, owner: Set) -> Set | None:
        return self._base.stored_set(owner) if set_key(owner) in self._keys else None


def show_changes(
    show: Show,
    tree: Mapping[str, bytes],
    *,
    base: BaseRevision,
    cache: EncodeCache | None = None,
    digests: Mapping[str, str] | None = None,
) -> dict[str, bytes | None]:
    """Lists the stored writes and deletes that store `show` over `tree`, with removed sets' files.

    Paths are stored paths: set folders are keys, so a renumbered set keeps its folder. A tree of
    an older format version is migrated first, so files of a set folder the migration renamed
    move with it instead of being deleted as stale. With `cache`, documents are compared with
    the tree by digest, so only documents whose sources the cache does not hold, or whose
    stored digest differs, are encoded. A set listing a form it does not place (a stale form
    its spots left, a missing form or another set's) raises STALE_FORM; `base` reads a set as
    the base revision holds it, to find the forms its spots left since; it is asked only for
    sets whose stored documents the save changes.

    Args:
        show: Show to store.
        tree: Stored documents of the base revision.
        base: Reads a set as the base revision holds it.
        cache: Digests of documents encoded before, keyed by the identity of their sources.
        digests: Blob digest of each path of `tree`, so a cache compares without reading
            blobs. When None and a cache is given, every document of `tree` is read and
            hashed, which costs the whole tree.

    Returns:
        changes: Stored path to new bytes, or None to delete.

    >>> from e8s.examples import two_set_show
    >>> changes = show_changes(two_set_show(), {"/sets/9/set.py": b""}, base=ShowBase(None))
    >>> changes["/sets/9/set.py"], len(changes)
    (None, 13)
    """
    migration = migration_changes(tree)
    paths = [p for p in tree if p not in migration] + [
        p for p, d in migration.items() if d is not None
    ]
    if cache is None:
        docs = encode_show(show)
        names: Collection[str] = docs.keys()
        written = {
            p: d for p, d in docs.items() if (migration[p] if p in migration else tree.get(p)) != d
        }
    else:
        encoding = cache.changed(show, _stored_digests(tree, digests, migration))
        names, written = encoding.paths, encoding.changed
    kept = tuple(f"/sets/{set_key(s)}/" for s in show.sets)
    stale = [
        p
        for p in paths
        if p not in names
        and (is_show_doc(p) or (p.startswith("/sets/") and not p.startswith(kept)))
    ]
    changes: dict[str, bytes | None] = dict(written)
    changes.update(dict.fromkeys(stale))
    require_placed_forms(show, _ChangedOnly(base, changes))
    return migration | changes


def _stored_digests(
    tree: Mapping[str, bytes],
    digests: Mapping[str, str] | None,
    migration: Mapping[str, bytes | None],
) -> dict[str, str]:
    """Returns each stored document's digest as the migrated tree would hold it."""
    stored = dict(digests) if digests is not None else {p: blob_digest(d) for p, d in tree.items()}
    for path, raw in migration.items():
        if raw is None:
            stored.pop(path, None)
        else:
            stored[path] = blob_digest(raw)
    return stored


def _unlisted_deleted_forms(show: Show, set_id: str) -> Show:
    """Takes off a set's list the forms a write of its forms document deleted."""
    owner = show.set(set_id)
    kept = tuple(f for f in owner.forms if f in show.forms)
    if kept == owner.forms:
        return show
    return show.replace(
        sets=tuple(owner.replace(forms=kept) if s is owner else s for s in show.sets)
    )


def _staged_show_doc(
    path: str, raw: bytes, show: Show, tree: Mapping[str, bytes]
) -> dict[str, bytes | None]:
    segments = split_path(path)
    if segments[0] == "sets":
        show.set(segments[1])
    if segments[0] == "transitions":
        _pair(show, segments[1])
    stored = to_stored_path(path, show)
    if stored == SHOW_DOC:
        require_current_show_doc(raw)
    edited = decode_show({**encode_show(show), stored: raw}, show.revision)
    if segments[0] == "sets" and segments[-1] == FORMS_NAME:
        edited = _unlisted_deleted_forms(edited, segments[1])
    return show_changes(edited, tree, base=ShowBase(show))


def require_writable(path: str) -> None:
    """Refuses a derived table, which reads compute from the show, with LockedError READ_ONLY.

    >>> require_writable("/sets/1/set.py")
    >>> try:
    ...     require_writable("/show/index.csv")
    ... except LockedError as exc:
    ...     print(exc.code)
    READ_ONLY
    """
    segments = path.split("/")
    if path == INDEX_DOC or (segments[1:2] == ["sets"] and segments[-1] == PLACEMENTS_NAME):
        raise LockedError(
            f"{path} is derived and read-only",
            hint="edit forms.json, set.py or paths instead; the table follows",
            context={"path": path},
            code=ErrorCode.READ_ONLY,
        )


def staged_changes(
    path: str, raw: bytes, show: Show | None, tree: Mapping[str, bytes]
) -> dict[str, bytes | None]:
    """Validates one file write and returns the stored-document changes it makes.

    Show documents are re-encoded canonically from the edited show, so a write can also
    delete documents (writing `[]` to forms.json or `{}` to paths.json clears them). A notes
    document must name the workspace's show.

    >>> staged_changes("/renders/a.png", b"png", None, {})
    {'/renders/a.png': b'png'}
    """
    segments = split_path(path)
    if path.endswith("/"):
        raise _is_directory(path)
    require_writable(path)
    if path == LEGACY_NOTES_DOC:
        raise UnknownRefError(
            f"{path} held the notes of format v1 and is no longer a show document",
            hint=f"write the notes document to {NOTES_DOC}",
            context={"path": path},
        )
    if is_show_doc(path) and not is_set_document(path):
        return _staged_show_doc(path, raw, _require_show(show, path), tree)
    if segments[0] == "sets" and len(segments) == 3 and segments[2] == SCRIPT_NAME:
        _require_show(show, path).set(segments[1])
    elif not (path in DEFAULTS or path in (CLAIMS_DOC, NOTES_DOC) or path.startswith(FREE_ROOTS)):
        raise _unknown(path, show, tree)
    require_structured(path, raw)
    if path == NOTES_DOC:
        require_notes_of(decode_notes(raw), _require_show(show, path).id)
    return {to_stored_path(path, show): raw}
