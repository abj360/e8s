"""
gc.py --- removes what no slot of a layout-2 file repository reaches, and stale temp files

Contains:
    TORN_LAYOUT_REASON: says a show was skipped because the layout file is torn
    MOVED_REASON: says a show was skipped because a slot landed while gc ran
    gc(): removes unreachable records and blobs and stale temp files, or reports them in a dry run
"""

import os
import stat
from datetime import datetime
from pathlib import Path

from e8s.show import durable_io
from e8s.show.commit_writes import STALE_TEMP_AGE
from e8s.show.durable_io import mapped_io
from e8s.show.durable_reads import lstat_info
from e8s.show.file_backend import LOG_DIR, SLOT_DIGITS
from e8s.show.file_compare import has_same_bytes, is_same_file, moved_file_identity
from e8s.show.fsck import require_zoned
from e8s.show.fsck_findings import (
    FAILING_CODES,
    SET_ASIDE_PREFIX,
    TORN_FILE,
    Leftover,
    ShowScan,
    relative_path,
)
from e8s.show.fsck_scan import RepositoryScan, scan_repository
from e8s.show.layout import require_usable_path
from e8s.show.storage_models import GcReport

TORN_LAYOUT_REASON = "layout.json is torn; run fsck(root)"
MOVED_REASON = "a slot landed while gc ran; run gc again"


def _is_old(leftover: Leftover, cutoff: datetime) -> bool:
    return leftover.info.st_mtime < cutoff.timestamp()


def _has_moved(show: ShowScan) -> bool:
    """Tells whether a slot landed after the one the check found last."""
    following = show.folder / LOG_DIR / f"{show.last_seq + 1:0{SLOT_DIGITS}d}"
    return lstat_info(show.show_id, following) is not None


def _is_old_file(info: os.stat_result, cutoff: datetime) -> bool:
    return stat.S_ISREG(info.st_mode) and info.st_mtime < cutoff.timestamp()


def _is_unchanged(path: Path, leftover: Leftover, cutoff: datetime) -> bool:
    """Tells whether `path` is still the regular file listed, in the same state, and still old.

    The inode alone never proves it: a file system may give a freed inode to the file that
    replaces it, so the device, inode, size and both times must all match the listing. The
    listing keeps no bytes, so a replacement matching every field is not caught here; the file
    must also be old, and a writer's file is fresh. Bytes would not tell more: a writer that
    places the name again writes the same blob or a record of the same revision, so only its
    freshness and the slot it lands show that the file is needed.
    """
    info = lstat_info("", path)
    return info is not None and _is_old_file(info, cutoff) and is_same_file(info, leftover.info)


def _moved_info(aside: Path, leftover: Leftover, cutoff: datetime) -> os.stat_result | None:
    """Returns the lstat result of a file just set aside if it is still the file listed.

    The move sets the file's change time on POSIX, so the result is compared with the listing in
    all but that time, and it becomes the state every later check of the copy must match.
    """
    info = lstat_info("", aside)
    if info is None or not _is_old_file(info, cutoff):
        return None
    return info if moved_file_identity(info) == moved_file_identity(leftover.info) else None


def _is_still(path: Path, info: os.stat_result) -> bool:
    """Tells whether `path` still shows the file and state of an earlier lstat result.

    Like _is_unchanged(), it compares lookups only, as nothing was read to compare bytes with.
    """
    now = lstat_info("", path)
    return now is not None and is_same_file(now, info)


def _removed_temps(temps: list[Leftover], cutoff: datetime) -> list[Leftover]:
    """Removes each temp file that is unchanged since it was listed, returning those removed."""
    removed: list[Leftover] = []
    for temp in temps:
        if _is_unchanged(temp.path, temp, cutoff):
            durable_io.remove_file(temp.path)
            removed.append(temp)
    return removed


def _put_back(aside: Path, origin: Path) -> None:
    """Moves a set-aside file back, fresh; when a writer placed its name again, drops the copy.

    A move by rename may replace a file a writer placed meanwhile with the old copy and its old
    time, so the restored file is freshened: no gc removes it before its age passes again.
    """
    if durable_io.move_new(aside, origin):
        durable_io.freshen(origin)
        return
    if has_same_bytes(aside, origin):
        durable_io.remove_file(aside)


def _set_aside_and_remove(show: ShowScan, leftover: Leftover, cutoff: datetime) -> bool:
    """Moves an unreached file aside, removes it if nothing touched it, and puts it back if so.

    A writer that reuses the file freshens it first, and one that finds it gone places it
    again, so a file that is fresh, replaced or placed again once aside goes back, and so does
    every file of a show that landed a slot meanwhile. The copy is removed only while it still
    shows the state it had just after the move.
    """
    origin = leftover.path
    aside = origin.with_name(SET_ASIDE_PREFIX + origin.name)
    if not _is_unchanged(origin, leftover, cutoff) or not durable_io.move_new(origin, aside):
        return False
    moved = _moved_info(aside, leftover, cutoff)
    is_untouched = (
        moved is not None
        and lstat_info("", origin) is None
        and not _has_moved(show)
        and _is_still(aside, moved)
    )
    if is_untouched:
        durable_io.remove_file(aside)
        return True
    _put_back(aside, origin)
    return False


def _removed_unreached(
    show: ShowScan, leftovers: list[Leftover], cutoff: datetime
) -> tuple[list[Leftover], bool]:
    """Removes a show's unreached files one at a time, stopping once a slot lands.

    Returns:
        removed: The files removed.
        has_moved: Whether a slot landed, so the show was left part way.
    """
    removed: list[Leftover] = []
    for leftover in leftovers:
        if _has_moved(show):
            return removed, True
        if _set_aside_and_remove(show, leftover, cutoff):
            removed.append(leftover)
    return removed, _has_moved(show)


def _put_back_set_aside(scan: RepositoryScan) -> bool:
    """Puts back every file a stopped gc left aside, telling whether there was any."""
    found = [item for show in scan.shows for item in show.set_aside]
    for item in found:
        origin = item.path.with_name(item.path.name.removeprefix(SET_ASIDE_PREFIX))
        _put_back(item.path, origin)
    return bool(found)


def _removed_temps_and_rescan(
    root: Path, scan: RepositoryScan, at: datetime, cutoff: datetime
) -> tuple[RepositoryScan, list[Leftover]]:
    """Removes the stale temp files a scan lists, then scans again when one had a second name.

    A crash between a link and the removal of its temp leaves one file under two names: the temp
    and a blob, record or second temp. Removing one name sets the file's change time, so the
    other no longer matches its listing and would be kept until a second gc. The new scan lists
    it as it now is; it is still removed only when old and unchanged since that listing.

    Returns:
        scan: The scan to go on with.
        removed: The temp files removed by both passes.
    """
    removed = _removed_temps(scan.temps, cutoff)
    if not any(item.info.st_nlink > 1 for item in removed):
        return scan, removed
    scan = scan_repository(root, None, at)
    return scan, [*removed, *_removed_temps(scan.temps, cutoff)]


def _sorted_shows(scan: RepositoryScan) -> tuple[list[ShowScan], list[tuple[Path, str]]]:
    """Splits a scan's shows into those gc may clean and those it skips, with the reason."""
    is_sound = not any(item.code == TORN_FILE for item in scan.findings)
    healthy = [show for show in scan.shows if is_sound and not show.is_failing]
    skipped = [
        (show.folder, _why_skipped(show, is_sound=is_sound))
        for show in scan.shows
        if not is_sound or show.is_failing
    ]
    return healthy, skipped


def _report(
    root: Path, leftovers: list[Leftover], skipped: list[tuple[Path, str]], *, dry_run: bool
) -> GcReport:
    return GcReport(
        removed=tuple(sorted(relative_path(root, item.path) for item in leftovers)),
        bytes_freed=sum(item.info.st_size for item in leftovers),
        dry_run=dry_run,
        skipped=tuple(sorted((relative_path(root, folder), why) for folder, why in skipped)),
    )


def _why_skipped(show: ShowScan, *, is_sound: bool) -> str:
    """Says why a show is left untouched: a torn layout file, or the codes that fail it."""
    if not is_sound:
        return TORN_LAYOUT_REASON
    codes = sorted({item.code for item in show.findings if item.code in FAILING_CODES})
    return f"fsck finds {', '.join(codes)}; run fsck(root)"


def gc(root: Path, *, at: datetime, confirm: bool = False) -> GcReport:
    """Removes the records and blobs no slot reaches, and temp files crashed writers left.

    Reachability is computed from the slots, reading each slot's record and tree, never from
    file names. A file is removed only when it was last modified more than STALE_TEMP_AGE before
    `at`, so the record and blobs of a commit still in flight, written before its slot lands, are
    kept. A show with any failing finding is left untouched and listed as skipped, and so is a
    show whose head moved while gc ran. Temp files are those in `tmp/` and those a writer that
    renames files into place left in the root, a show folder or its subfolders; those of a
    skipped show stay with it. Slots, manifests, the layout file, `assets/` and every entry gc
    does not understand are never touched, and no link is followed. Running it twice removes
    nothing the second time.

    A record or blob is first moved aside in its own folder, under a `.gc-` name, and removed
    only if it is still the old file it was and no slot landed meanwhile; otherwise it goes back.
    A commit that reuses such a file freshens it, and one that finds it gone places it again, so
    neither loses it. A gc that stops part way leaves `.gc-` files, which fsck reports and the
    next confirmed gc puts back, freshened, before it checks again.

    Args:
        root: Repository root folder; a symlinked root is followed.
        at: The caller's time, with a time zone; the cut-off is STALE_TEMP_AGE before it. The file
            system's clock dates the files, so an `at` more than STALE_TEMP_AGE ahead of it lets
            gc remove the files of a commit still in flight; pass the current time.
        confirm: Whether to remove the files; without it gc only reports what it would remove.

    Returns:
        report: The paths removed (or that would be), the bytes they held, and each show folder
            skipped with the reason.

    Raises:
        VersionError: The root holds layout 1, or a newer layout than this release reads.
        StorageError: The root is missing (IO), holds no repository (CORRUPT), cannot be read
            (IO), or its path holds a NUL or an unencodable character (BAD_PATH).

    >>> import tempfile
    >>> from datetime import UTC, datetime
    >>> from e8s.examples import two_set_show
    >>> from e8s.show.document_repository import DocumentRepository
    >>> from e8s.show.file_backend import FileBackend
    >>> at = datetime(2026, 11, 27, tzinfo=UTC)
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     repo = DocumentRepository(FileBackend(Path(folder)))
    ...     _ = repo.put_show("show_1", two_set_show(), expected_revision="", at=at)
    ...     gc(Path(folder), at=at).removed
    ()
    """
    require_zoned(at)
    require_usable_path(root)
    cutoff = at - STALE_TEMP_AGE
    with mapped_io("", root):
        scan = scan_repository(root, None, at)
        if confirm and _put_back_set_aside(scan):
            scan = scan_repository(root, None, at)
        removed: list[Leftover] = []
        if confirm:
            scan, removed = _removed_temps_and_rescan(root, scan, at, cutoff)
        healthy, skipped = _sorted_shows(scan)
        candidates = {
            show.folder: [item for item in show.unreachable if _is_old(item, cutoff)]
            for show in healthy
        }
        if not confirm:
            in_shows = (
                item for show in healthy for item in [*show.temps, *candidates[show.folder]]
            )
            return _report(root, [*scan.temps, *in_shows], skipped, dry_run=True)
        for show in healthy:
            from_show, has_moved = _removed_unreached(show, candidates[show.folder], cutoff)
            removed.extend(from_show)
            if has_moved:
                skipped.append((show.folder, MOVED_REASON))
            else:
                removed.extend(_removed_temps(show.temps, cutoff))
        return _report(root, removed, skipped, dry_run=False)
