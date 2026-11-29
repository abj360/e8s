"""
slot_chain.py --- checks landed revisions against their slots, their records and the slot before

Contains:
    ShowSlots: binds the slot and record reads of one show that the chain checks need
    require_slot_parent(): raises CORRUPT unless a slot follows the revision of the slot before
    slots_after(): reads the slots after one, checking each against its parent and its record
    landed_revision(): reads the slot a record names, checked as slots_after() checks it
"""

from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from e8s.show.backend_checks import (
    FIRST_SEQ,
    Record,
    corrupt,
    missing_file,
    require_slot_record,
)
from e8s.show.history_models import Revision
from e8s.show.storage import ROOT_REVISION


class ShowSlots(NamedTuple):
    """Binds the reads of one show's slots and records that the chain checks need.

    Attributes:
        show_id: Show the slots belong to, named in errors.
        slot_path: Returns the file of slot `seq`.
        read_slot: Reads slot `seq`, told if it is the last, the only slot a writer may still fill.
        read_record: Reads a revision's record, or returns None when it has no record file.
    """

    show_id: str
    slot_path: Callable[[int], Path]
    read_slot: Callable[[int, bool], Revision]
    read_record: Callable[[str], Record | None]


def require_slot_parent(show_id: str, path: Path, revision: Revision, parent: str) -> None:
    """Raises CORRUPT unless a slot's revision names the revision of the slot before as parent.

    Args:
        show_id: Show the slot belongs to, named in errors.
        path: The slot file, named in errors.
        revision: The revision the slot holds.
        parent: The revision of the slot before, or the root revision for the first slot.
    """
    if revision.parent != parent:
        raise corrupt(show_id, path, "slot's parent is not the revision of the slot before")


def _require_record(slots: ShowSlots, seq: int, revision: Revision) -> None:
    """Requires the slot's revision to have a record that holds the same revision and seq."""
    path = slots.slot_path(seq)
    record = slots.read_record(revision.id)
    if record is None:
        raise missing_file(slots.show_id, path, "slot names a revision that has no record")
    require_slot_record(slots.show_id, path, seq, revision, record)


def slots_after(slots: ShowSlots, first: int, last: int, parent: str) -> list[Revision]:
    """Reads slots `first + 1` to `last`, checking each against its parent and its record.

    Args:
        slots: The show's slot and record reads.
        first: Number of the slot to start after; 0 reads from the first slot.
        last: Number of the show's last slot.
        parent: Revision of slot `first`, or the root revision when `first` is 0.

    Returns:
        landed: The revisions of the slots read, oldest first.
    """
    landed: list[Revision] = []
    for seq in range(first + 1, last + 1):
        revision = slots.read_slot(seq, seq == last)
        require_slot_parent(slots.show_id, slots.slot_path(seq), revision, parent)
        _require_record(slots, seq, revision)
        landed.append(revision)
        parent = revision.id
    return landed


def landed_revision(slots: ShowSlots, record: Record, last: int) -> Revision | None:
    """Reads the slot a record names and checks its parent link and record as slots_after() does.

    The slot is the one the record's seq names, so only the revision half of the record check
    can fail here; the parent link is checked against the slot before.

    Args:
        slots: The show's slot and record reads.
        record: A revision's record, which names the slot that landed it.
        last: Number of the show's last slot.

    Returns:
        revision: The slot's revision; None when the slot comes after the last or holds another
            revision, as the slot a lost commit's record names does.
    """
    seq = record.seq
    if seq > last:
        return None
    revision = slots.read_slot(seq, seq == last)
    if revision.id != record.revision.id:
        return None
    before = seq - 1
    parent = ROOT_REVISION if seq == FIRST_SEQ else slots.read_slot(before, before == last).id
    require_slot_parent(slots.show_id, slots.slot_path(seq), revision, parent)
    require_slot_record(slots.show_id, slots.slot_path(seq), seq, revision, record)
    return revision
