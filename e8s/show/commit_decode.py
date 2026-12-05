"""
commit_decode.py --- decodes the show a commit leaves from its base show and the changed documents

A commit check decodes the whole tree a commit would leave. When a workspace still holds the show
it decoded at the commit's base revision, and the commit changes only set, role, forms and paths
documents of sets the base lists, the show is assembled from the base's sets, forms and paths with
only the changed sets and pairs read again: a whole decode reads every other document to the same
value. Only what the changed sets can affect is checked again: their placements against the cast,
and the forms they list; the base passed every other rule and keeps its IDs and keys. Any other
commit answers None, and so does every refusal on the way, so the caller decodes the whole tree
and every refusal is the whole decode's own: show.json, the sheet, the timeline or the cast
changed, a set's ID changed, a set's forms gained or lost an ID, or a document outside the listed
sets and their consecutive pairs. The caller has already refused paths the layout does not know,
such as any document under the cast folder but the cast document.

Contains:
    DECODED_BASES: bound on the decoded shows a repository remembers
    DecodedBases: holds the shows workspaces decoded, by show and revision, while they are alive
    DecodedBases.remember(): records a show decoded from a current-format tree at a revision
    DecodedBases.get(): returns the live show decoded at a revision with its set key positions,
        or None
    DecodedBases.remember_checked(): records the show a landed commit's check decoded
    DecodedBases.carry(): records a landed revision as storable when its check or parent says so
    holding_checked_shows(): collects the shows commit checks decode, to keep them alive
    BaseShow: holds a base show with its set key positions and whether it is known storable
    decode_from_base(): assembles the show a commit leaves from the base show and the changed
        documents, or returns None when the commit needs a whole decode
"""

import bisect
import threading
import weakref
from collections import OrderedDict
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import NamedTuple

from e8s.choreo.form_models import Form
from e8s.choreo.models import Set
from e8s.choreo.path_models import TransitionSpec
from e8s.core.errors import E8sError
from e8s.core.ids import FormId, TransitionId
from e8s.core.readonly import ReadOnlyMap
from e8s.show.decode_cache import DocumentCache
from e8s.show.document_parts import (
    PartReading,
    is_same_float,
    read_forms,
    read_paths,
    read_set,
)
from e8s.show.document_paths import (
    forms_doc,
    is_show_doc,
    paths_doc,
)
from e8s.show.document_sources import raw_source
from e8s.show.migrate import CHECKED_CONTEXT
from e8s.show.models import Show, _with_listed_forms
from e8s.show.set_keys import PAIR_SEPARATOR, SETS_ROOT, TRANSITIONS_ROOT

# Revisions a repository's workspaces hold decoded at once: a few workspaces of a few shows.
DECODED_BASES = 16
_FOLDER_INDEX = 2
_HELD: ContextVar[list[tuple[str, str, Show]] | None] = ContextVar("held_checks", default=None)
_SET_PATH_SEGMENTS = 4


class DecodedBases:
    """Holds the shows workspaces decoded from current-format trees, keyed by show and revision.

    Shows are held weakly: an entry lives while the workspace that decoded it, or any caller,
    keeps the show, and adds nothing to what a dropped show leaves behind. At most
    `DECODED_BASES` entries are kept, the oldest leaving first.
    """

    def __init__(self) -> None:
        self._entries: OrderedDict[tuple[str, str], _Base] = OrderedDict()
        self._storable: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._lock = threading.Lock()

    def remember(self, show_id: str, revision: str, show: Show) -> None:
        """Records the show a whole decode of the current-format tree at a revision returned."""
        with self._lock:
            self._entries[show_id, revision] = _Base(weakref.ref(show), {})
            self._entries.move_to_end((show_id, revision))
            while len(self._entries) > DECODED_BASES:
                self._entries.popitem(last=False)

    def remember_checked(self, show_id: str, revision: str, show: Show) -> None:
        """Records the show a landed commit's check decoded, and hands it to a waiting holder.

        A workspace committing inside holding_checked_shows() keeps the show alive, so the next
        commit on that revision is checked from it; otherwise it leaves with its last holder.
        """
        self.remember(show_id, revision, show)
        held = _HELD.get()
        if held is not None:
            held.append((show_id, revision, show))

    def get(self, show_id: str, revision: str) -> "BaseShow | None":
        """Returns the live show decoded at a revision, with its set key positions, or None.

        The positions are built once per entry.
        """
        with self._lock:
            entry = self._entries.get((show_id, revision))
            show = None if entry is None else entry.show()
            if entry is None or show is None:
                return None
            if not entry.positions and show.sets:
                entry.positions.update(
                    (current.key or current.id, i) for i, current in enumerate(show.sets)
                )
            is_storable = (show_id, revision) in self._storable
            return BaseShow(show, entry.positions, is_storable=is_storable)

    def carry(self, show_id: str, parent: str, revision: str, *, is_checked: bool) -> None:
        """Records a landed commit's revision as storable when its check or its parent's says so.

        Args:
            show_id: Show committed to.
            parent: The commit's base revision.
            revision: The revision the commit landed.
            is_checked: Whether the commit check decoded the show the commit left and found it
                storable; a commit that changed no show document leaves its parent's show.
        """
        with self._lock:
            if is_checked or (show_id, parent) in self._storable:
                self._storable[show_id, revision] = None
                while len(self._storable) > DECODED_BASES:
                    self._storable.popitem(last=False)


@contextmanager
def holding_checked_shows() -> Iterator[list[tuple[str, str, Show]]]:
    """Collects the shows commit checks decode while the context is open, to keep them alive.

    >>> with holding_checked_shows() as held:
    ...     pass
    >>> held
    []
    """
    held: list[tuple[str, str, Show]] = []
    token = _HELD.set(held)
    try:
        yield held
    finally:
        _HELD.reset(token)


class BaseShow(NamedTuple):
    """Holds a show a whole decode of a commit's base tree returned, as a commit check reads it.

    Attributes:
        show: The decoded show.
        positions: Each set key with its position.
        is_storable: Whether a commit check found that show storable.
    """

    show: Show
    positions: Mapping[str, int]
    is_storable: bool = False


class _Base(NamedTuple):
    show: "weakref.ref[Show]"
    positions: dict[str, int]


class _Changes:
    """Sorts a commit's changed show documents into changed sets and changed pairs."""

    def __init__(self, keys: Mapping[str, int], sets: tuple[Set, ...]) -> None:
        self.keys = keys
        self.sets = sets
        self.set_positions: set[int] = set()
        self.forms_positions: set[int] = set()
        self.pair_positions: set[int] = set()

    def add(self, path: str) -> bool:
        """Records one changed show document; False when the commit needs a whole decode."""
        parts = path.split("/")
        if len(parts) != _SET_PATH_SEGMENTS:
            return False
        if parts[1] == SETS_ROOT:
            return self._add_set_document(path, parts[_FOLDER_INDEX])
        if parts[1] == TRANSITIONS_ROOT:
            return self._add_pair(path, parts[_FOLDER_INDEX])
        return False

    def _add_set_document(self, path: str, key: str) -> bool:
        position = self.keys.get(key)
        if position is None:
            return False
        if path == forms_doc(key):
            self.forms_positions.add(position)
        self.set_positions.add(position)
        return True

    def _add_pair(self, path: str, folder: str) -> bool:
        """Finds the pair a paths document belongs to, trying every split of its folder."""
        start = folder.find(PAIR_SEPARATOR)
        while start >= 0:
            position = self.keys.get(folder[:start])
            after = folder[start + 1 :]
            if position is not None and position + 1 < len(self.sets):
                pair = (folder[:start], after)
                if self.key_at(position + 1) == after and path == paths_doc(pair):
                    self.pair_positions.add(position)
                    return True
            start = folder.find(PAIR_SEPARATOR, start + 1)
        return False

    def key_at(self, position: int) -> str:
        """Returns the key of the base's set at a position."""
        current = self.sets[position]
        return current.key or current.id


def _sorted_changes(
    base: Show, keys: Mapping[str, int], changed: Collection[str]
) -> _Changes | None:
    found = _Changes(keys, base.sets)
    for path in changed:
        if is_show_doc(path) and not found.add(path):
            return None
    return found


def _forms_of(
    base: Show, before: PartReading, reading: PartReading, key: str, old: Set, new: Set
) -> tuple[Form, ...] | None:
    """Returns a set's new forms when they keep the base's IDs in order, else None.

    Each base form of the set must be the very form the base holds under its ID, so no later
    set's forms document shadowed it.
    """
    stored = read_forms(before, key, old.id)
    found = read_forms(reading, key, new.id)
    if [f.id for f in found] != [f.id for f in stored]:
        return None
    if any(base.forms.get(f.id) is not f for f in stored):
        return None
    return found


def decode_from_base(
    base: Show,
    keys: Mapping[str, int],
    trees: tuple[Mapping[str, bytes], Mapping[str, bytes]],
    digests: tuple[Mapping[str, str], Mapping[str, str]],
    changed: Collection[str],
    cache: DocumentCache | None,
) -> Show | None:
    """Assembles the show a commit leaves from the base show and the documents the commit changed.

    Args:
        base: The show a whole decode of the `before` tree returned, at any revision field.
        keys: Each set key of `base` with its position.
        trees: The base tree and the tree the commit would leave, reading blobs on lookup.
        digests: Path to blob digest of each of the two trees.
        changed: The paths whose digests differ between the two trees.
        cache: Decoded documents to reuse, as the whole decode reads them.

    Returns:
        show: The show a whole decode of `after` returns, or None when the commit needs one.
    """
    found = _sorted_changes(base, keys, changed)
    if found is None:
        return None
    previous = PartReading(raw_source(trees[0]), CHECKED_CONTEXT, cache, digests[0])
    reading = PartReading(raw_source(trees[1]), CHECKED_CONTEXT, cache, digests[1])
    try:
        return _assembled(base, found, previous, reading)
    except E8sError:
        return None


def _assembled(
    base: Show, found: _Changes, previous: PartReading, reading: PartReading
) -> Show | None:
    """Builds the show from the base and the changed sets and pairs, checking only those."""
    sets = list(base.sets)
    forms: dict[FormId, Form] | None = None
    pairs = set(found.pair_positions)
    for position in sorted(found.set_positions):
        key = found.key_at(position)
        old, new = base.sets[position], read_set(reading, key)
        if new.id != old.id:
            return None
        if position in found.forms_positions:
            replaced = _forms_of(base, previous, reading, key, old, new)
            if replaced is None:
                return None
            forms = dict(base.forms) if forms is None else forms
            forms.update((f.id, f) for f in replaced)
        if position > 0 and not is_same_float(new.counts, old.counts):
            pairs.add(position - 1)
        sets[position] = new
    held: Mapping[FormId, Form] = base.forms if forms is None else forms
    cast_ids = frozenset(base.cast.ids())
    for position in sorted(found.set_positions):
        stored = read_forms(reading, found.key_at(position), sets[position].id)
        checked = _checked_set(base, sets[position], cast_ids, held, stored)
        if checked is None:
            return None
        sets[position] = checked
    update = {
        "sets": tuple(sets),
        "forms": base.forms if forms is None else ReadOnlyMap(forms),
        "transitions": tuple(_pair_paths(base, reading, sets, found, pairs)),
        "revision": "",
    }
    return base._copied(update=update)


def _checked_set(
    base: Show,
    owner: Set,
    cast_ids: frozenset[str],
    held: Mapping[FormId, Form],
    stored: tuple[Form, ...],
) -> Set | None:
    """Checks a changed set as validating the whole show checks it, and lists its forms.

    Its placements must name spots the base's cast holds; its forms are listed from the forms
    stamped with its ID, which only its own forms document can hold. None stands for a refusal.
    """
    if not owner._cast_checked.holds(base.cast):
        if not cast_ids.issuperset(owner._index):
            return None
        owner._cast_checked.remember(base.cast)
    listed = _with_listed_forms((owner,), {f.id: held[f.id] for f in stored})
    return owner if listed is None else listed[0]


def _pair_paths(
    base: Show, reading: PartReading, sets: list[Set], found: _Changes, pairs: Collection[int]
) -> list[TransitionSpec]:
    """Returns the base's paths with each named pair read again, kept in pair order."""
    transitions = list(base.transitions)
    if not pairs:
        return transitions
    order = base.lookup.positions

    def place(spec: TransitionSpec) -> int:
        return order[spec.id.from_set]

    for position in sorted(pairs):
        folder = (found.key_at(position), found.key_at(position + 1))
        tid = TransitionId(sets[position].id, sets[position + 1].id)
        spec = read_paths(reading, folder, tid, sets[position + 1].counts)
        index = bisect.bisect_left(transitions, position, key=place)
        has_spec = index < len(transitions) and place(transitions[index]) == position
        if spec is None and has_spec:
            del transitions[index]
        elif spec is not None:
            transitions[index : index + int(has_spec)] = [spec]
    return transitions
