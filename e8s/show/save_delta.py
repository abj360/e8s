"""
save_delta.py --- lists a save's stored changes from the sets, forms and paths it changed

A workspace that loaded a revision whose stored show documents are exactly the encoding of the
loaded show, and whose sets list no form they do not place, knows the save of an unchanged show
stores nothing. A show edited from it shares every object the edit left alone, so comparing the two
by identity names the sets, forms and paths the edit replaced, and only their documents are encoded
and their sets checked; paths carry their destination set's counts, so the paths into a set whose
counts the edit changed are encoded too. The result is the change a whole-show save lists. Any edit
this reading does not cover answers None, and so does every refusal, so the caller lists the changes
over the whole show and every refusal is the whole-show save's own: a show-level field, the sheet,
timeline or cast replaced, sets added, removed, moved or renamed, a form or path that cannot be
stored, or a set listing a form it does not place.

Contains:
    changes_from_base(): lists the stored writes and deletes of a show edited from a base whose
        stored documents are its exact encoding, or returns None
"""

import itertools
import operator
from collections.abc import Iterable, Mapping, Sequence

from e8s.choreo.form_models import Form
from e8s.choreo.path_models import TransitionSpec
from e8s.core.errors import E8sError
from e8s.core.ids import TransitionId
from e8s.show.document_grouping import (
    SHOW_FIELDS,
    GroupProbe,
    forms_probe,
    paths_probe,
    set_probe,
)
from e8s.show.document_parts import is_same_float
from e8s.show.document_paths import forms_doc, paths_doc
from e8s.show.encode_cache import EncodeCache
from e8s.show.models import Show
from e8s.show.set_keys import set_key
from e8s.show.storable import BaseRevision, ChangedSetsOnly
from e8s.show.storable import _fault as fault

WHOLE_FIELDS = (*SHOW_FIELDS, "sheet", "timeline", "cast")

type Changes = dict[str, bytes | None]


def _is_same(old: object, new: object) -> bool:
    """Tells whether a field holds the very same items: the object, or a copy around them."""
    if old is new:
        return True
    if isinstance(old, tuple) and isinstance(new, tuple):
        return len(old) == len(new) and all(map(operator.is_, old, new))
    if isinstance(old, Mapping) and isinstance(new, Mapping):
        return list(old) == list(new) and all(map(operator.is_, old.values(), new.values()))
    return False


def _changed_positions(old: Sequence[object], new: Sequence[object]) -> list[int]:
    return list(itertools.compress(range(len(new)), map(operator.is_not, old, new)))


class _Delta:
    """Names what a show edited from a base replaced: sets by position, forms and paths by ID."""

    def __init__(self, base: Show, show: Show) -> None:
        self.base = base
        self.show = show
        self.sets = _changed_positions(base.sets, show.sets)
        is_kept = _is_same(base.forms, show.forms)
        self.forms = (
            [] if is_kept else [f for f, x in show.forms.items() if base.forms.get(f) is not x]
        )
        self.removed_forms = [] if is_kept else [f for f in base.forms if f not in show.forms]
        self.affected = self._affected_sets()

    def _affected_sets(self) -> set[int]:
        """Lists the positions of the changed sets and of every set a changed form names."""
        if not self.forms and not self.removed_forms:
            return set(self.sets)
        positions = self.base.lookup.positions
        named = {self.show.forms[f].set for f in self.forms}
        named |= {
            self.base.forms[f].set
            for f in (*self.forms, *self.removed_forms)
            if f in self.base.forms
        }
        found = set(self.sets)
        for set_id in named:
            position = positions.get(set_id)
            if position is None:
                raise _NeedsWholeSaveError
            found.add(position)
        return found


class _NeedsWholeSaveError(Exception):
    """Signals a changed form stamped with a set the base does not hold."""


def _is_shape_kept(base: Show, show: Show, delta: _Delta) -> bool:
    """Tells whether the edit keeps the show-level fields and every set's ID and key."""
    if len(base.sets) != len(show.sets):
        return False
    if not all(_is_same(getattr(base, n), getattr(show, n)) for n in WHOLE_FIELDS):
        return False
    return all(
        base.sets[i].id == show.sets[i].id and set_key(base.sets[i]) == set_key(show.sets[i])
        for i in delta.sets
    )


def _stamped(delta: _Delta, position: int) -> tuple[Form, ...]:
    """Returns the forms stamped with a set's ID in the edited show, in form ID order.

    The base lists on each set every form stamped with it, so the set's stamped forms are its
    base listing's, less those changed away, plus the changed forms that name it.
    """
    base, show = delta.base, delta.show
    owner = show.sets[position]
    named = {f for f in base.sets[position].forms if base.forms.get(f, None) is not None}
    named = {f for f in named if base.forms[f].set == owner.id} | set(delta.forms)
    found = [show.forms[f] for f in named if f in show.forms and show.forms[f].set == owner.id]
    return tuple(sorted(found, key=lambda form: form.id))


def _transition_changes(base: Show, show: Show) -> tuple[list[TransitionSpec], list[TransitionId]]:
    """Returns the stored paths the edit replaced or added, and the pairs it left with none."""
    if _is_same(base.transitions, show.transitions):
        return [], []
    stored = {spec.id: spec for spec in base.transitions}
    edited = {spec.id: spec for spec in show.transitions}
    if len(edited) != len(show.transitions):
        raise _NeedsWholeSaveError
    pairs = base.lookup.consecutive
    if any(tid not in pairs for tid in edited):
        raise _NeedsWholeSaveError
    written = [spec for tid, spec in edited.items() if stored.get(tid) is not spec]
    return written, [tid for tid in stored if tid not in edited]


def _recounted(
    delta: _Delta, written: Iterable[TransitionSpec], emptied: Iterable[TransitionId]
) -> list[TransitionSpec]:
    """Lists the kept paths into each set whose counts the edit changed, which store them."""
    base, show = delta.base, delta.show
    replaced = {spec.id for spec in written} | set(emptied)
    kept: list[TransitionSpec] = []
    for position in delta.sets:
        if position == 0 or is_same_float(base.sets[position].counts, show.sets[position].counts):
            continue
        tid = TransitionId(base.sets[position - 1].id, base.sets[position].id)
        spec = base.lookup.stored.get(tid)
        if spec is not None and tid not in replaced:
            kept.append(spec)
    return kept


def _in_show_order(show: Show, specs: Iterable[TransitionSpec]) -> list[TransitionSpec]:
    """Orders some of a show's stored paths as the show stores them, as a whole-show save lists."""
    wanted = {id(spec) for spec in specs}
    return [spec for spec in show.transitions if id(spec) in wanted]


def _probes(delta: _Delta, written: Iterable[TransitionSpec]) -> tuple[list[GroupProbe], Changes]:
    """Probes the changed groups and lists the forms documents a set no longer needs."""
    show = delta.show
    probes: list[GroupProbe] = []
    stale: Changes = {}
    for position in sorted(delta.affected):
        owner = show.sets[position]
        folder = set_key(owner)
        if position in delta.sets:
            probes.append(set_probe(owner, folder))
        found = _stamped(delta, position)
        if found:
            probes.append(forms_probe(found, folder))
        else:
            stale[forms_doc(folder)] = None
    probes.extend(
        paths_probe(spec, _folders(delta.base, spec.id), _arrival_counts(delta, spec.id))
        for spec in written
    )
    return probes, stale


def _arrival_counts(delta: _Delta, tid: TransitionId) -> float:
    """Returns the edited show's counts of a pair's destination set, which the edit kept."""
    return delta.show.sets[delta.base.lookup.positions[tid[1]]].counts


def _folders(base: Show, tid: TransitionId) -> tuple[str, str]:
    """Returns the folders of a pair's two sets, whose keys the edit kept."""
    positions = base.lookup.positions
    return set_key(base.sets[positions[tid[0]]]), set_key(base.sets[positions[tid[1]]])


def _has_faults(delta: _Delta, base: BaseRevision) -> bool:
    """Tells whether a set the edit touched lists a form it does not place.

    The base's sets list only forms they place, so only the touched sets can list one now.
    """
    show = delta.show
    return any(
        fault(show, show.sets[position], form_id, base) is not None
        for position in sorted(delta.affected)
        for form_id in show.sets[position].forms
    )


def changes_from_base(
    show: Show,
    base_show: Show,
    digests: Mapping[str, str],
    base: BaseRevision,
    cache: EncodeCache,
) -> Changes | None:
    """Lists the stored writes and deletes that store a show edited from an exactly stored base.

    Args:
        show: Show to store.
        base_show: A show whose encoding is exactly the stored show documents at
            `show.revision`, no more and no fewer, and whose sets list only forms they place:
            the show loaded there and found so, or the show a save stored there. It need not
            equal a decode of those documents; `show` shares the objects it did not replace.
        digests: Blob digest of each stored path at that revision.
        base: Reads a set as the base revision holds it, for the stale-form check.
        cache: Digests of documents encoded before, keyed by the identity of their sources.

    Returns:
        changes: Stored path to new bytes, or None to delete, as show_changes() lists them; None
            when the save needs show_changes().
    """
    try:
        delta = _Delta(base_show, show)
        if not _is_shape_kept(base_show, show, delta):
            return None
        written, emptied = _transition_changes(base_show, show)
        recounted = _recounted(delta, written, emptied)
        if recounted:
            written = _in_show_order(show, [*written, *recounted])
        probes, stale = _probes(delta, written)
        changes: Changes = dict(cache.encode_probes(probes, digests).changed)
    except (E8sError, _NeedsWholeSaveError):
        return None
    for tid in emptied:
        stale[paths_doc(_folders(base_show, tid))] = None
    changes |= {path: None for path in stale if path in digests}
    if _has_faults(delta, ChangedSetsOnly(base, changes)):
        return None
    return changes
