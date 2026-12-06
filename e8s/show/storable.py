"""
storable.py --- refuses a show whose IDs, keys, paths, forms or pins the stored layout cannot hold

Contains:
    BaseRevision: reads a set as the base revision of a save holds it
    ShowBase: a BaseRevision over a base show already decoded
    ChangedSetsOnly: a BaseRevision that reads only the sets a save changes
    require_storable(): refuses a show whose set IDs, keys, paths, forms or pins cannot be stored
    require_placed_forms(): refuses a set listing a form it does not place: stale, missing or
        another set's
"""

from collections import Counter
from collections.abc import Collection
from typing import Protocol

from e8s.choreo.form_models import Form
from e8s.choreo.models import Set
from e8s.choreo.set_forms import is_carried, is_replaced
from e8s.core.error_codes import ErrorCode
from e8s.core.errors import MAX_LISTED_ERRORS, SchemaError, ShowValidationError, join_listed
from e8s.core.ids import FormId
from e8s.show.document_paths import is_storable_folder
from e8s.show.manage import SET_ID_PATTERN
from e8s.show.models import Show
from e8s.show.set_keys import set_key


def require_storable(show: Show) -> None:
    """Refuses a show the stored layout cannot hold: bad IDs or keys, loose paths or forms, repeats.

    >>> from e8s.examples import two_set_show
    >>> require_storable(two_set_show())
    """
    bad: list[str] = [s for s in show.set_ids() if not SET_ID_PATTERN.fullmatch(s) or ".." in s]
    bad += [set_key(s) for s in show.sets if not is_storable_folder(set_key(s))]
    pairs = set(show.transition_ids())
    loose = [spec.id for spec in show.transitions if spec.id not in pairs]
    orphans = [f for f, form in show.forms.items() if form.set not in show.lookup.positions]
    if bad or loose or orphans:
        raise SchemaError(
            "show cannot be stored",
            hint="use set ids of letters, digits, _ and .; store paths only for consecutive "
            "sets; give every form an existing set",
            context={"bad_set_ids": bad, "loose_transitions": loose, "orphan_forms": orphans},
        )
    pins = Counter((p.target, p.id) for p in show.pins)
    specs = Counter(str(spec.id) for spec in show.transitions)
    repeated_pins = sorted([*key] for key, n in pins.items() if n > 1)
    repeated_specs = sorted(tid for tid, n in specs.items() if n > 1)
    if repeated_pins or repeated_specs:
        raise SchemaError(
            "show repeats a pin or a stored path spec, which one stored record cannot hold",
            hint="re-pin a repeated pin with pin(show, target, id), which keeps one pin per target"
            " and ID; store a repeated pair's paths with store_paths(show, PathsOp(spec=...)),"
            " which keeps one spec per pair",
            context={"repeated_pins": repeated_pins, "repeated_transitions": repeated_specs},
        )


class BaseRevision(Protocol):
    """Reads a set as the base revision of a save holds it."""

    def stored_set(self, owner: Set) -> Set | None:
        """Returns the set stored under `owner`'s key, or None when the base holds none."""
        ...


class ShowBase:
    """Reads the sets of a base show already decoded, matched by set key.

    Attributes:
        show: The show at the base revision, or None when the save has no base.
    """

    def __init__(self, show: Show | None) -> None:
        self.show = show
        self._by_key = {} if show is None else {set_key(s): s for s in show.sets}

    def stored_set(self, owner: Set) -> Set | None:
        """Returns the base show's set under `owner`'s key, or None.

        >>> from e8s.examples import two_set_show
        >>> show = two_set_show()
        >>> ShowBase(show).stored_set(show.sets[1]).id, ShowBase(None).stored_set(show.sets[1])
        ('2', None)
        """
        return self._by_key.get(set_key(owner))


class ChangedSetsOnly:
    """Reads base sets only for the sets whose stored documents a save writes or deletes.

    A set the save leaves unchanged stands as it stood at the base revision, so no form can
    have lost its spots there since.
    """

    def __init__(self, base: BaseRevision, changes: Collection[str]) -> None:
        self._base = base
        self._keys = {path.split("/")[2] for path in changes if path.startswith("/sets/")}

    def stored_set(self, owner: Set) -> Set | None:
        """Returns the base's set under `owner`'s key when the save changes that set, else None.

        >>> from e8s.examples import two_set_show
        >>> show = two_set_show()
        >>> changed = ChangedSetsOnly(ShowBase(show), ["/sets/2/drill.json"])
        >>> changed.stored_set(show.sets[1]).id, changed.stored_set(show.sets[0])
        ('2', None)
        """
        return self._base.stored_set(owner) if set_key(owner) in self._keys else None


def _left_since_base(form_id: FormId, form: Form, owner: Set, base: BaseRevision) -> bool:
    """Tells whether a placement carried the form ID in the base revision and none does now.

    The ID alone decides, so a stale form stays refused however the same save edits it, and a
    new form stored under its ID waits until delete_form removes the old one and a save lands.
    A form with no member spots (every member deleted, or none yet) has nothing to leave it, as
    validate_show reads it, so it is never stale. The base is asked first: a save leaves most
    sets unchanged, and a set the base does not hold cannot have lost a form since.
    """
    was = base.stored_set(owner)
    if was is None or not form.spots or is_carried(form_id, form, owner):
        return False
    return any(p.form == form_id for p in was.placements)


def _fault(show: Show, owner: Set, form_id: FormId, base: BaseRevision) -> str | None:
    """Names what is wrong with a set listing a form: missing, foreign, stale, or None."""
    form = show.forms.get(form_id)
    if form is None:
        return "missing_forms"
    if form.set != owner.id:
        return "foreign_forms"
    if is_replaced(form_id, form, owner) or _left_since_base(form_id, form, owner, base):
        return "stale_forms"
    return None


def _listing_faults(show: Show, base: BaseRevision) -> dict[str, list[dict[str, str]]]:
    """Sorts each listed form a set does not place into stale, missing or another set's."""
    faults: dict[str, list[dict[str, str]]] = {
        "stale_forms": [],
        "missing_forms": [],
        "foreign_forms": [],
    }
    for owner in show.sets:
        for form_id in owner.forms:
            kind = _fault(show, owner, form_id, base)
            if kind is not None:
                faults[kind].append({"set": owner.id, "form": form_id})
    return faults


def require_placed_forms(show: Show, base: BaseRevision) -> None:
    """Refuses a set listing a form it does not place: stale, missing or another set's.

    A form is stale when the set was re-placed without it: none of its members stands on it and
    one stands on another form, or a placement of the set carried it in the base revision and
    none does now, as after `place` re-places its set without it. A form stored and never
    placed is not stale, nor is one with no member spots, the rule validate_show also applies
    before it warns about a form no member stands on. A listed form the show does not store,
    or stores on another set, is refused too. Saving refuses each one rather than deleting or
    unlisting it.

    Args:
        show: Show about to be saved.
        base: Reads sets as the base revision holds them.

    >>> from e8s.choreo.form_place import place
    >>> from e8s.choreo.forms import line_form
    >>> from e8s.choreo.match_ops import with_set
    >>> from e8s.examples import two_set_show
    >>> show = two_set_show()
    >>> require_placed_forms(show, ShowBase(None))
    >>> old = line_form("a", ["T1", "T2"], (0, 9), (2, 9), set_id="2")
    >>> placed, (new,) = place(show, "2", [line_form("b", ["T1", "T2"], (0, 12), (2, 12))])
    >>> try:
    ...     stale = with_set(show, placed).replace(forms={"a": old, "b": new})
    ...     require_placed_forms(stale, ShowBase(show))
    ... except ShowValidationError as refused:
    ...     print(refused.code, refused.context["stale_forms"])
    STALE_FORM [{'set': '2', 'form': 'a'}]
    """
    faults = _listing_faults(show, base)
    named = [f"set {f['set']} form {f['form']}" for listed in faults.values() for f in listed]
    if not named:
        return
    raise ShowValidationError(
        f"sets list forms they do not place: {join_listed(named)}",
        hint="delete each stale form with delete_form(show, form_id), or place its set again"
        " with it; to store a new form under a stale form's ID, delete the stale one and save"
        " first; take a missing form, or another set's, out of the set's forms",
        context={kind: listed[:MAX_LISTED_ERRORS] for kind, listed in faults.items()}
        | {"count": len(named)},
        code=ErrorCode.STALE_FORM,
    )
