"""
form_place.py --- builds sets from forms and regenerates a form's placements in its show

Contains:
    place(): builds a set from forms, matching spots into open slots, and returns the filled forms
    filled_forms(): returns forms whose members are read back from a placed set
    rebuild(): regenerates one form's placements and resets its neighbouring paths
"""

from collections.abc import Mapping, Sequence

import numpy as np

from e8s.choreo.form_fns import DEFAULT_FORM_FNS, FormFnRegistry
from e8s.choreo.form_models import Form
from e8s.choreo.forms import placements, slot_poses
from e8s.choreo.match import match
from e8s.choreo.match_models import MatchOptions
from e8s.choreo.match_ops import clear_rows, forms_of_set, is_elsewhere, with_set
from e8s.choreo.models import Placement, Set
from e8s.core.error_codes import ErrorCode
from e8s.core.errors import E8sError, MatchError, SchemaError, UnknownRefError
from e8s.core.ids import FormId, SetId, SpotId
from e8s.core.types import Degrees, Points
from e8s.core.util import close_matches
from e8s.geo.fonts import FontRegistry
from e8s.show.models import Show

type SlotRef = tuple[Form, int]


def _check_disjoint(forms: Sequence[Form]) -> None:
    seen: dict[SpotId, FormId] = {}
    for form in forms:
        for member in form.spots:
            if member in seen:
                raise SchemaError(
                    f"{member} is in forms {seen[member]} and {form.id}",
                    hint="put each spot in one form per set",
                    context={"spot": member},
                )
            seen[member] = form.id


def _open_indexes(form: Form, slot_total: int) -> list[int]:
    held = len(form.members)
    return [i for i in range(slot_total) if i >= held or form.members[i] is None]


def _open_slots(
    forms: Sequence[Form], registry: FormFnRegistry, font_registry: FontRegistry | None
) -> tuple[list[SlotRef], Points, list[Degrees]]:
    refs: list[SlotRef] = []
    points, facings = [], []
    for form in forms:
        pts, poses = slot_poses(form, registry, font_registry=font_registry)
        for index in _open_indexes(form, len(pts)):
            refs.append((form, index))
            points.append(pts[index])
            facings.append(poses[index])
    return refs, np.asarray(points, dtype=float).reshape(-1, 2), facings


def _previous(show: Show, set_id: SetId) -> Set:
    index = show.set_index(set_id)
    if index == 0:
        raise MatchError(
            f"set {set_id} is the first set; open slots have nobody to match from",
            hint="give every form its members in the first set",
            context={"set": set_id},
        )
    return show.sets[index - 1]


def _placement(current: Placement, update: Placement) -> Placement:
    return update.replace(note=current.note, pinned=current.pinned, on_field=True)


def _matched(
    show: Show,
    target: Set,
    forms: Sequence[Form],
    options: MatchOptions | None,
    registry: FormFnRegistry,
    font_registry: FontRegistry | None,
) -> list[Placement]:
    refs, points, facings = _open_slots(forms, registry, font_registry)
    taken = {m for form in forms for m in form.spots}
    pool = [p.entity for p in target.placements if p.entity not in taken and not p.pinned]
    if not refs or not pool:
        return []
    prev = _previous(show, target.id)
    candidates = [e for e in pool if e in prev.entity_ids() and prev.get(e).on_field]
    if len(candidates) > len(refs):
        raise MatchError(
            f"{len(candidates)} spots without a form but only {len(refs)} open slots",
            hint="add members to forms, add slots with n=, or place those spots elsewhere",
            context={"spots": candidates, "open_slots": len(refs)},
        )
    groups: dict[str, str] = {spot.id: spot.group for spot in show.cast.spots}
    result = match(prev, points, entities=candidates, options=options, groups=groups)
    return [
        Placement(
            entity=e,
            x=float(points[j, 0]),
            y=float(points[j, 1]),
            facing=facings[j],
            form=refs[j][0].id,
            order=refs[j][1],
        )
        for e, j in result.assignment.items()
    ]


def _clear_stale_forms(target: Set, placed_ids: set[SpotId]) -> dict[SpotId, Placement]:
    return {
        p.entity: p.replace(form=None, order=None)
        for p in target.placements
        if p.entity not in placed_ids and not p.pinned and p.form is not None
    }


def place(
    show: Show,
    set_id: str,
    forms: Sequence[Form],
    match_options: MatchOptions | None = None,
    registry: FormFnRegistry = DEFAULT_FORM_FNS,
    *,
    font_registry: FontRegistry | None = None,
) -> tuple[Set, list[Form]]:
    """Builds a set's placements from forms and returns it with the forms filled.

    Members stand on their form's slots. A slot with no member, one that holds None or lies past
    the last member, is open: spots of the set that belong to no given form are matched into
    them from the previous set.
    Pinned placements stay untouched. Each placement's `form` and `order` record membership.
    The set lists the placed forms plus any form a pinned placement still references; other
    placements that pointed at a form no longer placed lose their `form` and `order`. The
    show is not changed: store the returned forms, which carry the matched spots as members.
    A text form has no open slots: one whose member count differs from its `n` (a deleted
    spot left it short) raises `MEMBER_COUNT_MISMATCH`; fix it with `edit_text_count`.

    Args:
        show: Show that holds the set and its previous set.
        set_id: Set to build.
        forms: Forms to place; each is stamped with `set_id`.
        match_options: Options for matching spots into open slots.
        registry: Form generators that produce the slots.
        font_registry: Registry holding the fonts of text forms; None means `bundled_fonts()`.
            A font it lacks raises `MissingFontError`.

    Returns:
        placed_and_forms: The placed set, and the forms in the order given with members filled.

    >>> from e8s.choreo.forms import line_form
    >>> from e8s.examples import two_set_show
    >>> show = two_set_show()
    >>> row = line_form("row", ["T1", "T2"], (0, 12), (12, 12), n=4)
    >>> placed, (filled,) = place(show, "2", [row])
    >>> [(p.entity, p.x, p.order) for p in placed.placements]
    [('T1', 0.0, 0), ('T2', 4.0, 1), ('T3', 8.0, 2), ('T4', 12.0, 3)]
    >>> filled.members
    ('T1', 'T2', 'T3', 'T4')
    """
    target = show.set(set_id)
    stamped = [form.replace(set=set_id) for form in forms]
    _check_disjoint(stamped)
    pinned = {p.entity for p in target.placements if p.pinned}
    rows = [
        p
        for form in stamped
        for p in placements(form, registry, font_registry=font_registry)
        if p.entity not in pinned
    ]
    rows += _matched(show, target, stamped, match_options, registry, font_registry)
    updates = {p.entity: _placement(target.get(p.entity), p) for p in rows}
    updates.update(_clear_stale_forms(target, set(updates)))
    pinned_forms = (p.form for p in target.placements if p.pinned and p.form is not None)
    form_ids = tuple(dict.fromkeys((*(f.id for f in stamped), *pinned_forms)))
    placed = target.with_placements(updates).replace(forms=form_ids)
    return placed, filled_forms(placed, stamped)


def filled_forms(placed: Set, forms: Sequence[Form]) -> list[Form]:
    """Returns forms whose members include every spot placed on them, each on its own slot.

    A form's own members keep their place, even a pinned member whose slot stayed open. Every
    other spot placed on the form stands at index `order`; a slot nobody stands on is an open
    slot, stored as None, so rebuilding the form moves nobody.

    Args:
        placed: Set whose placements carry `form` and `order`.
        forms: Forms to read back.

    Returns:
        filled: The forms stamped with the set's id and their members filled.

    Raises:
        SchemaError: Two placements hold the same order on one form.

    >>> from e8s.choreo.forms import line_form
    >>> from e8s.examples import two_set_show
    >>> show = two_set_show()
    >>> row = line_form("row", ["T1"], (0, 12), (12, 12), n=4)
    >>> placed, _ = place(show, "2", [row])
    >>> filled_forms(placed, [row])[0].members
    ('T1', 'T2', 'T3', 'T4')
    """
    return [_filled(placed, form) for form in forms]


def _filled(placed: Set, form: Form) -> Form:
    rows = sorted(
        (p for p in placed.placements if p.form == form.id and p.order is not None),
        key=lambda p: p.order or 0,
    )
    orders = [p.order for p in rows]
    if len(set(orders)) != len(orders):
        raise SchemaError(
            f"form {form.id} has two spots on one slot",
            hint="give each spot of a form its own order",
            context={"form": form.id, "orders": orders},
        )
    kept = set(form.spots)
    members = list(form.members)
    for row in rows:
        if row.entity in kept or row.order is None:
            continue
        members.extend([None] * (row.order + 1 - len(members)))
        if members[row.order] is not None:
            raise SchemaError(
                f"form {form.id} has two spots on slot {row.order}",
                hint="give each spot of a form its own order",
                context={"form": form.id, "orders": orders},
            )
        members[row.order] = row.entity
    return form.replace(set=placed.id, members=tuple(members))


def _form_of(forms: Mapping[FormId, Form], form_id: str) -> Form:
    if form_id in forms:
        return forms[FormId(form_id)]
    close = close_matches(form_id, forms)
    raise UnknownRefError(
        f"unknown form {form_id!r}",
        hint=f"did you mean {', '.join(close)}?" if close else "check the form id",
        context={"form": form_id},
    )


def _check_placed(show: Show, form: Form) -> None:
    if form.id not in forms_of_set(show, form.set):
        listed = list(show.set(form.set).forms)
        raise E8sError(
            f"set {form.set} no longer places form {form.id}; it places {', '.join(listed)}",
            hint="re-place the set with this form, or delete the form",
            context={"form": form.id, "set": form.set, "set_forms": listed},
            code=ErrorCode.STALE_FORM,
        )


def rebuild(
    show: Show,
    form_id: str,
    *,
    force: bool = False,
    registry: FormFnRegistry = DEFAULT_FORM_FNS,
    font_registry: FontRegistry | None = None,
) -> Show:
    """Regenerates a form's placements in its set and resets its members' neighbouring paths.

    Every non-pinned member takes its regenerated pose, form and order, keeping its note. A
    member moved when its x or y changes by more than `SAME_POSITION_TOL` or it was off the
    field. Stored path rows of the moved members in the transitions into and out of the set
    are dropped, so they move straight; rows of unmoved members are kept, since a facing
    change does not alter a row's geometry. A locked row of a moved member needs force=True.
    Pinned members stay where they are unless force=True moves them; they keep their pin.
    A form its set no longer lists (the set was re-placed without it) raises STALE_FORM. A set
    that listed no forms owned every form stamped with its ID; once a member is placed, it lists
    them all by ID, so the placements name a form the set lists and replaying the edit's events
    gives the same set.
    `font_registry` holds a text form's fonts; None means `bundled_fonts()`.

    >>> from e8s.choreo.forms import line_form
    >>> from e8s.examples import two_set_show
    >>> show = two_set_show()
    >>> row = line_form("row", ["T1", "T2", "T3", "T4"], (0, 12), (6, 12), set_id="2")
    >>> rebuilt = rebuild(show.replace(forms={"row": row}), "row").set("2")
    >>> rebuilt.get("T4").y, rebuilt.forms
    (12.0, ('row',))
    """
    form = _form_of(show.forms, form_id)
    _check_placed(show, form)
    target = show.set(form.set)
    fresh = [
        p
        for p in placements(form, registry, font_registry=font_registry)
        if force or not target.get(p.entity).pinned
    ]
    updates = {p.entity: _placement(target.get(p.entity), p) for p in fresh}
    moved = [e for e, p in updates.items() if is_elsewhere(target.get(e), p.x, p.y)]
    placed = target.with_placements(updates, force=force)
    if fresh and not target.forms:
        placed = placed.replace(forms=tuple(sorted(forms_of_set(show, form.set))))
    edited = with_set(show, placed)
    for tid in edited.transition_ids():
        if form.set in tid:
            edited = clear_rows(edited, tid, moved, force=force)
    return edited
