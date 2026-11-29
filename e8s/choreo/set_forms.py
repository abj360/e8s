"""
set_forms.py --- which forms a set lists, and which listed forms its spots have left

Contains:
    listed_forms(): returns the forms a set names, then the forms stamped with it, by ID
    is_replaced(): tells whether a set was re-placed without a form: its members stand elsewhere
    is_carried(): tells whether a member of a form stands on it in a set
"""

from collections.abc import Iterable

from e8s.choreo.form_models import Form
from e8s.choreo.models import Set
from e8s.core.errors import UnknownRefError
from e8s.core.ids import FormId, SpotId


def listed_forms(named: tuple[FormId, ...], stamped: Iterable[FormId]) -> tuple[FormId, ...]:
    """Returns the forms a set names in `Set.forms`, then the stamped forms it leaves out, by ID.

    A set lists every form stamped with its ID. A stamped form it leaves out follows in ID order,
    the order an edit's events store new forms in, so a saved set and its replayed events agree.
    A named form the show does not store, or stores on another set, stays listed: saving refuses
    it rather than dropping it unseen.

    Args:
        named: Form IDs the set names in `Set.forms`, in its order.
        stamped: IDs of the stored forms whose `set` is the set's ID.

    Returns:
        listed: `named`, then the stamped forms it leaves out, sorted by ID.

    >>> from e8s.core.ids import FormId
    >>> listed_forms((FormId("c"), FormId("gone")), [FormId("b"), FormId("a"), FormId("c")])
    ('c', 'gone', 'a', 'b')
    """
    return (*named, *sorted(set(stamped).difference(named)))


def _form_under(owner: Set, member: SpotId | None) -> FormId | None:
    """Returns the form a member's placement in `owner` stands on; None for no spot or form."""
    if member is None:
        return None
    try:
        return owner.get(member).form
    except UnknownRefError:
        return None


def is_replaced(form_id: FormId, form: Form, owner: Set) -> bool:
    """Tells whether `owner` was re-placed without a form: no member stands on it, one on another.

    A form none of whose members stands on any form is not built yet, so it is not replaced.

    Args:
        form_id: ID the show stores the form under, which placements name.
        form: Form stamped with the set.
        owner: The set the form is stamped with.

    Returns:
        replaced: Whether the set's placements left the form for another form.

    >>> from e8s.choreo.forms import line_form
    >>> from e8s.choreo.form_place import place
    >>> from e8s.core.ids import FormId
    >>> from e8s.examples import two_set_show
    >>> show = two_set_show()
    >>> old = line_form("a", ["T1", "T2"], (0, 9), (2, 9), set_id="2")
    >>> placed, _ = place(show, "2", [line_form("b", ["T1", "T2"], (0, 12), (2, 12))])
    >>> is_replaced(FormId("a"), old, show.set("2")), is_replaced(FormId("a"), old, placed)
    (False, True)
    """
    stands_elsewhere = False
    for member in form.members:
        on = _form_under(owner, member)
        if on == form_id:
            return False
        stands_elsewhere = stands_elsewhere or on is not None
    return stands_elsewhere


def is_carried(form_id: FormId, form: Form, owner: Set) -> bool:
    """Tells whether a member of `form` stands on it in `owner`.

    Args:
        form_id: ID the show stores the form under, which placements name.
        form: Form stamped with the set.
        owner: The set the form is stamped with.

    Returns:
        carried: Whether some member's placement names the form.

    >>> from e8s.choreo.forms import line_form
    >>> from e8s.choreo.form_place import place
    >>> from e8s.core.ids import FormId
    >>> from e8s.examples import two_set_show
    >>> row = line_form("row", ["T1", "T2"], (0, 9), (2, 9), set_id="2")
    >>> placed, (filled,) = place(two_set_show(), "2", [row])
    >>> is_carried(FormId("row"), row, two_set_show().set("2"))
    False
    >>> is_carried(FormId("row"), filled, placed)
    True
    """
    return any(_form_under(owner, member) == form_id for member in form.members)
