"""
identity_memo.py --- remembers, weakly, the last object a frozen model passed a check against

A frozen model checked against another frozen object gives the same answer for as long as both
live, so the model may remember that object and skip the check when it meets the very same one
again. The memo holds the object by a weak reference, so it keeps nothing alive, and copies,
deep copies and pickles of it start empty, so no copy carries an answer it never checked.

Contains:
    IdentityMemo: remembers, weakly, the last object a check passed against
    IdentityMemo.holds(): tells whether the check passed against this very object
    IdentityMemo.remember(): records that the check passed against an object
"""

import weakref


class IdentityMemo:
    """Remembers, weakly, the last object a check passed against; at most one object."""

    __slots__ = ("_ref",)

    def __init__(self) -> None:
        self._ref: weakref.ref[object] | None = None

    def holds(self, other: object) -> bool:
        """Tells whether the check passed against this very object, which is still alive.

        >>> from e8s.examples import two_set_show
        >>> memo, cast = IdentityMemo(), two_set_show().cast
        >>> memo.holds(cast)
        False
        >>> memo.remember(cast)
        >>> memo.holds(cast), memo.holds(two_set_show().cast)
        (True, False)
        """
        target = None if self._ref is None else self._ref()
        return target is not None and target is other

    def remember(self, other: object) -> None:
        """Records that the check passed against `other`, replacing any earlier object."""
        self._ref = weakref.ref(other)

    def __reduce__(self) -> tuple[type["IdentityMemo"], tuple[()]]:
        return IdentityMemo, ()

    def __copy__(self) -> "IdentityMemo":
        return IdentityMemo()

    def __deepcopy__(self, memo: dict[int, object]) -> "IdentityMemo":
        return IdentityMemo()
