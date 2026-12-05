"""
set_folder_checks.py --- checks the set and transition folders a commit stores, whole or indexed

A commit may store a set key or transition folder the base tree lacks only when it passes the
key rules, and a new set folder may not match another folder ignoring case. Both checks read
which keys and folders the base holds. The whole-tree checks scan every path; a repository keeps
a SetFolderIndex of its head tree instead, derives the index of the tree a commit leaves from
the paths the commit adds and removes, and asks it, with the same verdicts and errors.

Contains:
    FOLDER_DEPTH: segments of a path above a set or transition folder's documents
    PAIR_SIZE: set keys a transition folder names
    set_keys_in(): lists the set keys a stored path names, by set or transition folder
    transition_folder(): returns a stored path's transition folder, or None
    require_new_set_keys(): checks every set key and transition folder a commit stores in a
        folder the base lacks, scanning the base tree
    require_distinct_folders(): refuses a new set folder matching another ignoring case,
        scanning both trees
    SetFolderIndex: counts the set keys and transition folders a tree's paths name
    SetFolderIndex.of(): indexes every path of a tree
    SetFolderIndex.change(): names the paths a commit adds and removes, over the index
    FolderChange: the index of the tree a commit would leave, read over its base's index
    FolderChange.require_new_set_keys(): checks the new keys and folders as
        require_new_set_keys() does
    FolderChange.require_distinct_folders(): checks the new set folders as
        require_distinct_folders() does
    FolderChange.apply(): moves the base's index to the tree the commit left
"""

from collections import Counter
from collections.abc import Collection, Iterable, Mapping

from e8s.core.error_context import bounded_repr
from e8s.core.errors import SchemaError
from e8s.core.ids import check_id
from e8s.show.set_keys import PAIR_SEPARATOR, SETS_ROOT, TRANSITIONS_ROOT

FOLDER_DEPTH = 3
PAIR_SIZE = 2


def set_keys_in(path: str) -> list[str]:
    """Lists the set keys a stored path names: its set folder, or both keys of its pair folder.

    >>> set_keys_in("/transitions/1-2/paths.json"), set_keys_in("/show/show.json")
    (['1', '2'], [])
    """
    parts = path.split("/")
    if len(parts) <= FOLDER_DEPTH:
        return []
    if parts[1] == SETS_ROOT:
        return [parts[2]]
    if parts[1] == TRANSITIONS_ROOT:
        return parts[2].split(PAIR_SEPARATOR)
    return []


def transition_folder(path: str) -> str | None:
    """Returns the transition folder a stored path lies in, or None.

    >>> transition_folder("/transitions/1-2/paths.json")
    '1-2'
    """
    parts = path.split("/")
    if len(parts) <= FOLDER_DEPTH or parts[1] != TRANSITIONS_ROOT:
        return None
    return parts[2]


def _require_pair_folders(new: Iterable[str]) -> None:
    """Refuses a transition folder new to the tree that does not name exactly two set keys."""
    for folder in sorted(new):
        keys = folder.split(PAIR_SEPARATOR)
        if len(keys) != PAIR_SIZE or not all(keys):
            raise SchemaError(
                f"transition folder {bounded_repr(folder)} does not name two set keys",
                hint=f"store a transition's files under /{TRANSITIONS_ROOT}/"
                f"<key a>{PAIR_SEPARATOR}<key b>/",
                context={"folder": folder},
            )


def _require_keys(new: Iterable[str]) -> None:
    """Refuses a set key new to the tree that check_id refuses or that is not in NFC form."""
    for key in sorted(new):
        if check_id(key, kind="set key") != key:
            raise SchemaError(
                f"set key {key!r} is not in NFC form",
                hint="write set keys as plain ASCII letters, digits, _ and .",
                context={"kind": "set key", "text": key},
            )


def _require_unclashed(groups: Iterable[Collection[str]]) -> None:
    clashes = sorted({key for group in groups if len(group) > 1 for key in group})
    if clashes:
        raise SchemaError(
            f"set folders repeat ignoring case: {', '.join(clashes)}",
            hint="give every set a key unique ignoring case; add_set() picks a free one",
            context={"folders": clashes},
        )


def require_new_set_keys(before: Iterable[str], written: Iterable[str]) -> None:
    """Checks every set key and transition folder a commit stores in a folder the base lacks.

    Folders already stored are grandfathered, so v0.1 and v0.2 set IDs keep saving until stored IDs
    are migrated; a new folder, however the show was built, must pass check_id.

    Args:
        before: Paths of the base revision's tree.
        written: Paths the commit writes.

    >>> require_new_set_keys(["/sets/con/set.json"], ["/sets/con/set.py", "/sets/2/set.py"])
    >>> try:
    ...     require_new_set_keys([], ["/sets/con/set.json"])
    ... except SchemaError as exc:
    ...     print(exc.context["kind"])
    set key
    """
    before = list(before)
    written = list(written)
    stored = {key for path in before for key in set_keys_in(path)}
    folders = {transition_folder(path) for path in before}
    new_folders = {transition_folder(path) for path in written} - folders
    _require_pair_folders(folder for folder in new_folders if folder is not None)
    _require_keys({key for path in written for key in set_keys_in(path)} - stored)


def require_distinct_folders(before: Iterable[str], after: Iterable[str]) -> None:
    """Refuses a set folder new to the tree that matches another folder ignoring case.

    Folders already stored are grandfathered, since v0.2 stored set IDs differing only by case.

    Args:
        before: Paths of the base revision's tree.
        after: Paths of the tree the commit would leave.

    >>> require_distinct_folders(["/sets/1a/set.json"], ["/sets/1a/set.json", "/sets/2/set.py"])
    >>> try:
    ...     require_distinct_folders(["/sets/1a/set.json"], ["/sets/1a/set.json", "/sets/1A/x"])
    ... except SchemaError as exc:
    ...     print(exc.context["folders"])
    ['1A', '1a']
    """
    stored = {key for path in before for key in set_keys_in(path)}
    keys = {key for path in after for key in set_keys_in(path)}
    folded: dict[str, set[str]] = {}
    for key in keys:
        folded.setdefault(key.casefold(), set()).add(key)
    _require_unclashed(folded[key.casefold()] for key in keys - stored)


class SetFolderIndex:
    """Counts the paths that name each set key and transition folder of one tree.

    A repository keeps one per show for its head tree and moves it along each landed commit, so
    a commit's folder checks read the paths it changes, not the whole tree.
    """

    def __init__(self) -> None:
        self.keys: Counter[str] = Counter()
        self.folded: dict[str, Counter[str]] = {}
        self.folders: Counter[str] = Counter()

    @classmethod
    def of(cls, paths: Iterable[str]) -> "SetFolderIndex":
        """Indexes every path of a tree.

        >>> SetFolderIndex.of(["/sets/1/set.json", "/transitions/1-2/paths.json"]).keys["1"]
        2
        """
        index = cls()
        for path in paths:
            index._count(path, 1)
        return index

    def _count(self, path: str, step: int) -> None:
        for key in set_keys_in(path):
            self.keys[key] += step
            folded = self.folded.setdefault(key.casefold(), Counter())
            folded[key] += step
        folder = transition_folder(path)
        if folder is not None:
            self.folders[folder] += step

    def change(
        self, before: Mapping[str, str], after: Mapping[str, str], changed: Collection[str]
    ) -> "FolderChange":
        """Names the paths a commit adds and removes; paths it rewrites name the same folders.

        Args:
            before: Path to blob digest of the indexed tree.
            after: Path to blob digest of the tree the commit would leave.
            changed: The paths whose digests differ between the two.

        Returns:
            change: The index of `after`, read over this one.
        """
        added = [path for path in changed if path in after and path not in before]
        removed = [path for path in changed if path in before and path not in after]
        return FolderChange(self, added, removed)


class FolderChange:
    """Reads the index of the tree a commit would leave over its base's index.

    Attributes:
        base: The base tree's index.
        added: Paths the commit adds.
        removed: Paths the commit removes.
    """

    def __init__(self, base: SetFolderIndex, added: list[str], removed: list[str]) -> None:
        self.base = base
        self.added = added
        self.removed = removed
        self._delta = SetFolderIndex()
        for path in added:
            self._delta._count(path, 1)
        for path in removed:
            self._delta._count(path, -1)

    def require_new_set_keys(self, written: Iterable[str]) -> None:
        """Checks the keys and folders `written` stores new to the base, as the whole check does.

        >>> base = SetFolderIndex.of(["/sets/con/set.json"])
        >>> base.change({}, {}, []).require_new_set_keys(["/sets/con/set.py"])
        """
        written = list(written)
        folders = {transition_folder(path) for path in written}
        _require_pair_folders(
            folder for folder in folders if folder is not None and not self.base.folders[folder]
        )
        keys = {key for path in written for key in set_keys_in(path)}
        _require_keys(key for key in keys if not self.base.keys[key])

    def require_distinct_folders(self) -> None:
        """Refuses a new set folder matching another ignoring case, as the whole check does.

        >>> base = SetFolderIndex.of(["/sets/1a/set.json"])
        >>> change = base.change({}, {"/sets/1A/x": "d"}, ["/sets/1A/x"])
        >>> try:
        ...     change.require_distinct_folders()
        ... except SchemaError as exc:
        ...     print(exc.context["folders"])
        ['1A', '1a']
        """
        new = {key for key, count in self._delta.keys.items() if count > 0}
        new = {key for key in new if not self.base.keys[key] and self._count(key) > 0}
        _require_unclashed(self._group(key.casefold()) for key in new)

    def _count(self, key: str) -> int:
        return self.base.keys[key] + self._delta.keys[key]

    def _group(self, folded: str) -> set[str]:
        """Returns the keys of the tree the commit leaves that fold to the same text."""
        candidates = set(self.base.folded.get(folded, ())) | set(self._delta.folded.get(folded, ()))
        return {key for key in candidates if self._count(key) > 0}

    def apply(self) -> None:
        """Moves the base's index to the tree the commit left."""
        for path in self.added:
            self.base._count(path, 1)
        for path in self.removed:
            self.base._count(path, -1)
