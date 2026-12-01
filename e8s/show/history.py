"""
history.py --- diffs sets, paths and shows; reverts; spot renames; the changelog

Contains:
    diff_sets(): lists spots moved, turned, added or removed and forms changed between sets
    diff_paths(): lists spots and routes whose effective paths differ between transitions
    diff_show(): summarizes every difference between two shows as a JSON-safe dict
    revert(): saves the documents of an earlier revision as a new revision
    changelog(): lists revisions since a revision as terse lines
"""

from datetime import datetime

from e8s.choreo.models import Set
from e8s.choreo.path_models import TransitionSpec
from e8s.core.errors import LockedError
from e8s.core.ids import FormId, SpotId
from e8s.core.json_types import JsonValue
from e8s.core.units import angle_diff
from e8s.core.util import approx_equal, natural_sort
from e8s.show.backend import revisions_after
from e8s.show.diff_render import render_changes
from e8s.show.documents import migrated_view
from e8s.show.files import require_writable
from e8s.show.history_models import PathDiff, Revision, SetDiff
from e8s.show.integrity import changed_paths
from e8s.show.items import changes
from e8s.show.models import Show
from e8s.show.storage import ROOT_REVISION
from e8s.show.workspace import Workspace

SHORT_ID = 7
TIME_FORMAT = "%Y-%m-%d %H:%M"


def _member_key(row: tuple[int | None, SpotId]) -> tuple[bool, int, SpotId]:
    return row[0] is None, row[0] or 0, row[1]


def _form_members(s: Set) -> dict[FormId, list[tuple[int | None, SpotId]]]:
    members: dict[FormId, list[tuple[int | None, SpotId]]] = {}
    for p in s.placements:
        if p.form is not None:
            members.setdefault(p.form, []).append((p.order, p.entity))
    return {form: sorted(rows, key=_member_key) for form, rows in members.items()}


def _changed_forms(a: Set, b: Set) -> list[FormId]:
    left, right = _form_members(a), _form_members(b)
    declared = set(a.forms) ^ set(b.forms)
    membership = {f for f in set(left) | set(right) if left.get(f) != right.get(f)}
    return natural_sort(declared | membership)


def diff_sets(a: Set, b: Set, tol: float = 1e-6) -> SetDiff:
    """Lists what differs between two sets.

    Args:
        a: Earlier set.
        b: Later set.
        tol: Meters and degrees below which values count as equal.

    Returns:
        diff: Moved (position or on-field change), turned, added and removed spots, and forms
            declared or re-membered differently.

    >>> from e8s.examples import two_set_show
    >>> first, second = two_set_show().sets
    >>> diff_sets(first, second).moved
    ('T1', 'T2', 'T3', 'T4')
    """
    left = {p.entity: p for p in a.placements}
    right = {p.entity: p for p in b.placements}
    common = [e for e in left if e in right]
    moved = [
        e
        for e in common
        if not approx_equal(left[e].point, right[e].point, abs_tol=tol)
        or left[e].on_field != right[e].on_field
    ]
    turned = [e for e in common if abs(angle_diff(left[e].facing, right[e].facing)) > tol]
    return SetDiff(
        moved=tuple(natural_sort(moved)),
        facing_changed=tuple(natural_sort(turned)),
        added=tuple(natural_sort(set(right) - set(left))),
        removed=tuple(natural_sort(set(left) - set(right))),
        forms_changed=tuple(_changed_forms(a, b)),
    )


def diff_paths(a: TransitionSpec, b: TransitionSpec) -> PathDiff:
    """Lists spots and routes whose effective paths differ; a missing row equals a default row.

    >>> from e8s.choreo.path_models import PathRow
    >>> plain = TransitionSpec(id=("1", "2"), counts=8.0)
    >>> late = plain.replace(rows={"T1": PathRow(entity="T1", start=2.0)})
    >>> diff_paths(plain, late).changed_rows
    ('T1',)
    """
    rows = [e for e in set(a.rows) | set(b.rows) if a.row(e) != b.row(e)]
    routes = [r for r in set(a.routes) | set(b.routes) if a.routes.get(r) != b.routes.get(r)]
    return PathDiff(
        changed_rows=tuple(natural_sort(rows)), routes_changed=tuple(natural_sort(routes))
    )


def diff_show(a: Show, b: Show) -> dict[str, JsonValue]:
    """Summarizes every difference between two shows; keys with no difference are left out.

    Built from the item changes between the shows, so every stored edit reaches some key: `title`,
    `pack`, `id`, `dependencies`, `extensions`, `sets` (added, removed, renamed, changed, counts,
    order_changed), `labels` (set labels and cues, placement notes), `forms`, `paths`, `cast`,
    `groups`, `selections`, `pins` and one flag per changed whole field (`sheet`, `timeline`,
    `facing_overrides`). Sets are named by display ID.

    >>> from e8s.examples import two_set_show
    >>> diff_show(two_set_show(), two_set_show().replace(title="B"))
    {'title': ['Test show', 'B']}
    """
    return render_changes(a, b, changes(a, b), diff_sets, diff_paths)


def revert(ws: Workspace, revision_id: str, at: datetime) -> Revision:
    """Saves the documents of an earlier revision as a new head revision.

    Hosts build undo on it: only the host knows which revisions its user made. The restored
    documents come back as they were, pinned and locked items included, and no `force` is asked:
    the host decides who may revert. A revision stored in an older format comes back as the
    migration stores it, the same documents `show_at` loads.

    Args:
        ws: Workspace; it moves to the head first.
        revision_id: Revision whose documents come back.
        at: Time stamp of the new revision.

    Returns:
        revision: The new head, whose `changed` lists each restored, re-added and deleted stored
            path; the head itself when nothing differs.

    >>> from datetime import UTC
    >>> from e8s.show.memory_backend import InMemoryRepository
    >>> from e8s.show.show_io import load_show, save_show
    >>> from e8s.show.workspace import open_workspace
    >>> from e8s.examples import two_set_show
    >>> ws = open_workspace(InMemoryRepository(), "s")
    >>> first = save_show(ws, two_set_show(), datetime(2026, 11, 11, tzinfo=UTC))
    >>> _ = save_show(ws, load_show(ws).replace(title="B"), datetime(2026, 11, 12, tzinfo=UTC))
    >>> _ = revert(ws, first.id, datetime(2026, 11, 13, tzinfo=UTC))
    >>> load_show(ws).title
    'Test show'
    """
    target = ws.repo.get_revision(ws.show_id, revision_id)
    ws.refresh()
    old, head = migrated_view(ws.tree_at(target.id)), ws.tree_at(ws.revision)
    restored = changed_paths(old, head)
    for path in restored:
        if path in old:
            _require_restorable(path, target.id)
    return ws._commit_stored({p: old.get(p) for p in restored}, at=at)


def _require_restorable(path: str, revision_id: str) -> None:
    """Refuses a derived table an old revision stores, naming it and what is allowed."""
    try:
        require_writable(path)
    except LockedError as err:
        raise LockedError(
            f"revision {revision_id[:SHORT_ID]} stores {path}, a derived table"
            " that revert cannot restore",
            hint=f"{path} is computed from the show; revert to a revision that stores no such"
            " table, or edit forms.json, set.py or paths instead",
            context={"path": path, "revision": revision_id},
            code=err.code,
        ) from err


def _line(revision: Revision) -> str:
    when = revision.at.strftime(TIME_FORMAT)
    return f"{revision.id[:SHORT_ID]} {when} ({', '.join(revision.changed)})"


def changelog(ws: Workspace, since: str = ROOT_REVISION) -> str:
    """Lists revisions after `since`, oldest first, as `<short id> <at> (<paths>)` lines.

    >>> from datetime import UTC
    >>> from e8s.show.memory_backend import InMemoryRepository
    >>> from e8s.show.workspace import open_workspace
    >>> from e8s.show.show_io import save_show
    >>> from e8s.examples import two_set_show
    >>> ws = open_workspace(InMemoryRepository(), "s")
    >>> first = save_show(ws, two_set_show(), datetime(2026, 11, 11, tzinfo=UTC))
    >>> _ = ws.write("/sets/1/set.py", "pass", at=datetime(2026, 11, 11, 0, 5, tzinfo=UTC))
    >>> changelog(ws, first.id).split(" ", 1)[1]
    '2026-11-11 00:05 (/sets/1/set.py)'
    """
    log = revisions_after(ws.show_id, ws.repo.revisions(ws.show_id), since)
    return "\n".join(map(_line, log))
