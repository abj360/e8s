#!/usr/bin/env python3

"""
test_storage_saves.py --- checks that every save through a repository stores a fresh encode

Random sessions edit spots, reload, open fresh workspaces, load older revisions and put their
sets back, saving through one shared repository and so one shared encode cache. After every
save the stored tree must hold exactly the documents encode_show() gives for the saved show.

Contains:
    test_repository_saves_equal_a_fresh_encode: random edit, reload, old-revision and restore
        sessions, and the session that once dropped a restore, always store a fresh encode of
        the saved show
"""

from datetime import UTC, datetime, timedelta

from hypothesis import example, given, settings
from hypothesis import strategies as st

from e8s.show.document_paths import is_show_doc
from e8s.show.documents import encode_show
from e8s.show.memory_backend import InMemoryRepository
from e8s.show.models import Show
from e8s.show.show_io import load_show, load_show_at, save_show
from e8s.show.workspace import Workspace, open_workspace
from tests.fixtures.generators import seeded_show
from tests.property.test_storage_encoding import _move

SHOW_ID = "saved_show"
AT = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
STEP = timedelta(seconds=1)
SPOTS = 4
SETS = 3
MAX_OPS = 10
# Each example saves up to MAX_OPS times, so a quarter of the profile's examples keeps the
# default run short while the nightly profile still runs hundreds.
REPOSITORY_EXAMPLES = max(1, settings().max_examples // 4)
# Edit a set, load the head in a fresh workspace, load the first revision, put its set back:
# the restore was once dropped because the old show was seeded with the head's digests.
RESTORE_SESSION = [
    ("edit", 1, 0, 1.0),
    ("fresh", 0, 0, 0.0),
    ("old", 0, 0, 0.0),
    ("restore", 1, 0, 0.0),
]

OPS = ("edit", "reload", "fresh", "old", "restore")
indexes = st.integers(min_value=0, max_value=SETS - 1)
coordinates = st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False)
sessions = st.lists(
    st.tuples(st.sampled_from(OPS), indexes, indexes, coordinates), max_size=MAX_OPS
)


def _restored(show: Show, old: Show, index: int) -> Show | None:
    """Puts an older revision's set back into the show, or None when the set IDs differ."""
    position = index % len(show.sets)
    if position >= len(old.sets) or old.sets[position].id != show.sets[position].id:
        return None
    sets = (*show.sets[:position], old.sets[position], *show.sets[position + 1 :])
    return show.replace(sets=sets)


def _require_fresh_encode(ws: Workspace, revision: str, show: Show) -> None:
    tree = ws.tree_at(revision)
    fresh = encode_show(show)
    assert {path: tree[path] for path in fresh if path in tree} == fresh
    assert {path for path in tree if is_show_doc(path)} == set(fresh)


@settings(max_examples=REPOSITORY_EXAMPLES, deadline=None)
@example(seed=0, ops=RESTORE_SESSION)
@given(seed=st.integers(min_value=0, max_value=2**16), ops=sessions)
def test_repository_saves_equal_a_fresh_encode(
    seed: int, ops: list[tuple[str, int, int, float]]
) -> None:
    repo = InMemoryRepository()
    ws = open_workspace(repo, SHOW_ID)
    revisions = [save_show(ws, seeded_show(seed, SPOTS, SETS), AT).id]
    show = old = load_show(ws)
    for step, (name, first, second, x) in enumerate(ops, start=1):
        if name == "fresh":
            ws = open_workspace(repo, SHOW_ID)
        if name in ("fresh", "reload"):
            show = load_show(ws)
            continue
        if name == "old":
            old = load_show_at(ws, revisions[first % len(revisions)])
            continue
        edited = _move(show, first, second, x) if name == "edit" else _restored(show, old, first)
        if edited is None:
            continue
        revision = save_show(ws, edited, AT + STEP * step).id
        revisions.append(revision)
        _require_fresh_encode(ws, revision, edited)
        show = load_show(ws)
