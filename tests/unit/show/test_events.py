#!/usr/bin/env python3

"""
test_events.py --- tests that canvas events derive from changed documents and replay to head

Contains:
    test_events_since_decodes_no_whole_show: decodes one document per changed document, never the
        unchanged rest of each show, and assembles no show, through a repository object that
        holds none of the designer's loaded documents
    test_events_since_on_the_designer_repository_decodes_at_most_the_changed_documents: takes
        the documents the designer's loads decoded, and still assembles no show
    test_events_since_assembles_no_show_for_set_form_and_path_edits: derives form, path, count
        and move events without assembling or validating a show
    test_events_since_decodes_no_revision_without_show_documents: skips the show decode of a
        revision that changed no show document
    test_every_event_kind_round_trips_through_json: rebuilds each event kind from its JSON
    test_events_since_the_root_of_a_legacy_repository: derives events from a v0.2 repository's
        first revision
    test_event_ids_are_checked_on_decode: refuses an event ID that breaks the sheet ID rule
    test_events_since_replay_reproduces_head_after_random_edits: replays random edit sequences
        onto the base show and gets the head show
    test_regression_form_deletion_is_a_delete_form_event: derives and replays a form deletion
    test_regression_locked_form_deletion_needs_force: refuses replaying a locked form's deletion
    test_regression_transition_paths_edit_without_counts_change_is_reported: reports a changed
        path row as edit_paths
    test_regression_events_since_ignores_a_revision_record_that_hides_a_change: finds the
        documents a revision changed from its tree, not from its record's changed list
    test_regression_a_proposal_on_a_form_deleted_at_head_is_stale: refuses accepting an edit of
        a form the head deleted
    test_regression_replay_of_a_form_stored_without_rebuild_equals_head: lists a form stored by
        `Show.replace` alone on its set, so the save replays to the head
    test_regression_save_refuses_a_form_its_set_was_re_placed_without: refuses the stale form
        until delete_form removes it, then replays to the head
    test_regression_save_refuses_a_form_whose_spots_a_re_place_cleared: refuses a form its spots
        stood on at the base revision and left, though no other form took them
    test_regression_re_placing_an_upgraded_set_keeps_its_listing_order: re-places an upgraded set
        with its own forms in another order, keeping its stored list, which replays as is
    test_regression_save_reads_no_base_set_a_save_leaves_unchanged: reads no base set for a set
        the save leaves unchanged
    test_regression_save_keeps_a_form_whose_members_were_all_deleted: saves a form whose every
        member spot was deleted, which validation does not report as stale
    test_regression_save_refuses_a_stale_form_the_same_save_edits: refuses a form its spots left
        though the same save changes its meta or transform
    test_regression_save_refuses_a_stale_form_of_a_renumbered_set: refuses a form its spots left
        when the same save renumbers its set
    test_regression_save_refuses_a_new_form_under_a_stale_id_until_it_is_deleted: refuses a new
        form under a stale form's ID until delete_form and a save, then replays to the head
    test_regression_save_refuses_a_listed_form_missing_or_on_another_set: refuses a set listing
        a form the show lost or moved, until delete_form removes it
"""

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from e8s.cast.spots import delete_spots
from e8s.choreo.form_models import Form
from e8s.choreo.form_ops import transform_form
from e8s.choreo.form_place import place
from e8s.choreo.forms import line_form
from e8s.choreo.match_ops import with_set
from e8s.choreo.models import Placement, PlacementPatch, Set
from e8s.choreo.path_models import PathRow, TransitionSpec
from e8s.choreo.recipe_models import LineRecipe
from e8s.core.errors import ConflictError, LockedError, SchemaError, ShowValidationError
from e8s.core.ids import ID_MAX_LENGTH, FormId, SetId, SpotId, make_tid
from e8s.core.json_types import JsonValue
from e8s.geo.affine import translation_matrix
from e8s.geo.shapes import line
from e8s.show.anchors import Anchor
from e8s.show.changes import apply_change
from e8s.show.collab import highlight
from e8s.show.collab_models import (
    EVENT_PAYLOADS,
    CanvasEvent,
    Comment,
    CountsOp,
    FormOp,
    PathsOp,
    PlacementOp,
)
from e8s.show.document_repository import DocumentRepository
from e8s.show.documents import dump_json
from e8s.show.events import apply_event, decode_event, delete_form, events_since
from e8s.show.files import show_changes
from e8s.show.manage import add_set, insert_subset
from e8s.show.models import Pin, Show
from e8s.show.pinning import pin
from e8s.show.proposals import accept, is_stale, propose
from e8s.show.renumber import renumber
from e8s.show.show_io import load_show, load_show_at, save_show
from e8s.show.storage import ROOT_REVISION
from e8s.show.structured import COMMENTS_DOC
from e8s.show.tree_parts import TreeParts
from e8s.show.validate import validate_show
from e8s.show.workspace import Workspace, open_workspace
from tests.fixtures.legacy_v020 import v020_workspace
from tests.fixtures.shows import two_set_show
from tests.helpers import open_session

AT = datetime(2026, 11, 11, 12, 0, tzinfo=UTC)
STEP = timedelta(minutes=1)
LATE = datetime(2026, 12, 1, tzinfo=UTC)
STALE_FIRST = line_form("a", ["T1", "T2"], (0, 9), (2, 9))
DISJOINT_SECOND = line_form("c", ["T3", "T4"], (0, 5), (2, 5))
FORM = Form(
    id=FormId("f1"),
    set=SetId("2"),
    recipe=LineRecipe(curve=line((0.0, 0.0), (6.0, 0.0))),
    members=(SpotId("T1"), SpotId("T2")),
)
EXTRA_SETS = 8
MAX_EXAMPLES = 25
MAX_EDITS = 6
EDIT_KINDS = ("move", "counts", "form_add", "form_delete", "paths", "pin")


def _wide_show() -> Show:
    show = add_set(two_set_show(), "3", 4.0)
    for number in range(4, 4 + EXTRA_SETS):
        show = add_set(show, str(number), 4.0)
    return show


def _move(entity: str, x: float, set_id: str = "2") -> PlacementOp:
    return PlacementOp(set_id=SetId(set_id), placement=Placement(entity=SpotId(entity), x=x, y=9.0))


def _save_edit(designer: Workspace, *ops: PlacementOp | FormOp | PathsOp | CountsOp) -> str:
    edited = apply_change(load_show(designer), list(ops), force=True)
    return save_show(designer, edited, AT + STEP).id


def _whole_reads(monkeypatch: pytest.MonkeyPatch, ws: Workspace) -> tuple[list[str], list[str]]:
    """Records each revision `ws.show_at` is asked for and each Show built, validated or not."""
    requested: list[str] = []
    assembled: list[str] = []
    show_at, validate, construct = ws.show_at, Show.model_validate, Show.model_construct

    def recording_show_at(revision: str) -> Show | None:
        requested.append(revision)
        return show_at(revision)

    def recording_validate(data: object, **kwargs: Any) -> Show:
        assembled.append("model_validate")
        return validate(data, **kwargs)

    def recording_construct(*args: Any, **kwargs: Any) -> Show:
        assembled.append("model_construct")
        return construct(*args, **kwargs)

    monkeypatch.setattr(ws, "show_at", recording_show_at)
    monkeypatch.setattr(Show, "model_validate", recording_validate)
    monkeypatch.setattr(Show, "model_construct", recording_construct)
    return requested, assembled


class _EventsRead(NamedTuple):
    """Holds what one events_since call over four one-spot saves decoded and assembled."""

    decoded: int
    changed: list[str]
    requested: list[str]
    assembled: list[str]


def _events_read(monkeypatch: pytest.MonkeyPatch, *, is_own_repository: bool) -> _EventsRead:
    """Saves four one-spot edits through a designer and reads their events through an agent.

    The agent opens on the designer's repository object, or on its own over the same backend.
    """
    repo, agent, designer = open_session(_wide_show(), AT)
    if is_own_repository:
        agent = open_workspace(DocumentRepository(repo.backend), designer.show_id)
    base = designer.revision
    edited = [
        _save_edit(designer, _move("T1", -1.0 - n, set_id)) for n, set_id in enumerate("2593")
    ]
    agent.show_at(base)
    before = agent._decode_cache.misses
    requested, assembled = _whole_reads(monkeypatch, agent)
    events = events_since(agent, base)
    changed = [path for r in agent.repo.revisions(agent.show_id)[1:] for path in r.changed]
    assert [(e.kind, e.revision) for e in events] == [("move", r) for r in edited]
    assert changed == [f"/sets/{set_id}/drill.json" for set_id in "2593"]
    return _EventsRead(agent._decode_cache.misses - before, changed, requested, assembled)


def test_events_since_decodes_no_whole_show(monkeypatch: pytest.MonkeyPatch) -> None:
    read = _events_read(monkeypatch, is_own_repository=True)
    assert read.decoded == len(read.changed)
    assert read.requested == []
    assert read.assembled == []


def test_events_since_on_the_designer_repository_decodes_at_most_the_changed_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read = _events_read(monkeypatch, is_own_repository=False)
    assert read.decoded <= len(read.changed)
    assert read.requested == []
    assert read.assembled == []


def test_events_since_assembles_no_show_for_set_form_and_path_edits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, agent, designer = open_session(_wide_show(), AT)
    base = designer.revision
    base_show = load_show(designer)
    row = PathRow(entity=SpotId("T2"), start=1)
    spec = TransitionSpec(id=make_tid("2", "3"), counts=4.0, rows={SpotId("T2"): row})
    _save_edit(designer, FormOp(form=FORM))
    _save_edit(designer, PathsOp(spec=spec))
    _save_edit(designer, CountsOp(set_id=SetId("5"), counts=6.0))
    _save_edit(designer, _move("T3", -4.0, "4"))
    agent.show_at(base)
    requested, assembled = _whole_reads(monkeypatch, agent)
    events = events_since(agent, base)
    assert [e.kind for e in events] == ["edit_form", "edit_paths", "set_counts", "move"]
    assert requested == []
    assert assembled == []
    monkeypatch.undo()
    replayed = base_show
    for event in events:
        replayed = apply_event(replayed, event, force=True)
    head = load_show(designer)
    assert replayed.replace(revision=head.revision) == head


def test_events_since_decodes_no_revision_without_show_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, agent, designer = open_session(_wide_show(), AT)
    base = designer.revision
    first = _save_edit(designer, _move("T1", -1.0))
    comment = Comment(id="c1", anchor=Anchor.on_set("2"), text="tighten the line")
    commented = designer.write(COMMENTS_DOC, dump_json([comment._dumped()]), at=AT + 2 * STEP).id
    last = _save_edit(designer, _move("T1", -2.0, "3"))
    requested: list[str] = []
    show_at = agent.show_at

    def recording_show_at(revision: str) -> Show | None:
        requested.append(revision)
        return show_at(revision)

    monkeypatch.setattr(agent, "show_at", recording_show_at)
    events = events_since(agent, base)
    assert [e.kind for e in events] == ["move", "comment", "move"]
    assert commented not in requested
    assert set(requested) <= {base, first, last}


def _every_event_kind() -> list[CanvasEvent]:
    pinned = Pin(target="set", id="2", reason="hold")
    payloads: dict[str, object] = {
        "move": _move("T1", 3.0),
        "edit_form": FormOp(form=FORM),
        "delete_form": FormOp(form=FORM),
        "edit_paths": PathsOp(spec=TransitionSpec(id=make_tid("1", "2"), counts=8.0)),
        "set_counts": CountsOp(set_id=SetId("2"), counts=6.0),
        "pin": pinned,
        "unpin": pinned,
        "comment": Comment(id="c1", anchor=Anchor.on_set("2"), text="tighten"),
        "highlight": highlight("pit", 10.0, at=AT, event_id="h1").payload,
    }
    return [
        CanvasEvent.model_validate({"id": f"e{n}", "at": AT, "kind": kind, "payload": payload})
        for n, (kind, payload) in enumerate(payloads.items())
    ]


def test_every_event_kind_round_trips_through_json() -> None:
    events = _every_event_kind()
    assert {e.kind for e in events} == set(EVENT_PAYLOADS)
    for event in events:
        raw = json.loads(json.dumps(event.to_json()))
        assert decode_event(raw) == event


def test_events_since_the_root_of_a_legacy_repository(tmp_path: Path) -> None:
    _, ws, expected = v020_workspace(tmp_path)
    first, second, head = expected["revisions"]
    events = events_since(ws, first)
    assert [(e.kind, e.revision) for e in events] == [
        ("edit_paths", second),
        ("pin", head),
        *[("move", head)] * 6,
    ]
    replayed = ws.show_at(first)
    assert replayed is not None
    for event in events:
        replayed = apply_event(replayed, event, force=True)
    assert replayed.replace(revision=head) == ws.show_at(head)
    assert events_since(ws, ROOT_REVISION) == events
    assert events_since(ws, head) == []


@pytest.mark.parametrize(
    "event_id",
    ["", " ", " e1", "e1 ", "e\n1", "e\x001", "e\u200b1", "e" * (ID_MAX_LENGTH + 1), "-e1", "con"],
)
def test_event_ids_are_checked_on_decode(event_id: str) -> None:
    raw: dict[str, JsonValue] = {
        "id": event_id,
        "at": AT.isoformat(),
        "kind": "highlight",
        "payload": {"zone": "pit", "ttl_s": 10.0},
    }
    with pytest.raises(SchemaError, match="bad event id"):
        decode_event(raw)


def test_regression_form_deletion_is_a_delete_form_event() -> None:
    with_form = two_set_show().replace(forms={"f1": FORM})
    _, agent, designer = open_session(with_form, AT)
    base_revision = designer.revision
    base = load_show(designer)
    save_show(
        designer,
        base.replace(forms={}, sets=(base.sets[0], base.sets[1].replace(forms=()))),
        AT + STEP,
    )
    (event,) = events_since(agent, base_revision)
    assert (event.kind, event.payload) == ("delete_form", FormOp(form=FORM))
    assert apply_event(base, event, force=True).forms == {}


def test_regression_locked_form_deletion_needs_force() -> None:
    locked = FORM.replace(locked=True)
    base = two_set_show().replace(forms={"f1": locked})
    event = CanvasEvent(id="e", at=AT, kind="delete_form", payload=FormOp(form=locked))
    with pytest.raises(LockedError):
        apply_event(base, event)
    assert apply_event(base, event, force=True).forms == {}


def test_regression_transition_paths_edit_without_counts_change_is_reported() -> None:
    _, agent, designer = open_session(two_set_show(), AT)
    base = designer.revision
    row = PathRow(entity=SpotId("T1"), start=2)
    spec = TransitionSpec(id=make_tid("1", "2"), counts=8.0, rows={SpotId("T1"): row})
    _save_edit(designer, PathsOp(spec=spec))
    (event,) = events_since(agent, base)
    assert (event.kind, event.payload) == ("edit_paths", PathsOp(spec=spec))


def test_regression_events_since_ignores_a_revision_record_that_hides_a_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, agent, designer = open_session(_wide_show(), AT)
    base_revision = designer.revision
    base = load_show(designer)
    hidden = _save_edit(designer, _move("T1", -1.0))
    later = _save_edit(designer, _move("T2", -2.0, "3"))
    log = agent.repo.revisions(agent.show_id)
    forged = [r.replace(changed=()) if r.id == hidden else r for r in log]
    assert "/sets/2/drill.json" in next(r.changed for r in log if r.id == hidden)
    monkeypatch.setattr(agent.repo, "revisions", {agent.show_id: forged}.__getitem__)
    events = events_since(agent, base_revision)
    assert [(e.kind, e.revision) for e in events] == [("move", hidden), ("move", later)]
    replayed = base
    for event in events:
        replayed = apply_event(replayed, event, force=True)
    head = load_show(designer)
    assert replayed.replace(revision=head.revision) == head


def test_regression_a_proposal_on_a_form_deleted_at_head_is_stale() -> None:
    _, agent, designer = open_session(two_set_show().replace(forms={"f1": FORM}), AT)
    swapped = FORM.replace(members=FORM.members[::-1])
    propose(agent, [FormOp(form=swapped)], "swap the ends", "p1", AT + STEP)
    designer.refresh()
    show = load_show(designer)
    without_form = show.replace(forms={}, sets=(show.sets[0], show.sets[1].replace(forms=())))
    save_show(designer, without_form, AT + 2 * STEP)
    assert is_stale(designer, "p1")
    with pytest.raises(ConflictError, match="form f1"):
        accept(designer, "p1", AT + 3 * STEP)
    assert "f1" not in load_show(designer).forms


def _replayed_and_head(designer: Workspace, agent: Workspace, start: str) -> tuple[Show, Show]:
    """Replays the events saved since `start` onto the show at `start`, beside the head show."""
    replayed = load_show_at(designer, start)
    for event in events_since(agent, start):
        replayed = apply_event(replayed, event)
    head = load_show(designer)
    return replayed.replace(revision=head.revision), head


def _placed(show: Show, *forms: Form) -> Show:
    """Places `forms` on set 2 and stores the filled forms beside the show's other forms."""
    placed, filled = place(show, "2", list(forms))
    return with_set(show, placed).replace(forms={**show.forms, **{f.id: f for f in filled}})


def test_regression_replay_of_a_form_stored_without_rebuild_equals_head() -> None:
    """Lists a form stored by `Show.replace` alone on its set, so the save replays to head."""
    _, agent, designer = open_session(two_set_show(), AT)
    start = designer.revision
    save_show(designer, load_show(designer).replace(forms={"f1": FORM}), AT + STEP)
    replayed, head = _replayed_and_head(designer, agent, start)
    assert head.set("2").forms == ("f1",)
    assert replayed == head


def test_regression_save_refuses_a_form_its_set_was_re_placed_without() -> None:
    """Refuses saving a form whose spots another form took, until delete_form removes it."""
    first = line_form("a", ["T1", "T2"], (0, 9), (2, 9))
    _, agent, designer = open_session(_placed(two_set_show(), first), AT)
    start = designer.revision
    re_placed = _placed(load_show(designer), line_form("b", ["T1", "T2", "T3"], (0, 12), (4, 12)))
    with pytest.raises(ShowValidationError) as refused:
        save_show(designer, re_placed, AT + STEP)
    assert refused.value.code == "STALE_FORM"
    assert refused.value.context["stale_forms"] == [{"set": "2", "form": "a"}]
    assert "delete_form" in refused.value.hint
    assert designer.revision == start
    save_show(designer, delete_form(re_placed, FormId("a")), AT + STEP)
    replayed, head = _replayed_and_head(designer, agent, start)
    assert head.set("2").forms == ("b",)
    assert replayed == head


def test_regression_save_refuses_a_form_whose_spots_a_re_place_cleared() -> None:
    """Refuses a form its spots stood on at the base revision and left, though none took them."""
    first = line_form("a", ["T1", "T2"], (0, 9), (2, 9))
    _, agent, designer = open_session(_placed(two_set_show(), first), AT)
    start = designer.revision
    re_placed = _placed(load_show(designer), line_form("c", ["T3", "T4"], (0, 5), (2, 5)))
    with pytest.raises(ShowValidationError) as refused:
        save_show(designer, re_placed, AT + STEP)
    assert refused.value.context["stale_forms"] == [{"set": "2", "form": "a"}]
    assert designer.revision == start
    save_show(designer, delete_form(re_placed, FormId("a")), AT + STEP)
    replayed, head = _replayed_and_head(designer, agent, start)
    assert head.set("2").forms == ("c",)
    assert replayed == head


def test_regression_re_placing_an_upgraded_set_keeps_its_listing_order(tmp_path: Path) -> None:
    """Re-places an upgraded set with its own forms in another order; its list replays as is."""
    repo, designer, _ = v020_workspace(tmp_path)
    agent = open_workspace(repo, designer.show_id)
    start = designer.revision
    base = load_show(designer)
    listed = base.set("2").forms
    assert listed != tuple(sorted(listed))
    re_placed = _placed(base, *[base.forms[f] for f in reversed(listed)])
    save_show(designer, re_placed, LATE)
    replayed, head = _replayed_and_head(designer, agent, start)
    assert head.set("2").forms == listed
    assert replayed == head


class _CountedBase:
    """Reads a base revision through TreeParts and records each set it reads."""

    def __init__(self, parts: TreeParts) -> None:
        self.parts = parts
        self.reads: list[str] = []

    def stored_set(self, owner: Set) -> Set | None:
        self.reads.append(owner.id)
        return self.parts.stored_set(owner)


def test_regression_save_reads_no_base_set_a_save_leaves_unchanged() -> None:
    """Reads no base set for a set the save leaves unchanged, though it lists an unbuilt form."""
    _, _, designer = open_session(two_set_show().replace(forms={"f1": FORM}), AT)
    base = load_show(designer)
    moved = with_set(base, base.set("1").with_placements({"T1": PlacementPatch(x=1.0)}))
    counted = _CountedBase(designer.parts_at(designer.revision))
    changes = show_changes(moved, designer.tree_at(designer.revision), base=counted)
    assert changes
    assert counted.reads == []


def test_regression_save_keeps_a_form_whose_members_were_all_deleted() -> None:
    """Saves a placed form whose every member spot was deleted; validation reports no stale form."""
    _, _, designer = open_session(
        _placed(two_set_show(), line_form("a", ["T1", "T2"], (0, 9), (2, 9))), AT
    )
    emptied = delete_spots(load_show(designer), "T1 + T2", force=True)
    assert emptied.forms[FormId("a")].spots == ()
    assert "STALE_FORM" not in {i.code for i in validate_show(emptied).issues}
    save_show(designer, emptied, AT + STEP)
    assert load_show(designer).set("2").forms == ("a",)


def _re_placed_without_a() -> tuple[Workspace, Workspace, str, Show]:
    """Saves set 2 placed with form a, then re-places it with c on other spots, unsaved."""
    _, agent, designer = open_session(_placed(two_set_show(), STALE_FIRST), AT)
    start = designer.revision
    return agent, designer, start, _placed(load_show(designer), DISJOINT_SECOND)


@pytest.mark.parametrize(
    "edit",
    [
        lambda form: form.replace(meta={"note": "kept"}),
        lambda form: transform_form(form, translation_matrix(1.0, 0.0)),
    ],
    ids=["meta", "transform"],
)
def test_regression_save_refuses_a_stale_form_the_same_save_edits(
    edit: Callable[[Form], Form],
) -> None:
    """Refuses a form its spots left though the same save edits it, so it differs from base."""
    _, designer, start, re_placed = _re_placed_without_a()
    edited = edit(re_placed.forms[FormId("a")])
    with pytest.raises(ShowValidationError) as refused:
        save_show(
            designer, re_placed.replace(forms={**re_placed.forms, edited.id: edited}), AT + STEP
        )
    assert refused.value.context["stale_forms"] == [{"set": "2", "form": "a"}]
    assert designer.revision == start


def test_regression_save_refuses_a_stale_form_of_a_renumbered_set() -> None:
    """Refuses a form its spots left when the same save renumbers its set and restamps it."""
    _, designer, start, re_placed = _re_placed_without_a()
    inserted, _ = insert_subset(re_placed, "1", 2.0)
    renumbered, _ = renumber(inserted)
    assert renumbered.forms[FormId("a")].set == "3"
    with pytest.raises(ShowValidationError) as refused:
        save_show(designer, renumbered, AT + STEP)
    assert refused.value.context["stale_forms"] == [{"set": "3", "form": "a"}]
    assert designer.revision == start


def test_regression_save_refuses_a_new_form_under_a_stale_id_until_it_is_deleted() -> None:
    """Refuses a new form stored under a stale form's ID; deleting and saving first lets it in."""
    agent, designer, start, re_placed = _re_placed_without_a()
    fresh = line_form("a", ["T1", "T2"], (0, 3), (2, 3), set_id="2")
    with pytest.raises(ShowValidationError) as refused:
        save_show(
            designer, re_placed.replace(forms={**re_placed.forms, FormId("a"): fresh}), AT + STEP
        )
    assert "delete_form" in refused.value.hint
    assert "save" in refused.value.hint
    save_show(designer, delete_form(re_placed, FormId("a")), AT + STEP)
    deleted = load_show(designer)
    save_show(designer, deleted.replace(forms={**deleted.forms, FormId("a"): fresh}), AT + 2 * STEP)
    replayed, head = _replayed_and_head(designer, agent, start)
    assert head.forms[FormId("a")] == fresh
    assert replayed == head


def test_regression_save_refuses_a_listed_form_missing_or_on_another_set() -> None:
    """Refuses saving a set that lists a form the show lost or stores on another set."""
    _, _, designer = open_session(two_set_show().replace(forms={"f1": FORM}), AT)
    start = designer.revision
    show = load_show(designer)
    lost = show.replace(forms={})
    with pytest.raises(ShowValidationError) as refused:
        save_show(designer, lost, AT + STEP)
    assert refused.value.code == "STALE_FORM"
    assert refused.value.context["missing_forms"] == [{"set": "2", "form": "f1"}]
    moved = show.replace(forms={"f1": FORM.replace(set=SetId("1"))})
    with pytest.raises(ShowValidationError) as elsewhere:
        save_show(designer, moved, AT + STEP)
    assert elsewhere.value.context["foreign_forms"] == [{"set": "2", "form": "f1"}]
    assert designer.revision == start
    save_show(designer, delete_form(show, FormId("f1")), AT + STEP)
    assert load_show(designer).set("2").forms == ()


def _edit(show: Show, kind: str, number: int) -> Show:
    if kind == "move":
        return apply_change(show, [_move("T1", float(number))], force=True)
    if kind == "counts":
        return apply_change(show, [CountsOp(set_id=SetId("3"), counts=4.0 + number)], force=True)
    if kind == "form_add":
        return apply_change(show, [FormOp(form=FORM)], force=True)
    if kind == "form_delete":
        kept = {k: f for k, f in show.forms.items() if k != "f1"}
        return show.replace(
            forms=kept,
            sets=tuple(s.replace(forms=tuple(f for f in s.forms if f != "f1")) for s in show.sets),
        )
    if kind == "paths":
        row = PathRow(entity=SpotId("T2"), start=number % 4)
        spec = TransitionSpec(id=make_tid("2", "3"), counts=4.0, rows={SpotId("T2"): row})
        return apply_change(show, [PathsOp(spec=spec)], force=True)
    return pin(show, "entity", "T4", f"hold {number}")


@settings(max_examples=MAX_EXAMPLES, deadline=None)
@example(["form_add", "form_delete"])
@example(["counts", "paths", "pin"])
@given(st.lists(st.sampled_from(EDIT_KINDS), min_size=1, max_size=MAX_EDITS))
def test_events_since_replay_reproduces_head_after_random_edits(kinds: list[str]) -> None:
    _, agent, designer = open_session(add_set(two_set_show(), "3", 4.0), AT)
    base_revision = designer.revision
    base = load_show(designer)
    for number, kind in enumerate(kinds):
        save_show(designer, _edit(load_show(designer), kind, number), AT + (number + 1) * STEP)
    replayed = base
    for event in events_since(agent, base_revision):
        replayed = apply_event(replayed, event, force=True)
    head = load_show(designer)
    assert replayed.replace(revision=head.revision) == head
