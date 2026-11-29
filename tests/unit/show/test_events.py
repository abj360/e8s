#!/usr/bin/env python3

"""
test_events.py --- tests that canvas events derive from changed documents and replay to head

Contains:
    test_events_since_decodes_no_whole_show: decodes one document per changed document, never the
        unchanged rest of each show, and assembles no show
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
    test_regression_re_placing_an_upgraded_set_keeps_its_listing_order: re-places an upgraded set
        with its own forms in another order, keeping its stored list, which replays as is
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from e8s.choreo.form_models import Form
from e8s.choreo.form_place import place
from e8s.choreo.match_ops import with_set
from e8s.choreo.models import Placement
from e8s.choreo.path_models import PathRow, TransitionSpec
from e8s.choreo.recipe_models import LineRecipe
from e8s.core.errors import ConflictError, LockedError, SchemaError
from e8s.core.ids import ID_MAX_LENGTH, FormId, SetId, SpotId, make_tid
from e8s.core.json_types import JsonValue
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
from e8s.show.documents import dump_json
from e8s.show.events import apply_event, decode_event, events_since
from e8s.show.manage import add_set
from e8s.show.models import Pin, Show
from e8s.show.pinning import pin
from e8s.show.proposals import accept, is_stale, propose
from e8s.show.show_io import load_show, load_show_at, save_show
from e8s.show.storage import ROOT_REVISION
from e8s.show.structured import COMMENTS_DOC
from e8s.show.workspace import Workspace, open_workspace
from tests.fixtures.legacy_v020 import v020_workspace
from tests.fixtures.shows import two_set_show
from tests.helpers import open_session

AT = datetime(2026, 11, 11, 12, 0, tzinfo=UTC)
STEP = timedelta(minutes=1)
LATE = datetime(2026, 12, 1, tzinfo=UTC)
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


def test_events_since_decodes_no_whole_show(monkeypatch: pytest.MonkeyPatch) -> None:
    _, agent, designer = open_session(_wide_show(), AT)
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
    assert agent._decode_cache.misses - before == len(changed)
    assert set(requested) <= {base}
    assert assembled == []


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
    assert set(requested) <= {base}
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
