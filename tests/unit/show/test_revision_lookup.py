#!/usr/bin/env python3

"""
test_revision_lookup.py --- tests reading one revision by ID: the log's answer at a bounded cost

Contains:
    test_revision_matches_log_for_every_revision: returns each log entry, first, middle and head
    test_revision_of_an_unknown_id_keeps_the_log_error: raises the log lookup's UnknownRefError
    test_revision_of_another_show_is_unknown: refuses a revision only another show holds
    test_layout1_revision_matches_its_chain: returns each chain entry and the log's error
    test_file_revision_fails_closed_as_the_log_does: raises the log's error for damaged files,
        a slot whose changed paths or parent were edited included
    test_regression_file_revision_refuses_a_slot_after_a_replaced_slot: raises CORRUPT when the
        slot before no longer holds the parent
    test_regression_file_revision_of_a_commit_in_flight_is_unknown: looks up the log when the
        record names a slot after the last
    test_regression_file_revision_keeps_the_history_cap: raises TOO_LARGE as log() does
    test_regression_file_revision_rereads_a_torn_head_slot_on_a_warm_backend: waits out each
        pause before it fails TORN_SLOT
    test_regression_file_revision_reads_a_bounded_number_of_files_at_1000_revisions: reads the
        record, its slot and the slot before, never the whole log
    test_regression_memory_revision_reads_one_index_entry_at_1000_revisions: looks up one entry
    test_get_revision_matches_revisions: returns each entry revisions() lists, and its error
    test_regression_a_backend_without_revision_is_refused_at_once: refuses it when the
        repository is made, naming the one-line implementation
    test_regression_get_revision_reads_a_bounded_number_of_files_at_1000_revisions: reads the
        record and two slots per call through the repository
    test_regression_proposals_and_revert_read_a_bounded_number_of_slots_at_1000_revisions:
        previews and accepts a proposal made 1,000 revisions back, and reverts to it, without
        reading the log
"""

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest

from e8s.choreo.models import Placement
from e8s.core.canonical import jcs
from e8s.core.error_codes import ErrorCode
from e8s.core.errors import E8sError, StorageError, UnknownRefError
from e8s.core.ids import SetId, SpotId
from e8s.examples import two_set_show
from e8s.show import durable_io, file_backend
from e8s.show.backend import RepositoryBackend, unknown_revision_error
from e8s.show.backend_checks import ReadBudget
from e8s.show.collab_models import PlacementOp
from e8s.show.document_repository import DocumentRepository
from e8s.show.file_backend import FileBackend
from e8s.show.history import revert
from e8s.show.history_models import Revision
from e8s.show.layout1 import Layout1Reader
from e8s.show.memory_backend import InMemoryRepository, _MemoryBackend
from e8s.show.proposals import accept, preview_proposal, propose
from e8s.show.torn_reads import TORN_READ_PAUSES_S
from e8s.show.workspace import Workspace, open_workspace
from tests.fixtures.histories import fill_history
from tests.fixtures.layout1 import write_layout1_root

AT = datetime(2026, 11, 11, 12, 0, tzinfo=UTC)
OTHER_AT = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
SHOW_ID = "show_1"
OTHER_SHOW_ID = "show_2"
SHORT_HISTORY = 5
MIDDLE = 2
LONG_HISTORY = 1_000
# A warm read takes the record, its slot and the slot before; a cold backend also reads the
# manifest and the last slot to find the head. A whole-log read takes about 2,000.
WARM_READS = 3
COLD_READS = 5
# Two reads when the target is the first revision: no slot comes before it.
FIRST_READS = 2
# Each of preview, accept and revert reads the base revision's slot and the one before, plus the
# slots its own commit and head lookups touch; a log read takes 1,000.
WORKFLOW_SLOT_READS = 8
PROPOSAL_ID = "p1"

type BackendFactory = Callable[[], RepositoryBackend]
type Failure = tuple[type[E8sError], ErrorCode | None, str]


@pytest.fixture(params=["memory", "file"])
def backend_factory(request: pytest.FixtureRequest, tmp_path: Path) -> BackendFactory:
    if request.param == "memory":
        shared = _MemoryBackend()
        return lambda: shared
    return lambda: FileBackend(tmp_path / "repo")


def _near_miss(revision_id: str) -> str:
    last = "0" if revision_id[-1] != "0" else "1"
    return revision_id[:-1] + last


def test_revision_matches_log_for_every_revision(backend_factory: BackendFactory) -> None:
    fill_history(backend_factory(), SHOW_ID, SHORT_HISTORY, at=AT)
    log = backend_factory().log(SHOW_ID)
    assert len(log) == SHORT_HISTORY
    for revision in log:
        assert backend_factory().revision(SHOW_ID, revision.id) == revision


def test_revision_of_an_unknown_id_keeps_the_log_error(backend_factory: BackendFactory) -> None:
    ids = fill_history(backend_factory(), SHOW_ID, SHORT_HISTORY, at=AT)
    near = _near_miss(ids[MIDDLE])
    expected = unknown_revision_error(SHOW_ID, near, ids)
    with pytest.raises(UnknownRefError) as caught:
        backend_factory().revision(SHOW_ID, near)
    assert (str(caught.value), caught.value.hint) == (str(expected), expected.hint)
    assert caught.value.context == expected.context
    assert ids[MIDDLE][:7] in caught.value.hint
    for malformed in ("", ids[0].upper(), "../" + ids[0][3:], ids[0][:-1]):
        with pytest.raises(UnknownRefError):
            backend_factory().revision(SHOW_ID, malformed)


def test_revision_of_another_show_is_unknown(backend_factory: BackendFactory) -> None:
    ids = fill_history(backend_factory(), SHOW_ID, SHORT_HISTORY, at=AT)
    others = fill_history(backend_factory(), OTHER_SHOW_ID, 2, at=OTHER_AT)
    assert backend_factory().revision(OTHER_SHOW_ID, others[0]).id == others[0]
    for revision_id in ids:
        with pytest.raises(UnknownRefError) as caught:
            backend_factory().revision(OTHER_SHOW_ID, revision_id)
        assert caught.value.context["show"] == OTHER_SHOW_ID


def test_layout1_revision_matches_its_chain(tmp_path: Path) -> None:
    repo = InMemoryRepository()
    ids = fill_history(repo.backend, SHOW_ID, SHORT_HISTORY, at=AT)
    write_layout1_root(repo, tmp_path)
    reader = Layout1Reader(tmp_path)
    assert [reader.revision(SHOW_ID, revision_id) for revision_id in ids] == reader.log(SHOW_ID)
    near = _near_miss(ids[MIDDLE])
    with pytest.raises(UnknownRefError) as caught:
        reader.revision(SHOW_ID, near)
    assert caught.value.hint == unknown_revision_error(SHOW_ID, near, ids).hint


def _failure(call: Callable[[], object]) -> Failure:
    with pytest.raises(E8sError) as caught:
        call()
    return type(caught.value), caught.value.code, str(caught.value)


def _delete_record(backend: FileBackend, ids: list[str]) -> None:
    backend._record_path(SHOW_ID, ids[MIDDLE]).unlink()


def _garble_record(backend: FileBackend, ids: list[str]) -> None:
    backend._record_path(SHOW_ID, ids[MIDDLE]).write_bytes(b"{")


def _move_record(backend: FileBackend, ids: list[str]) -> None:
    path = backend._record_path(SHOW_ID, ids[MIDDLE])
    record = json.loads(path.read_bytes())
    record["seq"] = MIDDLE
    path.write_text(json.dumps(record), encoding="utf-8")


def _delete_slot(backend: FileBackend, _ids: list[str]) -> None:
    backend._slot_path(SHOW_ID, MIDDLE + 1).unlink()


def _copy_next_slot(backend: FileBackend, _ids: list[str]) -> None:
    later = backend._slot_path(SHOW_ID, MIDDLE + 2).read_bytes()
    backend._slot_path(SHOW_ID, MIDDLE + 1).write_bytes(later)


def _tear_last_slot(backend: FileBackend, _ids: list[str]) -> None:
    path = backend._slot_path(SHOW_ID, SHORT_HISTORY)
    path.write_bytes(path.read_bytes()[:-1])


def _edit_slot(backend: FileBackend, seq: int, **fields: object) -> None:
    path = backend._slot_path(SHOW_ID, seq)
    stored = json.loads(path.read_bytes())
    path.write_bytes(jcs({**stored, **fields}) + b"\n")


def _edit_slot_changed(backend: FileBackend, _ids: list[str]) -> None:
    _edit_slot(backend, MIDDLE + 1, changed=["/b"])


def _edit_slot_parent(backend: FileBackend, ids: list[str]) -> None:
    _edit_slot(backend, MIDDLE + 1, parent=ids[0])


@pytest.mark.usefixtures("no_reread_pauses")
@pytest.mark.parametrize(
    "damage",
    [
        _delete_record,
        _garble_record,
        _move_record,
        _delete_slot,
        _copy_next_slot,
        _tear_last_slot,
        _edit_slot_changed,
        _edit_slot_parent,
    ],
)
def test_file_revision_fails_closed_as_the_log_does(
    tmp_path: Path, damage: Callable[[FileBackend, list[str]], None]
) -> None:
    root = tmp_path / "repo"
    ids = fill_history(FileBackend(root), SHOW_ID, SHORT_HISTORY, at=AT)
    damage(FileBackend(root), ids)
    from_log = _failure(lambda: FileBackend(root).log(SHOW_ID))
    assert _failure(lambda: FileBackend(root).revision(SHOW_ID, ids[MIDDLE])) == from_log
    assert from_log[1] in (ErrorCode.CORRUPT, ErrorCode.TORN_SLOT)


def test_regression_file_revision_refuses_a_slot_after_a_replaced_slot(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    ids = fill_history(FileBackend(root), SHOW_ID, SHORT_HISTORY, at=AT)
    first = FileBackend(root)._slot_path(SHOW_ID, 1).read_bytes()
    FileBackend(root)._slot_path(SHOW_ID, MIDDLE).write_bytes(first)
    with pytest.raises(E8sError) as caught:
        FileBackend(root).revision(SHOW_ID, ids[MIDDLE])
    assert caught.value.code == ErrorCode.CORRUPT
    assert "slot's parent is not the revision of the slot before" in str(caught.value)
    assert _failure(lambda: FileBackend(root).log(SHOW_ID))[1] == ErrorCode.CORRUPT


def test_regression_file_revision_of_a_commit_in_flight_is_unknown(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    ids = fill_history(FileBackend(root), SHOW_ID, SHORT_HISTORY, at=AT)
    FileBackend(root)._slot_path(SHOW_ID, SHORT_HISTORY).unlink()
    with pytest.raises(UnknownRefError) as caught:
        FileBackend(root).revision(SHOW_ID, ids[-1])
    assert caught.value.hint == unknown_revision_error(SHOW_ID, ids[-1], ids[:-1]).hint


def test_regression_file_revision_keeps_the_history_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    ids = fill_history(FileBackend(root), SHOW_ID, SHORT_HISTORY, at=AT)
    monkeypatch.setattr(file_backend, "MAX_REVISIONS", SHORT_HISTORY - 1)
    from_log = _failure(lambda: FileBackend(root).log(SHOW_ID))
    assert from_log[1] == ErrorCode.TOO_LARGE
    assert _failure(lambda: FileBackend(root).revision(SHOW_ID, ids[0])) == from_log


def test_regression_file_revision_rereads_a_torn_head_slot_on_a_warm_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    ids = fill_history(FileBackend(root), SHOW_ID, SHORT_HISTORY, at=AT)
    warm = FileBackend(root)
    assert warm.head(SHOW_ID) == ids[-1]
    _tear_last_slot(warm, ids)
    pauses: list[float] = []
    monkeypatch.setattr(time, "sleep", pauses.append)
    with pytest.raises(E8sError) as caught:
        warm.revision(SHOW_ID, ids[-1])
    assert caught.value.code == ErrorCode.TORN_SLOT
    assert pauses == list(TORN_READ_PAUSES_S)


@pytest.fixture(scope="module")
def long_history(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    """Builds a 1,000-revision file history once, skipping flushes, which reads never need."""
    root = tmp_path_factory.mktemp("history") / "repo"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(durable_io, "flush_file", lambda _descriptor: None)
        patch.setattr(durable_io, "flush_directory", lambda _path, **_flags: None)
        ids = fill_history(FileBackend(root), SHOW_ID, LONG_HISTORY, at=AT)
    return root, ids


@pytest.fixture
def file_reads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Records every slot, record and manifest file the file backend reads."""
    read: list[Path] = []
    real = FileBackend._read_raw

    def counted(
        backend: FileBackend,
        show_id: str,
        path: Path,
        kind: str,
        cap: int,
        budget: ReadBudget | None,
    ) -> bytes:
        read.append(path)
        return real(backend, show_id, path, kind, cap, budget)

    monkeypatch.setattr(FileBackend, "_read_raw", counted)
    return read


def test_regression_file_revision_reads_a_bounded_number_of_files_at_1000_revisions(
    long_history: tuple[Path, list[str]], file_reads: list[Path]
) -> None:
    root, ids = long_history
    targets = {"head": ids[-1], "parent": ids[-2], "middle": ids[LONG_HISTORY // 2]}
    for name, revision_id in targets.items():
        file_reads.clear()
        assert FileBackend(root).revision(SHOW_ID, revision_id).id == revision_id
        assert len(file_reads) <= COLD_READS, name
    warm = FileBackend(root)
    warm.head(SHOW_ID)
    for name, revision_id in targets.items():
        file_reads.clear()
        assert warm.revision(SHOW_ID, revision_id).id == revision_id
        assert len(file_reads) <= WARM_READS, name
    file_reads.clear()
    assert warm.revision(SHOW_ID, ids[0]).parent == ""
    assert len(file_reads) <= FIRST_READS


class _CountingIndex(dict[str, Revision]):
    """Counts the revisions read by key."""

    reads = 0

    def __getitem__(self, key: str) -> Revision:
        self.reads += 1
        return super().__getitem__(key)


def test_regression_memory_revision_reads_one_index_entry_at_1000_revisions() -> None:
    backend = _MemoryBackend()
    ids = fill_history(backend, SHOW_ID, LONG_HISTORY, at=AT)
    index = _CountingIndex(backend._revisions[SHOW_ID])
    backend._revisions[SHOW_ID] = index
    for revision_id in (ids[0], ids[LONG_HISTORY // 2], ids[-1]):
        index.reads = 0
        assert backend.revision(SHOW_ID, revision_id).id == revision_id
        assert index.reads == 1


def test_get_revision_matches_revisions(backend_factory: BackendFactory) -> None:
    repo = DocumentRepository(backend_factory())
    ids = fill_history(repo.backend, SHOW_ID, SHORT_HISTORY, at=AT)
    for revision in repo.revisions(SHOW_ID):
        assert repo.get_revision(SHOW_ID, revision.id) == revision
    near = _near_miss(ids[MIDDLE])
    with pytest.raises(UnknownRefError) as caught:
        repo.get_revision(SHOW_ID, near)
    assert caught.value.hint == unknown_revision_error(SHOW_ID, near, ids).hint


class _BeforeRevisionLookup:
    """Stands for a backend written before revision() joined the protocol."""

    def shows(self) -> list[str]:
        return []


def test_regression_a_backend_without_revision_is_refused_at_once() -> None:
    with pytest.raises(StorageError) as caught:
        DocumentRepository(cast(RepositoryBackend, _BeforeRevisionLookup()))
    assert caught.value.code == ErrorCode.STORAGE
    assert caught.value.context == {"backend": "_BeforeRevisionLookup"}
    assert "revision_in_log(show_id, self.log(show_id), revision_id)" in caught.value.hint


def test_regression_get_revision_reads_a_bounded_number_of_files_at_1000_revisions(
    long_history: tuple[Path, list[str]], file_reads: list[Path]
) -> None:
    root, ids = long_history
    repo = DocumentRepository(FileBackend(root))
    repo.head(SHOW_ID)
    for revision_id in (ids[-1], ids[-2], ids[LONG_HISTORY // 2], ids[1]):
        file_reads.clear()
        assert repo.get_revision(SHOW_ID, revision_id).id == revision_id
        assert len(file_reads) <= WARM_READS


@pytest.fixture
def slot_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Records the number of every slot the file backend reads."""
    read: list[int] = []
    real = FileBackend._read_slot

    def counted(
        backend: FileBackend,
        show_id: str,
        seq: int,
        budget: ReadBudget | None = None,
        *,
        is_last: bool = True,
    ) -> Revision:
        read.append(seq)
        return real(backend, show_id, seq, budget, is_last=is_last)

    monkeypatch.setattr(FileBackend, "_read_slot", counted)
    return read


def _proposal_far_back(tmp_path: Path) -> tuple[DocumentRepository, str]:
    """Saves a show, lands 1,000 revisions on it, then proposes an edit against the first."""
    repo = DocumentRepository(FileBackend(tmp_path / "repo"))
    first = repo.put_show(SHOW_ID, two_set_show(), expected_revision="", at=AT)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(durable_io, "flush_file", lambda _descriptor: None)
        patch.setattr(durable_io, "flush_directory", lambda _path, **_flags: None)
        tree = repo.backend.tree(SHOW_ID, first.id)
        fill_history(repo.backend, SHOW_ID, LONG_HISTORY, at=OTHER_AT, parent=first.id, tree=tree)
    op = PlacementOp(set_id=SetId("2"), placement=Placement(entity=SpotId("T1"), x=-2.0, y=9.0))
    propose(Workspace(repo, SHOW_ID, first.id), [op], "", PROPOSAL_ID, OTHER_AT)
    return repo, first.id


def test_regression_proposals_and_revert_read_a_bounded_number_of_slots_at_1000_revisions(
    tmp_path: Path, slot_reads: list[int]
) -> None:
    repo, first = _proposal_far_back(tmp_path)
    slot_reads.clear()
    preview = preview_proposal(open_workspace(repo, SHOW_ID), PROPOSAL_ID)
    assert [p.entity for moved in preview.placements.values() for p in moved] == ["T1"]
    assert len(slot_reads) <= WORKFLOW_SLOT_READS
    slot_reads.clear()
    accepted = accept(open_workspace(repo, SHOW_ID), PROPOSAL_ID, OTHER_AT)
    assert repo.head(SHOW_ID) == accepted.id
    assert len(slot_reads) <= WORKFLOW_SLOT_READS
    slot_reads.clear()
    reverted = revert(open_workspace(repo, SHOW_ID), first, OTHER_AT)
    assert repo.get_show(SHOW_ID).sets == repo.get_show(SHOW_ID, first).sets
    assert reverted.parent == accepted.id
    assert len(slot_reads) <= WORKFLOW_SLOT_READS
