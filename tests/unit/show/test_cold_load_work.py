#!/usr/bin/env python3

"""
test_cold_load_work.py --- counts the work load_show does on a reopened repository, which must
touch each stored document once

Each test stores a seeded show, reopens the repository folder with a workspace that keeps no
blob bytes, loads the show and counts calls: blob reads, JSON parses, model validations and
encodings. The bounds hold at 12 and at 120 sets: each document is read, parsed, validated and
encoded once, never a second time.

Contains:
    test_regression_load_reads_each_stored_blob_once: counts the blobs a cold load reads
    test_load_parses_and_validates_each_document_once: counts the parses and the top-level model
        validations of a cold load
    test_load_encodes_each_document_once: counts the documents a cold load encodes to check that
        the stored documents are exactly the show's encoding
"""

from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest

from e8s.choreo.form_models import Form
from e8s.choreo.models import Set
from e8s.choreo.path_models import TransitionSpec
from e8s.core.strict_json import parse_strict_json
from e8s.core.types import FrozenModel
from e8s.show import document_sources, workspace
from e8s.show.document_paths import is_show_doc
from e8s.show.document_repository import encode_cache_of
from e8s.show.file_repository import FileRepository
from e8s.show.integrity import LazyBlobs
from e8s.show.models import Show
from e8s.show.show_io import load_show, save_show
from e8s.show.workspace import open_workspace
from tests.fixtures.generators import seeded_show
from tests.fixtures.reopened_saves import blob_reads

AT = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
SHOW_ID = "cold_load"
SEED = 11
SIZES = [(6, 12), (40, 120)]
# Four format checks read show.json's version besides the decode: the decode's own, the migration
# view's two and the encode seed's.
EXTRA_SHOW_DOC_READS = 4


class _ColdLoad:
    """Holds what one cold load read, parsed, validated and encoded.

    Attributes:
        show: The loaded show.
        digests: Stored path to blob digest of the loaded revision's tree.
        reads: Digest of each blob read, in order.
        parses: Stored path to the times its document was parsed.
        validations: Model name to the times a document of that model was validated.
        encoded: Documents encoded to check the stored documents against the show's encoding.
    """

    def __init__(
        self,
        show: Show,
        digests: Mapping[str, str],
        reads: list[str],
        parses: Counter[str],
        validations: Counter[str],
        encoded: int,
    ) -> None:
        self.show = show
        self.digests = digests
        self.reads = reads
        self.parses = parses
        self.validations = validations
        self.encoded = encoded

    @property
    def documents(self) -> list[str]:
        """Lists the stored show documents of the loaded revision."""
        return [path for path in self.digests if is_show_doc(path)]


@contextmanager
def _counting_parses(monkeypatch: pytest.MonkeyPatch) -> Iterator[Counter[str]]:
    """Counts each document's JSON parses while the context is open."""
    parses: Counter[str] = Counter()

    def counted(raw: bytes, *, document: str) -> object:
        parses[document] += 1
        return parse_strict_json(raw, document=document)

    with monkeypatch.context() as patched:
        patched.setattr(document_sources, "parse_strict_json", counted)
        yield parses


@contextmanager
def _counting_validations(monkeypatch: pytest.MonkeyPatch) -> Iterator[Counter[str]]:
    """Counts the validations of each model class while the context is open."""
    validations: Counter[str] = Counter()
    validated: Callable[..., FrozenModel] = vars(FrozenModel)["_validated"].__func__

    def counted(
        cls: type[FrozenModel], data: object, *, context: Mapping[str, object] | None = None
    ) -> FrozenModel:
        validations[cls.__name__] += 1
        return validated(cls, data, context=context)

    with monkeypatch.context() as patched:
        patched.setattr(FrozenModel, "_validated", classmethod(counted))
        yield validations


def _cold_load(tmp_path: Path, spots: int, sets: int, monkeypatch: pytest.MonkeyPatch) -> _ColdLoad:
    """Stores a seeded show, then loads it through a new repository keeping no blob bytes."""
    save_show(open_workspace(FileRepository(tmp_path), SHOW_ID), seeded_show(SEED, spots, sets), AT)
    monkeypatch.setattr(workspace, "WORKSPACE_BLOB_BYTES", 0)
    repo = FileRepository(tmp_path)
    with (
        blob_reads(monkeypatch) as reads,
        _counting_parses(monkeypatch) as parses,
        _counting_validations(monkeypatch) as validations,
    ):
        ws = open_workspace(repo, SHOW_ID)
        show = load_show(ws)
    tree = ws.tree_at(ws.revision)
    assert isinstance(tree, LazyBlobs)
    cache = encode_cache_of(repo)
    assert cache is not None
    return _ColdLoad(show, tree.digests, reads, parses, validations, cache.checks)


@pytest.mark.parametrize(("spots", "sets"), SIZES)
def test_regression_load_reads_each_stored_blob_once(
    tmp_path: Path, spots: int, sets: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = _cold_load(tmp_path, spots, sets, monkeypatch)
    expected = Counter(load.digests[path] for path in load.documents)
    expected[load.digests["/show/show.json"]] += EXTRA_SHOW_DOC_READS
    assert Counter(load.reads) == expected


@pytest.mark.parametrize(("spots", "sets"), SIZES)
def test_load_parses_and_validates_each_document_once(
    tmp_path: Path, spots: int, sets: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = _cold_load(tmp_path, spots, sets, monkeypatch)
    assert load.parses == Counter(load.documents)
    for model, count in (
        (Set, sets),
        (TransitionSpec, sets - 1),
        (Form, len(load.show.forms)),
    ):
        assert load.validations[model.__name__] == count


@pytest.mark.parametrize(("spots", "sets"), SIZES)
def test_load_encodes_each_document_once(
    tmp_path: Path, spots: int, sets: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = _cold_load(tmp_path, spots, sets, monkeypatch)
    assert load.encoded == len(load.documents)
