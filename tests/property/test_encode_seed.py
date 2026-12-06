#!/usr/bin/env python3

"""
test_encode_seed.py --- checks that seeding an encode cache records exactly the document groups
whose encoding is the stored bytes, compared byte by byte outside the cache

Random seeded shows are stored with some documents damaged so that they still decode but do not
encode back: one rewritten with another indent, one with its keys in insertion order, or paths
stored with other counts than their destination set's. Seeding by digest must report the tree
exact only when every stored show document equals the show's encoding byte for byte, and must
leave every other group to encode again on the next save, and only those.

Contains:
    test_seed_records_the_groups_whose_encoding_equals_the_stored_bytes: compares a seed's
        report and its recorded groups with a byte-for-byte reference on damaged trees
"""

import json
from collections.abc import Mapping

from hypothesis import event, given, settings
from hypothesis import strategies as st

from e8s.show.document_grouping import document_groups
from e8s.show.document_paths import is_show_doc
from e8s.show.documents import decode_show, encode_show
from e8s.show.encode_cache import EncodeCache
from e8s.show.integrity import blob_digest
from tests.fixtures.generators import seeded_show

MAX_DAMAGES = 3
DAMAGES = ("indent", "unsorted", "recount")
WIDE_INDENT = 4
OTHER_COUNTS = 99.0


def _damaged(docs: Mapping[str, bytes], kind: str, index: int) -> dict[str, bytes]:
    """Rewrites one stored document so that it still decodes, in a form the encoder never writes."""
    damaged = dict(docs)
    if kind == "recount":
        paths = sorted(p for p in docs if p.endswith("/paths.json"))
        if not paths:
            return damaged
        path = paths[index % len(paths)]
        damaged[path] = json.dumps({**json.loads(docs[path]), "counts": OTHER_COUNTS}).encode()
        return damaged
    documents = sorted(p for p in docs if p.endswith(".json") and p != "/show/show.json")
    path = documents[index % len(documents)]
    value = json.loads(docs[path])
    if kind == "indent":
        damaged[path] = json.dumps(value, indent=WIDE_INDENT, sort_keys=True).encode()
    else:
        damaged[path] = (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()
    return damaged


@settings(max_examples=60, deadline=None)
@given(
    seed=st.integers(0, 50),
    spots=st.integers(4, 8),
    sets=st.integers(2, 5),
    damages=st.lists(
        st.tuples(st.sampled_from(DAMAGES), st.integers(0, 200)), max_size=MAX_DAMAGES
    ),
)
def test_seed_records_the_groups_whose_encoding_equals_the_stored_bytes(
    seed: int, spots: int, sets: int, damages: list[tuple[str, int]]
) -> None:
    stored = encode_show(seeded_show(seed, spots, sets))
    for kind, index in damages:
        stored = _damaged(stored, kind, index)
    show = decode_show(stored)
    digests = {path: blob_digest(raw) for path, raw in stored.items()}
    reference = encode_show(show)
    cache = EncodeCache()
    is_exact = cache.seed(show, digests)
    differing = {path for path, raw in reference.items() if stored.get(path) != raw}
    event(f"documents that do not encode back: {min(len(differing), 2)}")
    assert is_exact == (not differing and set(reference) == {p for p in stored if is_show_doc(p)})
    before = cache.misses
    assert cache.changed(show, digests).changed == {path: reference[path] for path in differing}
    reencoded = [g for g in document_groups(show) if not differing.isdisjoint(g.paths)]
    assert cache.misses - before == sum(len(group.paths) for group in reencoded)
