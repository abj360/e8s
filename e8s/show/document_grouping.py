"""
document_grouping.py --- splits a show into groups of documents, each encoded from a few sources

Each stored document is encoded from a few source objects only: a set, the forms of one set, a
transition's paths, the cast, the sheet, the timeline, or show.json's own fields and the set
order. A group names those sources, the stored paths they encode to and how to encode them.

Contains:
    MAX_SHOW_GROUPS: most document groups one show at MAX_SETS has
    DocumentGroup: names the documents a group of sources encodes to, and how to encode them
    GroupProbe: names a document group by its cache key and sources, and builds it when asked
    group_probes(): lists a probe per document group of a show, after checking it can be stored
    set_probe(): probes a set's set and role documents
    forms_probe(): probes the forms document of one set
    paths_probe(): probes the paths document of one stored transition, given its destination
        set's counts
    document_groups(): lists the document groups of a show, after checking it can be stored
    encode_groups(): encodes every document of some groups, without a cache
"""

from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from functools import partial
from typing import NamedTuple

from e8s.choreo.form_models import Form
from e8s.choreo.models import Set
from e8s.choreo.path_models import TransitionSpec
from e8s.core.caps import MAX_SETS
from e8s.core.ids import SetId
from e8s.core.types import FrozenModel
from e8s.show.document_dump import dump_dumped_json, dump_show_doc
from e8s.show.document_parts import is_same_float
from e8s.show.document_paths import (
    CAST_DOC,
    CAST_FIELD,
    ROLE_NAMES,
    SET_DOC_NAME,
    SET_ORDER_FIELD,
    SHEET_DOC,
    SPLIT_FIELDS,
    TIMELINE_DOC,
    forms_doc,
    paths_doc,
    role_docs,
    set_doc,
)
from e8s.show.migrate import SHOW_DOC, format_header
from e8s.show.models import Show
from e8s.show.role_documents import set_documents
from e8s.show.set_keys import set_key
from e8s.show.storable import require_storable

# Groups of one show at MAX_SETS: show.json, sheet, timeline and cast, then a set group and a
# forms group per set and a paths group per consecutive pair.
MAX_SHOW_GROUPS = 4 + 3 * MAX_SETS
SET_PARTS = (SET_DOC_NAME, *ROLE_NAMES)
SETS_PREFIX = "/sets/"
TRANSITIONS_PREFIX = "/transitions/"
SET_GROUP = "set"
FORMS_GROUP = "forms"
PATHS_GROUP = "paths"
SHOW_FIELDS = tuple(n for n in Show._field_names() if n not in SPLIT_FIELDS and n != CAST_FIELD)


class DocumentGroup(NamedTuple):
    """Names the documents a group of sources encodes to, and how to encode them.

    Attributes:
        key: What the documents are and where they are stored, such as a set's kind and folder,
            with the identities of the sources; show.json's also holds the set order.
        sources: Objects the documents are encoded from.
        paths: Stored paths of the documents, in the order `encode` returns them.
        encode: Encodes the documents, one bytes value per path.
        inputs: Values decoding takes from outside the documents, such as the counts a
            transition is given from its destination set; part of the content a seed matches.
        reads: Other stored paths whose bytes shape the decoded sources, such as the forms
            document a set's form list is relisted from; their digests join that content.
        is_weakly_held: Whether a cache entry references the sources weakly; show.json's field
            values cannot be, so its entries hold them.
    """

    key: Hashable
    sources: tuple[object, ...]
    paths: tuple[str, ...]
    encode: Callable[[], tuple[bytes, ...]]
    inputs: tuple[str, ...] = ()
    reads: tuple[str, ...] = ()
    is_weakly_held: bool = True


class GroupProbe(NamedTuple):
    """Names a document group by its cache key and sources, and builds the group when asked.

    Attributes:
        key: The cache key of the group `build` returns.
        sources: Objects the group's documents are encoded from.
        build: Builds the group: its paths and its encoder.
        is_weakly_held: Whether a cache entry references the sources weakly, as for the group.
    """

    key: Hashable
    sources: tuple[object, ...]
    build: Callable[[], DocumentGroup]
    is_weakly_held: bool = True


def _dump_models(models: Sequence[FrozenModel]) -> tuple[bytes, ...]:
    return (dump_dumped_json([m.to_json() for m in models]),)


def _dump_model(model: FrozenModel) -> tuple[bytes, ...]:
    return (dump_dumped_json(model.to_json()),)


def _model_group(path: str, model: FrozenModel) -> DocumentGroup:
    return DocumentGroup((path, id(model)), (model,), (path,), partial(_dump_model, model))


def _dump_set(current: Set) -> tuple[bytes, ...]:
    split = set_documents(current)
    return tuple(dump_dumped_json(split[name]) for name in SET_PARTS)


def _dump_show_doc(show: Show, order: tuple[str, ...]) -> tuple[bytes, ...]:
    fields = show._json_dumped(include=set(SHOW_FIELDS))
    return (dump_show_doc({**format_header(), **fields, SET_ORDER_FIELD: list(order)}),)


def _show_group(show: Show, order: tuple[str, ...]) -> DocumentGroup:
    """Keys show.json on the identity of each of its fields, item by item for a mapping.

    Copying a show rebuilds its mapping fields around the same items, so a mapping is keyed
    by its keys and the identity of each value.
    """
    sources: list[object] = []
    shape: list[Hashable] = []
    for name in SHOW_FIELDS:
        value = getattr(show, name)
        if isinstance(value, Mapping):
            items = tuple(value.items())
            sources.extend(item for _, item in items)
            shape.append(tuple((key, id(item)) for key, item in items))
        else:
            sources.append(value)
            shape.append(id(value))
    encode = partial(_dump_show_doc, show, order)
    key = (SHOW_DOC, order, tuple(shape))
    return DocumentGroup(key, tuple(sources), (SHOW_DOC,), encode, is_weakly_held=False)


def _forms_by_set(show: Show, set_ids: Collection[str] | None = None) -> dict[str, list[Form]]:
    """Groups the forms of a show by set, each set's forms in form ID order; some sets only."""
    named = (
        show.forms.items()
        if set_ids is None
        else ((form_id, form) for form_id, form in show.forms.items() if form.set in set_ids)
    )
    by_set: dict[str, list[Form]] = {}
    for _, form in sorted(named):
        by_set.setdefault(form.set, []).append(form)
    return by_set


def _set_folders_in(paths: Collection[str]) -> frozenset[str]:
    """Returns the set folder of every path under `/sets/`."""
    return frozenset(p.split("/")[2] for p in paths if p.startswith(SETS_PREFIX))


def _model_groups(
    show: Show, order: tuple[str, ...], only: frozenset[str] | None
) -> list[DocumentGroup]:
    """Lists show.json's group, then the sheet's, timeline's and cast's, the named ones only."""
    groups = [_show_group(show, order)] if only is None or SHOW_DOC in only else []
    models = ((SHEET_DOC, show.sheet), (TIMELINE_DOC, show.timeline), (CAST_DOC, show.cast))
    groups.extend(
        _model_group(path, model) for path, model in models if only is None or path in only
    )
    return groups


def _set_group_key(current: Set, folder: str) -> Hashable:
    return (SET_GROUP, folder, id(current))


def _forms_group_key(found: tuple[Form, ...], folder: str) -> Hashable:
    return (FORMS_GROUP, folder, tuple(map(id, found)))


def _paths_group_key(spec: TransitionSpec, folders: tuple[str, str], counts: float) -> Hashable:
    return (PATHS_GROUP, folders, id(spec), repr(counts))


def _set_group(current: Set, folder: str) -> DocumentGroup:
    paths = (set_doc(folder), *role_docs(folder))
    encode = partial(_dump_set, current)
    key = _set_group_key(current, folder)
    return DocumentGroup(key, (current,), paths, encode, reads=(forms_doc(folder),))


def _forms_group(found: tuple[Form, ...], folder: str) -> DocumentGroup:
    key = _forms_group_key(found, folder)
    return DocumentGroup(key, found, (forms_doc(folder),), partial(_dump_models, found))


def _dump_paths(spec: TransitionSpec, counts: float) -> tuple[bytes, ...]:
    """Dumps paths with their destination set's counts, which decoding gives them back."""
    return _dump_model(spec if is_same_float(spec.counts, counts) else spec.replace(counts=counts))


def _transition_group(
    spec: TransitionSpec, folders: tuple[str, str], counts: float
) -> DocumentGroup:
    """Groups a transition's paths, stored with the destination set's counts.

    Decoding gives paths the destination set's counts whatever the document holds, so paths
    whose own counts differ store those counts instead: the stored document is then exactly
    the encoding of what a decode of it returns.
    """
    encode = partial(_dump_paths, spec, counts)
    key = _paths_group_key(spec, folders, counts)
    return DocumentGroup(key, (spec,), (paths_doc(folders),), encode, (repr(counts),))


def _built(group: DocumentGroup) -> DocumentGroup:
    return group


def _set_probes(
    show: Show, keys: Mapping[SetId, str], folders: frozenset[str] | None
) -> list[GroupProbe]:
    """Probes each set's set and role documents, then its forms; named folders only."""
    owners = show.sets if folders is None else [s for s in show.sets if keys[s.id] in folders]
    forms = _forms_by_set(show, None if folders is None else {s.id for s in owners})
    probes: list[GroupProbe] = []
    for current in owners:
        folder = keys[current.id]
        probes.append(set_probe(current, folder))
        found = tuple(forms.get(current.id, ()))
        if found:
            probes.append(forms_probe(found, folder))
    return probes


def set_probe(current: Set, folder: str) -> GroupProbe:
    """Probes a set's set and role documents, stored under `folder`."""
    key = _set_group_key(current, folder)
    return GroupProbe(key, (current,), partial(_set_group, current, folder))


def forms_probe(found: tuple[Form, ...], folder: str) -> GroupProbe:
    """Probes the forms document of one set: its forms in form ID order, stored under `folder`."""
    key = _forms_group_key(found, folder)
    return GroupProbe(key, found, partial(_forms_group, found, folder))


def paths_probe(spec: TransitionSpec, folders: tuple[str, str], counts: float) -> GroupProbe:
    """Probes the paths document of one stored transition, between the two set folders.

    Args:
        spec: The stored paths.
        folders: Stored folders of the pair's two sets.
        counts: The destination set's counts, which the stored paths carry.

    Returns:
        probe: The probe of the paths group.
    """
    key = _paths_group_key(spec, folders, counts)
    return GroupProbe(key, (spec,), partial(_transition_group, spec, folders, counts))


def _transition_probes(
    show: Show, keys: Mapping[SetId, str], only: frozenset[str] | None
) -> list[GroupProbe]:
    """Probes the paths of each stored transition; named paths only."""
    if only is not None and not any(p.startswith(TRANSITIONS_PREFIX) for p in only):
        return []
    counts = {s.id: s.counts for s in show.sets}
    probes: list[GroupProbe] = []
    for spec in show.transitions:
        folders = (keys[spec.id[0]], keys[spec.id[1]])
        if only is None or paths_doc(folders) in only:
            probes.append(paths_probe(spec, folders, counts[spec.id[1]]))
    return probes


def group_probes(show: Show, *, only: Collection[str] | None = None) -> list[GroupProbe]:
    """Lists a probe per document group of a show, in document_groups() order, unbuilt.

    A probe holds the group's cache key and sources, which cost little to find, and builds the
    group itself, its paths and encoder, only when asked. A show that cannot be stored raises.
    With `only`, a probe is listed for every group that names one of the paths, and for few
    others: each set named by folder may list a group the paths do not name.

    Args:
        show: Show to split into groups.
        only: Stored paths to list groups for, or None for every group.

    Returns:
        probes: One probe per group listed.

    >>> from e8s.examples import two_set_show
    >>> [probe.key[0] for probe in group_probes(two_set_show())][3:]
    ['/cast/cast.json', 'set', 'set']
    """
    require_storable(show)
    wanted = None if only is None else frozenset(only)
    keys = {s.id: set_key(s) for s in show.sets}
    probes = [
        GroupProbe(g.key, g.sources, partial(_built, g), is_weakly_held=g.is_weakly_held)
        for g in _model_groups(show, tuple(keys.values()), wanted)
    ]
    probes += _set_probes(show, keys, None if wanted is None else _set_folders_in(wanted))
    return probes + _transition_probes(show, keys, wanted)


def document_groups(show: Show, *, only: Collection[str] | None = None) -> list[DocumentGroup]:
    """Lists the document groups of a show under set keys; empty forms and paths are left out.

    show.json is first, then the sheet, timeline and cast, each set's set and role documents
    followed by its forms, and the paths of each stored transition. A show that cannot be
    stored raises, so every encode checks the whole show. With `only`, a group none of whose
    paths `only` names is not built: the groups listed are exactly those of the whole list
    that name one of its paths, so the work follows the paths named, not the size of the show.

    >>> from e8s.examples import two_set_show
    >>> [group.paths[0] for group in document_groups(two_set_show())][:3]
    ['/show/show.json', '/show/sheet.json', '/time/timeline.json']
    >>> [group.paths[0] for group in document_groups(two_set_show(), only=["/sets/2/drill.json"])]
    ['/sets/2/set.json']
    """
    wanted = None if only is None else frozenset(only)
    groups = [probe.build() for probe in group_probes(show, only=wanted)]
    return [g for g in groups if wanted is None or not wanted.isdisjoint(g.paths)]


def encode_groups(groups: Iterable[DocumentGroup]) -> dict[str, bytes]:
    """Encodes every document of some groups, without a cache.

    >>> from e8s.examples import two_set_show
    >>> sorted(encode_groups(document_groups(two_set_show())))[0]
    '/cast/cast.json'
    """
    return {
        path: raw for group in groups for path, raw in zip(group.paths, group.encode(), strict=True)
    }
