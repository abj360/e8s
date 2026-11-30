"""
document_grouping.py --- splits a show into groups of documents, each encoded from a few sources

Each stored document is encoded from a few source objects only: a set, the forms of one set, a
transition's paths, the cast, the sheet, the timeline, or show.json's own fields and the set
order. A group names those sources, the stored paths they encode to and how to encode them.

Contains:
    MAX_SHOW_GROUPS: most document groups one show at MAX_SETS has
    DocumentGroup: names the documents a group of sources encodes to, and how to encode them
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
from e8s.core.types import FrozenModel
from e8s.show.document_dump import dump_dumped_json, dump_show_doc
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
SHOW_FIELDS = tuple(n for n in Show._field_names() if n not in SPLIT_FIELDS and n != CAST_FIELD)


class DocumentGroup(NamedTuple):
    """Names the documents a group of sources encodes to, and how to encode them.

    Attributes:
        key: The paths, the identities of the sources and any inputs compared by value.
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


def _group(
    paths: tuple[str, ...], sources: Sequence[object], encode: Callable[[], tuple[bytes, ...]]
) -> DocumentGroup:
    return DocumentGroup((paths, tuple(map(id, sources))), tuple(sources), paths, encode)


def _dump_models(models: Sequence[FrozenModel]) -> tuple[bytes, ...]:
    return (dump_dumped_json([m.to_json() for m in models]),)


def _dump_model(model: FrozenModel) -> tuple[bytes, ...]:
    return (dump_dumped_json(model.to_json()),)


def _model_group(path: str, model: FrozenModel) -> DocumentGroup:
    return _group((path,), (model,), partial(_dump_model, model))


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
    require_storable(show)
    wanted = None if only is None else frozenset(only)
    keys = {s.id: set_key(s) for s in show.sets}
    groups = _model_groups(show, tuple(keys.values()), wanted)
    folders = None if wanted is None else _set_folders_in(wanted)
    owners = None if folders is None else [s for s in show.sets if keys[s.id] in folders]
    forms = _forms_by_set(show, None if owners is None else {s.id for s in owners})
    for current in show.sets if owners is None else owners:
        folder = keys[current.id]
        paths = (set_doc(folder), *role_docs(folder))
        group = _group(paths, (current,), partial(_dump_set, current))
        groups.append(group._replace(reads=(forms_doc(folder),)))
        if current.id in forms:
            found = forms[current.id]
            groups.append(_group((forms_doc(folder),), found, partial(_dump_models, found)))
    is_any_paths = wanted is None or any(p.startswith(TRANSITIONS_PREFIX) for p in wanted)
    for spec in show.transitions if is_any_paths else ():
        path = paths_doc((keys[spec.id[0]], keys[spec.id[1]]))
        if wanted is None or path in wanted:
            groups.append(_transition_group(spec, path))
    return [g for g in groups if wanted is None or not wanted.isdisjoint(g.paths)]


def _transition_group(spec: TransitionSpec, path: str) -> DocumentGroup:
    """Groups the paths stored at `path`; decoding gives them the destination set's counts."""
    group = _model_group(path, spec)
    return group._replace(inputs=(repr(spec.counts),))


def encode_groups(groups: Iterable[DocumentGroup]) -> dict[str, bytes]:
    """Encodes every document of some groups, without a cache.

    >>> from e8s.examples import two_set_show
    >>> sorted(encode_groups(document_groups(two_set_show())))[0]
    '/cast/cast.json'
    """
    return {
        path: raw for group in groups for path, raw in zip(group.paths, group.encode(), strict=True)
    }
