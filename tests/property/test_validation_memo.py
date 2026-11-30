#!/usr/bin/env python3

"""
test_validation_memo.py --- checks that checks cached per frozen model refuse exactly as before

A set's repeated-spot check reads its cached spot index, a transition's key check is cached on
the spec, a form's repeated-member check is cached on the form, and a set remembers the cast it
last passed the show's cast check against. Each property compares the
outcome with the rule computed from scratch, for valid and invalid inputs, built validated or
unvalidated, then checked again inside a show.
The stale-form check asks the base revision before reading a form's spots; its property
compares every listed form against the original order.

Contains:
    test_key_check_refuses_exactly_the_mismatched_keys: a spec whose row or route keys name
        another value is refused with the first mismatch, whether built directly or checked by
        a show, and an accepted spec stays accepted when its show is validated again
    test_repeated_spot_check_refuses_exactly_the_repeats: a set placing a spot twice is refused,
        built directly or checked by a show, and an accepted set stays accepted
    test_repeated_member_check_refuses_exactly_the_repeats: a form listing a spot twice is
        refused, built directly or checked by a show, and an accepted form stays accepted
    test_cast_check_refuses_exactly_the_stray_spots: a show whose sets place spots its cast
        lacks is refused naming the first such set, whatever cast its sets passed before
    test_stale_form_check_asks_the_base_first_with_the_same_answer: reading the base set
        before the form's spots gives the stale-form answer of the original order
"""

from collections.abc import Mapping

import pytest
from hypothesis import given
from hypothesis import strategies as st

from e8s.choreo.form_models import Form
from e8s.choreo.models import Placement, Set
from e8s.choreo.path_models import PathRow, TransitionSpec
from e8s.choreo.set_forms import is_carried
from e8s.core.error_codes import ErrorCode
from e8s.core.errors import SchemaError
from e8s.core.ids import FormId
from e8s.show.models import Show
from e8s.show.storable import BaseRevision, ShowBase, _left_since_base
from tests.fixtures.generators import seeded_show

SEED = 3
SPOTS = 8
SETS = 4
SPEC_INDEX = 0
SET_INDEX = 1
FORM_ID = "guard_2"
MAX_NAMED_STRAY = 5

BASE = seeded_show(SEED, SPOTS, SETS)
ENTITIES = [str(entity) for entity in BASE.cast.ids()]

row_keys = st.lists(
    st.tuples(st.sampled_from(ENTITIES), st.sampled_from(ENTITIES)),
    max_size=len(ENTITIES),
    unique_by=lambda pair: pair[0],
)
swaps = st.lists(st.sampled_from(ENTITIES), max_size=3)
dropped_spots = st.lists(st.sampled_from(ENTITIES), max_size=3, unique=True)
members = st.lists(st.one_of(st.none(), st.sampled_from(ENTITIES)), max_size=4)


def _expected_mismatch(rows: Mapping[str, PathRow], spec: TransitionSpec) -> str | None:
    """Returns the message of the first row or route keyed by another ID, from scratch."""
    for key, row in rows.items():
        if key != row.entity:
            return f"row key {key} holds {row.entity}"
    for route_key, route in spec.routes.items():
        if route_key != route.id:
            return f"route key {route_key} holds {route.id}"
    return None


def _revalidated(show: Show) -> Show:
    return Show._validated({name: getattr(show, name) for name in Show.model_fields})


@given(row_keys)
def test_key_check_refuses_exactly_the_mismatched_keys(pairs: list[tuple[str, str]]) -> None:
    base = BASE.transitions[SPEC_INDEX]
    rows = {key: PathRow._validated({"entity": entity}) for key, entity in pairs}
    expected = _expected_mismatch(rows, base)
    data = {**base._dumped(), "rows": rows, "routes": base.routes}
    unvalidated = base.model_construct(**{**dict(base), "rows": rows})
    others = BASE.transitions[SPEC_INDEX + 1 :]
    if expected is not None:
        with pytest.raises(SchemaError, match=expected):
            TransitionSpec._validated(data)
        with pytest.raises(SchemaError, match=expected):
            _revalidated(BASE.replace(transitions=(unvalidated, *others)))
        return
    spec = TransitionSpec._validated(data)
    show = _revalidated(BASE.replace(transitions=(spec, *others)))
    assert _revalidated(show).transitions[SPEC_INDEX] is spec
    checked = _revalidated(BASE.replace(transitions=(unvalidated, *others)))
    assert _revalidated(checked).transitions[SPEC_INDEX] is unvalidated


@given(swaps)
def test_repeated_spot_check_refuses_exactly_the_repeats(repeated: list[str]) -> None:
    base = BASE.sets[SET_INDEX]
    by_entity: dict[str, Placement] = {p.entity: p for p in base.placements}
    placements = (*base.placements, *(by_entity[entity] for entity in repeated))
    entities = [p.entity for p in placements]
    is_repeated = len(set(entities)) != len(entities)
    unvalidated = Set.model_construct(**{**dict(base), "placements": placements})
    sets = (*BASE.sets[:SET_INDEX], unvalidated, *BASE.sets[SET_INDEX + 1 :])
    if is_repeated:
        with pytest.raises(SchemaError, match="places a spot twice"):
            Set._validated({**base._dumped(), "placements": placements})
        with pytest.raises(SchemaError, match="places a spot twice"):
            _revalidated(BASE.replace(sets=sets))
        return
    current = Set._validated({**base._dumped(), "placements": placements})
    others = (*BASE.sets[:SET_INDEX], current, *BASE.sets[SET_INDEX + 1 :])
    show = _revalidated(BASE.replace(sets=others))
    assert _revalidated(show).sets[SET_INDEX] is current
    assert _revalidated(BASE.replace(sets=sets)).sets[SET_INDEX] is unvalidated


@given(members)
def test_repeated_member_check_refuses_exactly_the_repeats(listed: list[str | None]) -> None:
    base = BASE.forms[FormId(FORM_ID)]
    spots = [member for member in listed if member is not None]
    is_repeated = len(set(spots)) != len(spots)
    unvalidated = Form.model_construct(**{**dict(base), "members": tuple(listed)})
    forms: dict[FormId, Form] = {**BASE.forms, FormId(FORM_ID): unvalidated}
    if is_repeated:
        with pytest.raises(SchemaError, match="lists a member twice"):
            Form._validated({**base._dumped(), "members": listed})
        with pytest.raises(SchemaError, match="lists a member twice"):
            _revalidated(BASE.replace(forms=forms))
        return
    current = Form._validated({**base._dumped(), "members": listed})
    accepted: dict[FormId, Form] = {**BASE.forms, FormId(FORM_ID): current}
    show = _revalidated(BASE.replace(forms=accepted))
    assert _revalidated(show).forms[FormId(FORM_ID)] is current
    assert _revalidated(BASE.replace(forms=forms)).forms[FormId(FORM_ID)] is unvalidated


def _expected_stray(show: Show, kept: frozenset[str]) -> tuple[str, list[str]] | None:
    """Returns the first set placing a spot outside `kept`, with those spots, from scratch."""
    for owner in show.sets:
        stray = [str(p.entity) for p in owner.placements if p.entity not in kept]
        if stray:
            return str(owner.id), stray[:MAX_NAMED_STRAY]
    return None


@given(dropped_spots, st.sampled_from(ENTITIES), st.integers(min_value=0, max_value=SETS - 1))
def test_cast_check_refuses_exactly_the_stray_spots(
    dropped: list[str], extra: str, index: int
) -> None:
    cast = BASE.cast.replace(spots=tuple(s for s in BASE.cast.spots if s.id not in dropped))
    kept = frozenset(cast.ids())
    owner = BASE.sets[index]
    placed = {p.entity for p in owner.placements}
    extras = () if extra in placed else (owner.placements[0].replace(entity=extra),)
    unvalidated = Set.model_construct(**{**dict(owner), "placements": owner.placements + extras})
    for sets in (BASE.sets, (*BASE.sets[:index], unvalidated, *BASE.sets[index + 1 :])):
        candidate = BASE.model_construct(**{**dict(BASE), "sets": sets, "cast": cast})
        expected = _expected_stray(candidate, kept)
        if expected is None:
            show = _revalidated(candidate)
            assert _revalidated(show).sets == sets
            continue
        with pytest.raises(SchemaError) as refused:
            _revalidated(candidate)
        assert refused.value.code == ErrorCode.UNKNOWN_SPOT
        assert (refused.value.context["set"], refused.value.context["spots"]) == expected


def _left_in_original_order(form_id: FormId, form: Form, owner: Set, base: BaseRevision) -> bool:
    if not form.spots or is_carried(form_id, form, owner):
        return False
    was = base.stored_set(owner)
    return was is not None and any(p.form == form_id for p in was.placements)


@given(st.integers(min_value=0, max_value=2**16), st.integers(min_value=0, max_value=SETS - 1))
def test_stale_form_check_asks_the_base_first_with_the_same_answer(seed: int, index: int) -> None:
    show = seeded_show(seed, SPOTS, SETS)
    owner = show.sets[index]
    untagged = owner.replace(placements=tuple(p.replace(form=None) for p in owner.placements))
    edited = show.replace(sets=(*show.sets[:index], untagged, *show.sets[index + 1 :]))
    for base in (ShowBase(None), ShowBase(show), ShowBase(edited)):
        for current in edited.sets:
            for form_id in current.forms:
                form = edited.forms[form_id]
                expected = _left_in_original_order(form_id, form, current, base)
                assert _left_since_base(form_id, form, current, base) is expected
