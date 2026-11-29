#!/usr/bin/env python3

"""
test_models.py --- tests the Show aggregate: set and transition lookup, JSON round-trip

Contains:
    test_*(): one behavior of Show each
    test_regression_show_lookup_refuses_json: raises a taught SchemaError instead of writing
        TransitionId keys that from_json cannot read back
    test_regression_show_refuses_placements_outside_the_cast: refuses a set placing a spot the
        cast does not hold
    test_regression_show_lists_every_form_stamped_with_a_set: appends, by ID, the stamped forms
        a set leaves out of `Set.forms`, keeping the forms it names in their order
    test_regression_show_keeps_a_listed_form_it_does_not_store_on_the_set: keeps a listed form
        the show does not store, or stores on another set, for saving to refuse
"""

import json

import pytest

from e8s.choreo.forms import line_form
from e8s.choreo.path_models import PathRow, TransitionSpec
from e8s.core.caps import MAX_SETS
from e8s.core.error_codes import ErrorCode
from e8s.core.errors import SchemaError, UnknownRefError
from e8s.core.ids import LEGACY_IDS_KEY, FormId, SetId, SpotId, make_tid
from e8s.show.document_paths import SET_ORDER_FIELD
from e8s.show.documents import SHOW_DOC, decode_show, encode_show
from e8s.show.models import Show, ShowLookup
from tests.fixtures.shows import two_set_show


def test_set_lookup_and_unknown_suggests() -> None:
    show = two_set_show()
    assert show.set("2").counts == 8.0
    with pytest.raises(UnknownRefError) as info:
        show.set("3")
    assert "1" in info.value.hint or "2" in info.value.hint


def test_transition_ids_are_consecutive_pairs() -> None:
    assert two_set_show().transition_ids() == [("1", "2")]


def test_transition_id_resolves_a_pair_to_the_show_transition() -> None:
    show = two_set_show()
    tid = show.transition_id(("1", "2"))
    assert tid == show.transition_ids()[0]
    assert (tid.from_set, tid.to_set) == ("1", "2")
    with pytest.raises(UnknownRefError):
        show.transition_id(("2", "1"))


def test_missing_transition_defaults_to_destination_counts() -> None:
    spec = two_set_show().transition(("1", "2"))
    assert spec.counts == 8.0
    assert spec.rows == {}


def test_stored_transition_is_returned() -> None:
    stored = TransitionSpec(
        id=make_tid("1", "2"),
        counts=8.0,
        rows={SpotId("T1"): PathRow(entity=SpotId("T1"), start=2)},
    )
    show = two_set_show().replace(transitions=(stored,))
    assert show.transition(("1", "2")) == stored


def test_non_consecutive_transition_raises() -> None:
    with pytest.raises(UnknownRefError):
        two_set_show().transition(("2", "1"))


def test_duplicate_set_ids_rejected() -> None:
    show = two_set_show()
    with pytest.raises(SchemaError):
        Show.from_json({**show.to_json(), "sets": [show.sets[0].to_json()] * 2})


def test_set_index() -> None:
    assert two_set_show().set_index("2") == 1


def test_show_round_trips_json() -> None:
    show = two_set_show()
    assert Show.from_json(json.loads(json.dumps(show.to_json()))) == show


def test_regression_show_index_is_fresh_after_replace() -> None:
    """Finds a set added by `replace` or `model_copy`, never a stale cached position."""
    base = two_set_show()
    assert base.set_index("2") == 1
    third = base.sets[1].replace(id="3", key="3")
    for edited in (
        base.replace(sets=(*base.sets, third)),
        base.replace(sets=(*base.sets, third)),
    ):
        assert edited.set("3").id == "3"
        assert edited.set_index("3") == 2
        assert edited.transition_ids() == [("1", "2"), ("2", "3")]
        assert edited.transition(("2", "3")).counts == third.counts
    with pytest.raises(UnknownRefError):
        base.set("3")


def test_show_containers_hash() -> None:
    show = two_set_show()
    assert isinstance(hash(show.forms), int)
    assert isinstance(hash(show.dependencies), int)
    with pytest.raises(TypeError):
        show.dependencies["x"] = "1"  # type: ignore[index]


def test_regression_show_form_keys_pass_the_id_check() -> None:
    form = line_form("f-1", ["T1", "T2"], (0.0, 0.0), (4.0, 0.0), set_id="2")
    show = two_set_show()
    with pytest.raises(SchemaError):
        show.replace(forms={"f-1": form})
    dumped = show.to_json() | {"forms": {"f-1": form.to_json()}}
    assert list(Show._validated(dumped, context={LEGACY_IDS_KEY: True}).forms) == ["f-1"]


def test_regression_show_lookup_refuses_json() -> None:
    """Refuses both directions with NOT_SERIALIZABLE; the lookup is rebuilt from its Show."""
    with pytest.raises(SchemaError) as dumped:
        two_set_show().lookup.to_json()
    assert dumped.value.code is ErrorCode.NOT_SERIALIZABLE
    assert "show.lookup" in dumped.value.hint
    with pytest.raises(SchemaError) as loaded:
        ShowLookup.from_json({"positions": {}, "consecutive": {}, "stored": {}, "forms": {}})
    assert loaded.value.code is ErrorCode.NOT_SERIALIZABLE


def _show_of(count: int) -> Show:
    show = two_set_show()
    first, second = show.sets
    more = (second.replace(id=SetId(str(n)), key=None) for n in range(3, count + 1))
    return show.replace(sets=(first, second, *more))


def test_show_accepts_max_sets() -> None:
    """Accepts a show of exactly MAX_SETS sets."""
    assert len(_show_of(MAX_SETS).sets) == MAX_SETS


def test_regression_show_refuses_more_than_max_sets() -> None:
    """Refuses a show of MAX_SETS + 1 sets with TOO_MANY_SETS, built, edited or decoded."""
    with pytest.raises(SchemaError) as caught:
        _show_of(MAX_SETS + 1)
    assert caught.value.code == ErrorCode.TOO_MANY_SETS
    assert caught.value.context == {"sets": MAX_SETS + 1, "max_sets": MAX_SETS}
    assert f"{MAX_SETS:,}" in caught.value.hint
    full = _show_of(MAX_SETS)
    extra = full.sets[-1].replace(id=SetId(str(MAX_SETS + 1)), key=None)
    with pytest.raises(SchemaError) as edited:
        full.replace(sets=(*full.sets, extra))
    assert edited.value.code == ErrorCode.TOO_MANY_SETS
    dumped = full.to_json() | {"sets": [s.to_json() for s in (*full.sets, extra)]}
    with pytest.raises(SchemaError) as decoded:
        Show.from_json(dumped)
    assert decoded.value.code == ErrorCode.TOO_MANY_SETS


def test_regression_stored_show_checks_the_set_cap_before_loading_sets() -> None:
    """Refuses a show.json that lists MAX_SETS + 1 set keys before reading any set document."""
    docs = encode_show(two_set_show())
    show_doc = json.loads(docs[SHOW_DOC])
    show_doc[SET_ORDER_FIELD] = [f"s{n}" for n in range(MAX_SETS + 1)]
    docs[SHOW_DOC] = json.dumps(show_doc).encode()
    with pytest.raises(SchemaError) as caught:
        decode_show(docs)
    assert caught.value.code == ErrorCode.TOO_MANY_SETS
    assert caught.value.context == {"sets": MAX_SETS + 1, "max_sets": MAX_SETS}


def test_regression_show_refuses_placements_outside_the_cast() -> None:
    """Refuses a set placing a spot the cast does not hold, naming the set and the spot."""
    show = two_set_show()
    cast = show.cast.replace(spots=show.cast.spots[1:])
    dropped = show.cast.spots[0].id
    with pytest.raises(SchemaError) as caught:
        show.replace(cast=cast)
    assert caught.value.code == ErrorCode.UNKNOWN_SPOT
    assert caught.value.context["set"] == "1"
    assert caught.value.context["spots"] == [dropped]


def test_regression_show_lists_every_form_stamped_with_a_set() -> None:
    """Appends, by ID, the stamped forms a set leaves out, keeping the forms it names in order."""
    show = two_set_show()
    forms = {
        name: line_form(name, [spot], (0, 9), (2, 9), set_id="2")
        for name, spot in (("c", "T1"), ("b", "T2"), ("a", "T3"))
    }
    named = show.replace(sets=(show.sets[0], show.sets[1].replace(forms=("c",))), forms=forms)
    assert named.set("2").forms == ("c", "a", "b")
    assert named.set("1").forms == ()
    assert show.replace(forms=forms).set("2").forms == ("a", "b", "c")


def test_regression_show_keeps_a_listed_form_it_does_not_store_on_the_set() -> None:
    """Keeps a listed form the show does not store, or stores on another set: saving refuses it."""
    show = two_set_show()
    elsewhere = line_form("e", ["T1"], (0, 9), (2, 9), set_id="1")
    named = show.sets[1].replace(forms=(FormId("gone"), FormId("e")))
    edited = show.replace(sets=(show.sets[0], named), forms={"e": elsewhere})
    assert edited.set("2").forms == ("gone", "e")
    assert edited.set("1").forms == ("e",)
