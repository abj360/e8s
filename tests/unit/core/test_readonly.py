#!/usr/bin/env python3

"""
test_readonly.py --- tests ReadOnlyMap: no writes, dict equality, pickling and copying

Contains:
    test_*(): one behavior of e8s.core.readonly each
"""

import copy
import json
import pickle
from collections.abc import ItemsView, KeysView, Mapping, MutableMapping, ValuesView
from types import MappingProxyType
from typing import Annotated, cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from e8s.core.json_types import JsonValue
from e8s.core.readonly import ReadOnly, ReadOnlyMap
from e8s.core.types import FrozenModel, JsonAny


def test_read_only_map_equals_a_dict_and_reads_like_one() -> None:
    table = ReadOnlyMap({"a": 1, "b": 2})
    assert table == {"a": 1, "b": 2}
    assert table["a"] == 1
    assert list(table) == ["a", "b"]
    assert len(table) == 2


def test_read_only_map_refuses_writes() -> None:
    table = ReadOnlyMap({"a": 1})
    with pytest.raises(TypeError):
        table["a"] = 2  # type: ignore[index]
    with pytest.raises(AttributeError):
        table.update({"b": 1})  # type: ignore[attr-defined]


def test_read_only_map_copies_its_source() -> None:
    source = {"a": 1}
    table = ReadOnlyMap(source)
    source["a"] = 2
    assert table == {"a": 1}


def test_read_only_map_survives_pickle_and_deepcopy() -> None:
    table = ReadOnlyMap({"a": [1]})
    assert pickle.loads(pickle.dumps(table)) == table
    assert copy.deepcopy(table) == table
    assert isinstance(copy.deepcopy(table), ReadOnlyMap)


def test_read_only_annotation_stores_a_read_only_map_and_dumps_a_dict() -> None:
    class Holder(FrozenModel):
        table: Annotated[Mapping[str, int], ReadOnly()]

    holder = Holder(table={"a": 1})
    assert isinstance(holder.table, ReadOnlyMap)
    assert holder._dumped() == {"table": {"a": 1}}
    assert Holder.from_json(json.loads(json.dumps(holder.to_json()))) == holder


def test_read_only_map_hashes_equal_maps_alike_in_any_order() -> None:
    first, second = ReadOnlyMap({"a": 1, "b": (2, 3)}), ReadOnlyMap({"b": (2, 3), "a": 1})
    assert first == second
    assert hash(first) == hash(second)
    assert len({first, second}) == 1


def test_read_only_map_with_an_unhashable_value_is_unhashable() -> None:
    with pytest.raises(TypeError):
        hash(ReadOnlyMap({"a": ([1],)}))


class _AnyJsonHolder(FrozenModel):
    value: JsonAny = None


@pytest.mark.parametrize("value", [None, 3, "text", True, [1, [None]], {"k": [1, {"n": 2.5}]}])
def test_json_any_field_round_trips_every_json_kind(value: JsonValue) -> None:
    holder = _AnyJsonHolder(value=value)
    assert json.loads(json.dumps(holder.to_json())) == {"value": value}
    assert _AnyJsonHolder.from_json(holder.to_json()) == holder
    assert hash(holder) == hash(_AnyJsonHolder.from_json(holder.to_json()))


def test_json_any_field_stores_containers_read_only() -> None:
    mapping = _AnyJsonHolder(value={"k": [1, 2]}).value
    assert isinstance(mapping, Mapping)
    assert not isinstance(mapping, MutableMapping)
    assert mapping["k"] == (1, 2)


@given(
    st.dictionaries(st.text(max_size=2), st.integers(-2, 2), max_size=5),
    st.text(max_size=2),
    st.dictionaries(st.text(max_size=2), st.integers(-2, 2), max_size=5),
)
def test_read_only_map_reads_exactly_as_its_dict(
    source: dict[str, int], key: str, other: dict[str, int]
) -> None:
    table = ReadOnlyMap(source)
    assert (key in table) is (key in source)
    assert table.get(key) == source.get(key)
    assert table.get(key, -9) == source.get(key, -9)
    assert list(table.keys()) == list(source.keys())
    assert list(table.values()) == list(source.values())
    assert list(table.items()) == list(source.items())
    assert isinstance(table.keys(), KeysView)
    assert isinstance(table.values(), ValuesView)
    assert isinstance(table.items(), ItemsView)
    for same in (other, ReadOnlyMap(other), MappingProxyType(other)):
        assert (table == same) is (source == other)
        assert (table != same) is (source != other)
    assert table != list(source.items())


def test_read_only_map_refuses_an_unhashable_key_as_a_dict_does() -> None:
    table = ReadOnlyMap({"a": 1})
    unhashable: object = []
    with pytest.raises(TypeError):
        _ = unhashable in table
    with pytest.raises(TypeError):
        table.get(cast(str, unhashable))


@pytest.mark.parametrize(
    ("other", "is_equal"),
    [
        ({"a": 1, "b": 2}, True),
        ({"b": 2, "a": 1}, True),
        ({"a": 1, "b": 3}, False),
        ({"a": 1}, False),
        ({"a": 1, "b": 2, "c": 3}, False),
    ],
    ids=["same", "reordered", "one_value_changed", "key_missing", "key_extra"],
)
def test_read_only_map_compares_values_as_well_as_keys(
    other: dict[str, int], *, is_equal: bool
) -> None:
    table = ReadOnlyMap({"a": 1, "b": 2})
    for same in (other, ReadOnlyMap(other), MappingProxyType(other)):
        assert (table == same) is is_equal
        assert (table != same) is not is_equal
