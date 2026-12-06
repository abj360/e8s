#!/usr/bin/env python3

"""
test_document_dump.py --- ties the dump_dumped_json fast path to dump_json on random JSON values

Contains:
    test_fast_dump_equals_dump_json: gives identical bytes, or the same SchemaError, from both
        writers for nested JSON values holding the cases canonical_value treats specially
    test_fast_dump_equals_dump_json_on_values_without_other_errors: does the same where only
        `-0.0` and reserved-prefix keys can differ, so one error cannot hide another
    test_regression_int_at_the_digit_cap_takes_the_fast_path_and_one_past_it_is_refused: pins the
        line-length boundary at exactly MAX_INT_DIGITS and one digit more
    test_line_check_agrees_with_the_longest_split_line: checks the line-length test against the
        longest line of the text split at newlines, for short and long texts
"""

from collections.abc import Callable

from hypothesis import given, settings
from hypothesis import strategies as st

from e8s.core.canonical import INT_LIMIT, MAX_INT_DIGITS, MAX_NESTING
from e8s.core.errors import SchemaError
from e8s.show import document_dump
from e8s.show.documents import dump_dumped_json, dump_json

HUGE_INT = 10**700
CLEAN_EXAMPLES = 300
LOOKALIKES = ["-0.0", "-0.07", "x-0.0", "$showpy:map", "a$showpy:", "-0.0e1", "0.0"]

type Leaf = st.SearchStrategy[object]

texts = st.one_of(
    st.text(),
    st.sampled_from(LOOKALIKES),
    st.just("\ud800"),
    st.text(min_size=700, max_size=700, alphabet="0123456789"),
    st.text(min_size=400, max_size=400, alphabet="é€"),
)
floats = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True),
    st.sampled_from([-0.0, 0.0, 1.0, -1.0, 1e21, 1e-7, -0.07]),
)
ints = st.one_of(
    st.integers(),
    st.integers(min_value=INT_LIMIT - 5, max_value=HUGE_INT),
    st.integers(min_value=-HUGE_INT, max_value=-INT_LIMIT + 5),
)
scalars = st.one_of(st.none(), st.booleans(), ints, floats, texts)
keys = st.one_of(texts, st.text(max_size=3).map(lambda tail: f"$showpy:{tail}"))
clean_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-1000, max_value=1000),
    st.floats(allow_nan=False, allow_infinity=False),
    st.sampled_from([-0.0, 0.0, -0.07, 1.0]),
    st.sampled_from(LOOKALIKES),
)
clean_keys = st.one_of(st.sampled_from(LOOKALIKES), st.text(alphabet="abc", max_size=3))


def _nested(leaf: Leaf, key: st.SearchStrategy[str]) -> Leaf:
    return st.recursive(
        leaf,
        lambda inner: st.one_of(
            st.lists(inner, max_size=4), st.dictionaries(key, inner, max_size=4)
        ),
        max_leaves=12,
    )


def _nest(depth: int) -> object:
    value: object = [0]
    for _ in range(depth):
        value = {"k": value}
    return value


values = _nested(scalars, keys)
clean_values = _nested(clean_scalars, clean_keys)
deep_values = st.integers(min_value=MAX_NESTING - 2, max_value=MAX_NESTING + 3).map(_nest)


def _outcome(write: Callable[[object], bytes], value: object) -> bytes | str:
    try:
        return write(value)
    except SchemaError as exc:
        return f"SchemaError:{exc.code}"


@given(st.one_of(values, deep_values))
def test_fast_dump_equals_dump_json(value: object) -> None:
    assert _outcome(dump_dumped_json, value) == _outcome(dump_json, value)


@settings(max_examples=CLEAN_EXAMPLES)
@given(clean_values)
def test_fast_dump_equals_dump_json_on_values_without_other_errors(value: object) -> None:
    assert _outcome(dump_dumped_json, value) == _outcome(dump_json, value)


def test_regression_int_at_the_digit_cap_takes_the_fast_path_and_one_past_it_is_refused() -> None:
    at_cap = INT_LIMIT - 1
    assert len(str(at_cap)) == MAX_INT_DIGITS
    assert dump_dumped_json(at_cap) == dump_json(at_cap) == f"{at_cap}\n".encode()
    past_cap = INT_LIMIT
    assert _outcome(dump_dumped_json, past_cap) == _outcome(dump_json, past_cap)
    assert _outcome(dump_dumped_json, past_cap) == "SchemaError:SCHEMA"


line_texts = st.text(alphabet="ab \n", max_size=2 * MAX_INT_DIGITS) | st.integers(
    MAX_INT_DIGITS - 2, MAX_INT_DIGITS + 2
).map(lambda width: "a\n" + "b" * width)


@given(line_texts)
def test_line_check_agrees_with_the_longest_split_line(text: str) -> None:
    longest = max(map(len, text.split("\n")))
    is_long = document_dump._needs_normalizing(text, f"{text}\n".encode())
    assert is_long == (longest > MAX_INT_DIGITS)
