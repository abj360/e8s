#!/usr/bin/env python3

"""
test_transform_scratch.py --- tests that the core's transforms never ask Rust for a buffer
that may not fit

Contains:
    test_regression_scratch_that_cannot_be_allocated_raises_memory_error: respacing and
        spreading points take their scratch from numpy, so a buffer numpy cannot allocate
        raises MemoryError instead of aborting in a Rust allocation
    test_regression_a_ring_too_long_to_copy_raises_memory_error: mapping a curve's defining
        points reserves their copy fallibly, so a sequence too long to copy raises MemoryError
    test_a_ring_whose_length_under_reports_maps_every_point: the reserved copy grows past a
        length that under-reports, fallibly, and every point is mapped
"""

from collections.abc import Callable, Iterator

import numpy as np
import numpy.typing as npt
import pytest

from e8s._core import geo

POINTS = np.array([[0.0, 0.0], [3.0, 1.0], [1.0, 4.0], [2.0, 2.0]])
CALLS: dict[str, Callable[[], object]] = {
    "respace_points": lambda: geo.respace_points(POINTS, 1.0, 0.5),
    "distribute_points": lambda: geo.distribute_points(POINTS, 0, None, None),
}
CLAIMED_POINTS = 2**62


@pytest.mark.parametrize("name", CALLS)
def test_regression_scratch_that_cannot_be_allocated_raises_memory_error(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Raises numpy's MemoryError for a refused 1-D scratch buffer; it came from Rust before."""
    real_empty = np.empty

    def refuse_scratch(
        shape: int | tuple[int, ...], dtype: npt.DTypeLike = float
    ) -> npt.NDArray[np.generic]:
        if isinstance(shape, int) or len(shape) == 1:
            raise MemoryError("scratch refused")
        made: npt.NDArray[np.generic] = real_empty(shape, dtype=dtype)
        return made

    monkeypatch.setattr(np, "empty", refuse_scratch)
    with pytest.raises(MemoryError, match="scratch refused"):
        CALLS[name]()


class LongRing:
    """Claims CLAIMED_POINTS points but holds two, like a sequence too long to copy."""

    def __len__(self) -> int:
        return CLAIMED_POINTS

    def __iter__(self) -> Iterator[tuple[float, float]]:
        return iter(((0.0, 0.0), (1.0, 0.0)))

    def __contains__(self, point: object) -> bool:
        return point in ((0.0, 0.0), (1.0, 0.0))


def test_regression_a_ring_too_long_to_copy_raises_memory_error() -> None:
    """Reserves 2**63 coordinates fallibly and raises MemoryError; it grew a Vec as it read."""
    with pytest.raises(MemoryError):
        geo.map_ring(LongRing(), np.eye(3))


class ShortRing:
    """Claims one point but holds three, like a sequence whose length under-reports."""

    def __len__(self) -> int:
        return 1

    def __iter__(self) -> Iterator[tuple[float, float]]:
        return iter(((0.0, 0.0), (1.0, 0.0), (1.0, 2.0)))

    def __contains__(self, point: object) -> bool:
        return point in ((0.0, 0.0), (1.0, 0.0), (1.0, 2.0))


def test_a_ring_whose_length_under_reports_maps_every_point() -> None:
    """Grows the reserved copy, fallibly, past the claimed length and maps every point."""
    mapped = geo.map_ring(ShortRing(), np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0, 0, 1]]))
    assert mapped == ((1.0, 0.0), (2.0, 0.0), (2.0, 2.0))
