#!/usr/bin/env python3

"""
test_id_check.py --- benchmarks the ID check over every placement of a large show

Model fields run check_id on every stored ID, so loading 300 spots over 60 sets checks 18,000
spot IDs. The budget is 20 ms for all of them on the reference machine, times the session's
runner factor, for the fastest of five timed rounds; unlike the targets in test_budgets.py, this
one fails the benchmark run when missed.

Contains:
    test_check_id_over_a_large_show: checks 300 x 60 placement IDs within the scaled budget
"""

import timeit

import pytest
from pytest_benchmark.fixture import BenchmarkFixture

from e8s.core.ids import check_id
from tests.bench.runner_scale import RunnerBudget

pytestmark = pytest.mark.bench

SPOTS = 300
SETS = 60
SECTIONS = ("T", "B", "Flute_", "Sn.", "C12A")
BUDGET_S = 0.020
GATE_ROUNDS = 5
GATED_ROW = "test_id_check::check_id"


def _placement_ids() -> list[str]:
    spot_ids = [f"{SECTIONS[n % len(SECTIONS)]}{n}" for n in range(SPOTS)]
    return spot_ids * SETS


def test_check_id_over_a_large_show(
    benchmark: BenchmarkFixture, runner_budget: RunnerBudget
) -> None:
    ids = _placement_ids()

    def check_all() -> list[str]:
        return [check_id(spot_id, kind="spot") for spot_id in ids]

    benchmark.extra_info.update({"ids": len(ids)})
    assert benchmark(check_all) == ids
    fastest_s = min(timeit.repeat(check_all, number=1, repeat=GATE_ROUNDS))
    assert fastest_s < runner_budget.budget(GATED_ROW, fastest_s, BUDGET_S, benchmark.extra_info)
