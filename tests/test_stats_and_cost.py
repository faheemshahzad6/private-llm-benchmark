import math

import pytest

from plbench.cost import CostAssumptions, break_even_busy_hours, cost_per_million_tokens, hourly_cost_usd
from plbench.power import mean_watts
from plbench.stats import mcnemar_exact, percentile, wilson_interval


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 90) == 5
    assert percentile([0, 10], 90) == 9


def test_wilson_interval_known_value():
    lo, hi = wilson_interval(50, 100)
    assert math.isclose(lo, 0.4038, abs_tol=1e-3) and math.isclose(hi, 0.5962, abs_tol=1e-3)


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert math.isclose(mcnemar_exact(0, 6), 2 / 64)
    assert mcnemar_exact(5, 5) == 1.0


def test_cost_by_hand():
    a = CostAssumptions(machine_price_usd=3650, years_of_life=1, power_draw_watts=100,
                        power_price_usd_per_kwh=0.5)
    # 3650 USD over 365 days of 10 busy hours = 1 USD per hour, plus 0.1 kW * 0.5 = 0.05 USD
    assert math.isclose(hourly_cost_usd(a, 10), 1.05)
    # 100 tokens/s = 360,000 tokens per hour
    assert math.isclose(cost_per_million_tokens(100, 10, a), 1.05 / 0.36)


def test_break_even_round_trips():
    a = CostAssumptions()
    price = cost_per_million_tokens(200, 6, a)
    assert math.isclose(break_even_busy_hours(200, price, a), 6)
    assert break_even_busy_hours(200, 0.0001, a) is None


def test_cost_rejects_bad_input():
    with pytest.raises(ValueError):
        cost_per_million_tokens(0, 8)
    with pytest.raises(ValueError):
        hourly_cost_usd(CostAssumptions(), 25)


def test_power_mean_from_accumulators():
    assert mean_watts((1_000_000, 100), (4_000_000, 160)) == 50.0
    assert mean_watts((5, 10), (5, 10)) is None
