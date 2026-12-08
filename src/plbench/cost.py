"""Turn measured tokens per second into a cost per million output tokens.

Every input is an assumption the reader should replace with their own; the defaults are printed beside
each result so nothing is hidden.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CostAssumptions:
    machine_price_usd: float = 5000.0  # purchase price of the machine
    years_of_life: float = 3.0  # straight-line write-off period
    power_draw_watts: float = 90.0  # whole-machine draw while serving
    power_price_usd_per_kwh: float = 0.30
    utilisation: float = 1.0  # share of busy hours actually spent generating

    def to_dict(self) -> dict:
        return asdict(self)


def hourly_cost_usd(a: CostAssumptions, busy_hours_per_day: float) -> float:
    """Cost of one busy hour: the machine's write-off spread over busy hours, plus power."""
    if busy_hours_per_day <= 0 or busy_hours_per_day > 24:
        raise ValueError("busy_hours_per_day must be in (0, 24]")
    busy_hours_total = a.years_of_life * 365.0 * busy_hours_per_day
    capital = a.machine_price_usd / busy_hours_total
    power = a.power_draw_watts / 1000.0 * a.power_price_usd_per_kwh
    return capital + power


def cost_per_million_tokens(
    tokens_per_second: float, busy_hours_per_day: float, a: CostAssumptions = CostAssumptions()
) -> float:
    if tokens_per_second <= 0:
        raise ValueError("tokens_per_second must be positive")
    tokens_per_hour = tokens_per_second * 3600.0 * a.utilisation
    return hourly_cost_usd(a, busy_hours_per_day) / tokens_per_hour * 1_000_000


def break_even_busy_hours(
    tokens_per_second: float, hosted_usd_per_million: float, a: CostAssumptions = CostAssumptions()
) -> float | None:
    """Busy hours per day at which local cost per million equals a hosted price, or None if never."""
    tokens_per_hour = tokens_per_second * 3600.0 * a.utilisation
    power_per_million = (a.power_draw_watts / 1000.0 * a.power_price_usd_per_kwh) / tokens_per_hour * 1e6
    margin = hosted_usd_per_million - power_per_million
    if margin <= 0:
        return None
    # capital per million = price / (years*365*h) / tokens_per_hour * 1e6 ; solve capital = margin for h
    h = a.machine_price_usd / (a.years_of_life * 365.0 * tokens_per_hour) * 1e6 / margin
    return h if h <= 24 else None
