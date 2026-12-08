"""Cost per million output tokens for every benchmarked configuration, at 2, 8 and 24 busy hours."""

from __future__ import annotations

import argparse
from dataclasses import replace

from plbench.cost import CostAssumptions, cost_per_million_tokens
from plbench.io import RESULTS, now_iso, read_json, write_json
from plbench.report import speed_row

BUSY_HOURS = [2, 8, 24]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine-price", type=float, default=CostAssumptions.machine_price_usd)
    ap.add_argument("--years", type=float, default=CostAssumptions.years_of_life)
    ap.add_argument("--power-price", type=float, default=CostAssumptions.power_price_usd_per_kwh)
    ap.add_argument("--fallback-watts", type=float, default=CostAssumptions.power_draw_watts)
    ap.add_argument("--smoke", action="store_true", help="read and write results/smoke")
    args = ap.parse_args()
    results = RESULTS / "smoke" if args.smoke else RESULTS
    base = CostAssumptions(machine_price_usd=args.machine_price, years_of_life=args.years,
                           power_price_usd_per_kwh=args.power_price,
                           power_draw_watts=args.fallback_watts)
    rows = []
    for path in sorted(results.glob("bench_*.json")):
        row = speed_row(read_json(path))
        power = row["power"]
        watts = power["mean_watts"] if power else base.power_draw_watts
        a = replace(base, power_draw_watts=watts)
        for conc in (1, 8):
            tps = row["agg"][conc]
            rows.append({
                "name": row["name"], "concurrency": conc, "tokens_per_second": tps,
                "power_watts": watts, "power_source": "measured" if power else "assumed",
                "usd_per_million": {str(h): cost_per_million_tokens(tps, h, a) for h in BUSY_HOURS},
            })
    write_json(results / "cost.json", {
        "computed": now_iso(), "assumptions": base.to_dict(), "busy_hours_per_day": BUSY_HOURS,
        "note": "power_draw_watts is replaced per row by the measured whole-machine mean when available",
        "rows": rows,
    })
    print(f"wrote {len(rows)} cost rows")


if __name__ == "__main__":
    main()
