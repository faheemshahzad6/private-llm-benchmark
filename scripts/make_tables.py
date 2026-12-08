"""Build the README tables from results/*.json, so the README cannot drift from the results."""

from __future__ import annotations

import argparse
from pathlib import Path

from plbench.config import QUALITY_CONFIGS
from plbench.io import RESULTS, ROOT, read_json
from plbench.report import fmt, markdown_table, replace_between, speed_row
from plbench.stats import mcnemar_exact


def speed_table(results: Path) -> str:
    rows = []
    for path in sorted(results.glob("bench_*.json")):
        r = speed_row(read_json(path))
        rows.append([
            r["model"], r["server"], r["quant"], fmt(r["weights_gb"], 2), fmt(r["loaded_gib"], 2),
            fmt(r["peak_gib"], 2), fmt(r["ttft_c1"], 3), fmt(r["decode_c1"]), fmt(r["agg"][4]),
            fmt(r["agg"][8]), fmt(r["ttft_c8"], 3), fmt(r["long_ttft"], 2),
            f"{r['max_round_gap']:.0%}",
        ])
    header = ["Model", "Server", "Weights", "Size on disk (GB)", "Memory loaded (GiB)",
              "Memory peak (GiB)", "Time to first token, 1 user (s)", "Tokens/s, 1 user",
              "Total tokens/s, 4 users", "Total tokens/s, 8 users", "Time to first token, 8 users (s)",
              "Time to first token, long prompt (s)", "Largest spread between rounds"]
    return markdown_table(header, rows)


def variations_table(results: Path) -> str:
    rows = []
    for path in sorted((results / "variations").glob("*/bench_*.json")):
        v = read_json(path)
        r = speed_row(v)
        main = results / path.name
        base = speed_row(read_json(main)) if main.exists() else None
        for label, row in (("main run, default settings", base), (v.get("note") or path.parent.name, r)):
            if row is None:
                continue
            rows.append([
                f"{row['model']} {row['quant']} on {row['server']}", label, fmt(row["loaded_gib"], 2),
                fmt(row["peak_gib"], 2), fmt(row["decode_c1"]), fmt(row["agg"][8]),
                fmt(row["ttft_c8"], 3),
            ])
    header = ["Configuration", "Run", "Memory loaded (GiB)", "Memory peak (GiB)", "Tokens/s, 1 user",
              "Total tokens/s, 8 users", "Time to first token, 8 users (s)"]
    return markdown_table(header, rows) if rows else "No variation runs."


def p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def quality_table(results: Path) -> tuple[str, str]:
    rows, res = [], {}
    for path in sorted(results.glob("quality_*.json")):
        q = read_json(path)
        res[q["config"]["name"]] = q
        bands = q["by_band"]
        rows.append([
            q["config"]["model"].split("/")[-1], q["config"]["server"], q["config"]["quant"],
            f"{q['correct']} of {q['n']}", f"{q['accuracy']:.1%}",
            f"{q['ci95'][0]:.1%} to {q['ci95'][1]:.1%}",
            *(f"{bands[b]['correct']}/{bands[b]['n']}" for b in ("add-sub", "multiply", "mixed", "nested")),
        ])
    header = ["Model", "Server", "Weights", "Correct", "Accuracy", "95% interval",
              "Add and subtract", "Multiply", "Mixed", "Brackets"]
    pairs = []
    for low, high in ((QUALITY_CONFIGS[0], QUALITY_CONFIGS[1]), (QUALITY_CONFIGS[2], QUALITY_CONFIGS[3])):
        if low in res and high in res:
            a = {r["id"]: r["correct"] for r in res[low]["rows"]}
            b = {r["id"]: r["correct"] for r in res[high]["rows"]}
            only_high = sum(1 for k in a if b[k] and not a[k])
            only_low = sum(1 for k in a if a[k] and not b[k])
            pairs.append(
                f"- {res[low]['config']['server']}: {res[high]['config']['quant']} got {only_high} items "
                f"right that {res[low]['config']['quant']} got wrong, and {only_low} the other way "
                f"round (exact McNemar test {p_text(mcnemar_exact(only_high, only_low))})."
            )
    return markdown_table(header, rows), "\n".join(pairs)


def cost_table(results: Path) -> str:
    c = read_json(results / "cost.json")
    rows = []
    for r in c["rows"]:
        users = "1 user" if r["concurrency"] == 1 else f"{r['concurrency']} users"
        rows.append([r["name"], users, fmt(r["tokens_per_second"]),
                     f"{r['power_watts']:.0f} ({r['power_source']})",
                     *(f"{r['usd_per_million'][str(h)]:.2f}" for h in c["busy_hours_per_day"])])
    header = ["Configuration", "Load", "Total tokens/s", "Power, W",
              *(f"USD per million tokens at {h} busy hours/day" for h in c["busy_hours_per_day"])]
    a = c["assumptions"]
    assumptions = (
        f"Assumptions: machine price {a['machine_price_usd']:,.0f} USD written off over "
        f"{a['years_of_life']:g} years, electricity {a['power_price_usd_per_kwh']:.2f} USD per kWh, "
        f"power is the measured mean draw of the whole machine during that configuration's timed runs "
        f"(or {a['power_draw_watts']:.0f} W when not measured), and every busy hour is spent generating."
    )
    return markdown_table(header, rows) + "\n\n" + assumptions


def headline(results: Path) -> str:
    """Measured headline lines, built from the same result files as the tables."""
    speed = {p.stem[6:]: speed_row(read_json(p)) for p in sorted(results.glob("bench_*.json"))}
    qual = {p.stem[8:]: read_json(p) for p in sorted(results.glob("quality_*.json"))}
    cost = {(r["name"], r["concurrency"]): r for r in read_json(results / "cost.json")["rows"]}
    lines = ["Headline, measured on this laptop:", ""]
    for r in speed.values():
        lines.append(
            f"- {r['model']} {r['quant']} on {r['server']}: first token in {fmt(r['ttft_c1'], 2)} s and "
            f"{fmt(r['decode_c1'])} tokens/s for one user, {fmt(r['agg'][8])} tokens/s in total for "
            f"8 users, {fmt(r['peak_gib'], 1)} GiB peak memory"
            + (" (most of it the server's default in-memory prompt cache, see below)."
               if r["server"] == "llama-server" and r["peak_gib"] > 2 * r["loaded_gib"] else ".")
        )
    pairs = [(QUALITY_CONFIGS[0], QUALITY_CONFIGS[1]), (QUALITY_CONFIGS[2], QUALITY_CONFIGS[3])]
    for low, high in pairs:
        if low in qual and high in qual and low in speed and high in speed:
            ql, qh, sl, sh = qual[low], qual[high], speed[low], speed[high]
            lines.append(
                f"- Qwen3-1.7B on {sl['server']}, {sl['quant']} against {sh['quant']}: "
                f"{ql['accuracy']:.1%} against {qh['accuracy']:.1%} exact answers on {ql['n']} items, "
                f"{fmt(sl['decode_c1'])} against {fmt(sh['decode_c1'])} tokens/s for one user, "
                f"{fmt(sl['peak_gib'], 2)} against {fmt(sh['peak_gib'], 2)} GiB peak memory."
            )
    best = max(speed.values(), key=lambda r: r["agg"][8])
    c = cost.get((best["name"], 8))
    if c:
        u = c["usd_per_million"]
        lines.append(
            f"- Cheapest measured output: {best['model']} {best['quant']} on {best['server']} with 8 users "
            f"costs {float(u['2']):.2f}, {float(u['8']):.2f} and {float(u['24']):.2f} USD per million "
            f"output tokens at 2, 8 and 24 busy hours a day, under the assumptions below the cost table; "
            f"check its row in the quality table before choosing it."
        )
    return "\n".join(lines)


def run_conditions(results: Path) -> str:
    idle = read_json(results / "idle_check.json")
    last = [a for a in idle["attempts"] if a.get("calibrated")][-1]
    a, b = last["calibration_decode_tps"]
    state = "quiet" if idle["idle"] else "still shared with other jobs"
    return (f"Machine state at the timed runs: {state}. Check made {len(idle['attempts'])} time(s); "
            f"before timing the GPU was {last['gpu_utilisation_percent']:.0f}% busy, "
            f"{len(last['heavy_processes'])} other model or training process(es) were "
            f"above 30% CPU, and two calibration runs measured {a:.1f} and {b:.1f} tokens/s "
            f"({last['spread']:.1%} apart). GPU utilisation read just before each configuration's "
            f"server started (this can include the tail of the previous configuration): "
            f"{gpu_before(results)}.")


def gpu_before(results: Path) -> str:
    parts = []
    for path in sorted(results.glob("bench_*.json")):
        b = read_json(path)
        g = b.get("gpu_busy_before_start_percent")
        parts.append(f"{b['config']['name']} {g:.0f}%" if g is not None else f"{b['config']['name']} n/a")
    return ", ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="print tables from results/smoke instead")
    args = ap.parse_args()
    results = RESULTS / "smoke" if args.smoke else RESULTS
    q_table, q_pairs = quality_table(results)
    blocks = {
        "headline": headline(results),
        "speed-table": speed_table(results),
        "quality-table": q_table + "\n\n" + q_pairs,
        "cost-table": cost_table(results),
        "variations-table": variations_table(results),
        "run-conditions": run_conditions(results) if (results / "idle_check.json").exists() else "",
    }
    if args.smoke:
        for k, v in blocks.items():
            print(f"## {k}\n{v}\n")
        return
    readme = ROOT / "README.md"
    text = readme.read_text()
    for marker, body in blocks.items():
        text = replace_between(text, marker, body)
    readme.write_text(text)
    print("README tables updated")


if __name__ == "__main__":
    main()
