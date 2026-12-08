"""Pure helpers that turn result files into rows for the README tables."""

from __future__ import annotations

from statistics import median


def level(bench: dict, rnd: int, concurrency: int) -> dict:
    for lv in bench["rounds"][rnd]["levels"]:
        if lv["concurrency"] == concurrency:
            return lv
    raise KeyError(concurrency)


def across_rounds(bench: dict, concurrency: int, getter) -> tuple[float, float]:
    """(median over rounds, largest relative gap between rounds) for one measured value."""
    vals = [getter(level(bench, r, concurrency)) for r in range(len(bench["rounds"]))]
    m = median(vals)
    gap = (max(vals) - min(vals)) / max(vals) if max(vals) > 0 else 0.0
    return m, gap


def long_prompt(bench: dict, getter) -> float:
    return median(getter(r["long_prompt"]) for r in bench["rounds"])


def speed_row(bench: dict) -> dict:
    agg = {c: across_rounds(bench, c, lambda lv: lv["aggregate_output_tps"]) for c in (1, 4, 8)}
    return {
        "name": bench["config"]["name"],
        "model": bench["config"]["model"].split("/")[-1],
        "server": bench["config"]["server"],
        "quant": bench["config"]["quant"],
        "weights_gb": bench["weights_gb"],
        "loaded_gib": bench["loaded_footprint_gib"],
        "peak_gib": bench["memory"]["peak_footprint_gib"],
        "peak_rss_gib": bench["memory"]["peak_rss_gib"],
        "ttft_c1": across_rounds(bench, 1, lambda lv: lv["ttft_s"]["median"])[0],
        "ttft_c8": across_rounds(bench, 8, lambda lv: lv["ttft_s"]["median"])[0],
        "decode_c1": across_rounds(bench, 1, lambda lv: lv["decode_tps_per_request"]["median"])[0],
        "decode_c8": across_rounds(bench, 8, lambda lv: lv["decode_tps_per_request"]["median"])[0],
        "agg": {c: v[0] for c, v in agg.items()},
        "max_round_gap": max(v[1] for v in agg.values()),
        "long_ttft": long_prompt(bench, lambda lv: lv["ttft_s"]["median"]),
        "long_prompt_tokens": long_prompt(
            bench, lambda lv: (lv.get("prompt_tokens") or {}).get("median") or 0
        ),
        "power": bench.get("power_during_timed_runs"),
        "failed": sum(lv["failed"] for r in bench["rounds"] for lv in r["levels"]),
    }


def fmt(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "n/a"
    return f"{x:,.{digits}f}"


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def replace_between(text: str, marker: str, body: str) -> str:
    """Replace the block between <!-- marker:start --> and <!-- marker:end --> in a README."""
    start, end = f"<!-- {marker}:start -->", f"<!-- {marker}:end -->"
    i, j = text.index(start) + len(start), text.index(end)
    return text[:i] + "\n" + body.strip() + "\n" + text[j:]
