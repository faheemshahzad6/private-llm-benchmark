"""Run the 200-item arithmetic task against each quantisation of the same model."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from plbench.client import chat_once
from plbench.config import CHAT_EXTRA, QUALITY_CONFIGS, QUALITY_REFERENCE_CONFIGS, by_name
from plbench.io import DATA, LOGS, RESULTS, now_iso, read_json, write_json
from plbench.quality import Item, is_correct, parse_answer
from plbench.servers import request_model_name, start_server
from plbench.stats import wilson_interval


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    raw = read_json(DATA / "arith_items.json")["items"]
    items = [Item(**r) for r in raw]
    limit = 8 if args.smoke and args.limit is None else args.limit
    if limit:
        items = items[:limit]
    out_dir = RESULTS / "smoke" if args.smoke else RESULTS
    for name in args.only or [*QUALITY_CONFIGS, *QUALITY_REFERENCE_CONFIGS]:
        cfg = by_name(name)
        t0 = time.perf_counter()
        server = start_server(cfg, LOGS)
        try:
            limits = httpx.Limits(max_connections=args.concurrency)
            with httpx.Client(limits=limits) as c:
                url, model = server.base_url, request_model_name(cfg)

                def one(it: Item, url: str = url, model: str = model) -> dict:
                    reply = chat_once(c, url, model, it.prompt, args.max_tokens, CHAT_EXTRA)
                    return {"id": it.id, "band": it.band, "answer": it.answer, "reply": reply,
                            "parsed": parse_answer(reply), "correct": is_correct(it, reply)}

                with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                    rows = list(pool.map(one, items))
        finally:
            server.stop()
        correct = sum(r["correct"] for r in rows)
        lo, hi = wilson_interval(correct, len(rows))
        bands = {}
        for r in rows:
            b = bands.setdefault(r["band"], [0, 0])
            b[0] += r["correct"]
            b[1] += 1
        res = {
            "config": cfg.__dict__, "started": now_iso(), "max_tokens": args.max_tokens,
            "concurrency": args.concurrency, "n": len(rows), "correct": correct,
            "accuracy": correct / len(rows), "ci95": [lo, hi],
            "by_band": {k: {"correct": v[0], "n": v[1]} for k, v in bands.items()},
            "stage_wall_s": time.perf_counter() - t0, "rows": rows,
        }
        write_json(out_dir / f"quality_{name}.json", res)
        print(f"{name}: {correct}/{len(rows)} correct ({res['accuracy']:.1%}), "
              f"{res['stage_wall_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
