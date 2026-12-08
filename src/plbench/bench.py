"""Run a workload against an endpoint at a given concurrency and summarise it."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from .client import RequestResult, stream_chat
from .prompts import with_nonce
from .stats import summarize


def run_level(
    base_url: str,
    model: str,
    prompts: list[str],
    concurrency: int,
    max_tokens: int,
    extra_body: dict | None = None,
) -> dict:
    """Send every prompt with at most `concurrency` requests in flight; time the whole level."""
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    with httpx.Client(limits=limits) as client:
        def one(prompt: str) -> RequestResult:
            return stream_chat(client, base_url, model, with_nonce(prompt), max_tokens, extra_body)

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(one, prompts))
        wall = time.perf_counter() - t0
    return summarize_level(results, wall, concurrency)


def summarize_level(results: list[RequestResult], wall_s: float, concurrency: int) -> dict:
    ok = [r for r in results if r.ok]
    out_tokens = sum(r.output_tokens for r in ok)
    ttfts = [r.ttft_s for r in ok if r.ttft_s is not None]
    decode = [r.decode_tps for r in ok if r.decode_tps is not None]
    totals = [r.total_s for r in ok]
    return {
        "concurrency": concurrency,
        "requests": len(results),
        "failed": len(results) - len(ok),
        "wall_s": wall_s,
        "output_tokens": out_tokens,
        "aggregate_output_tps": out_tokens / wall_s if wall_s > 0 else 0.0,
        "ttft_s": summarize(ttfts) if ttfts else None,
        "decode_tps_per_request": summarize(decode) if decode else None,
        "latency_s": summarize(totals) if totals else None,
        "token_sources": sorted({r.token_source for r in ok}),
        "connect_retries": sum(r.connect_retries for r in results),
        "prompt_tokens": summarize([r.prompt_tokens for r in ok if r.prompt_tokens])
        if any(r.prompt_tokens for r in ok) else None,
        "errors": [r.error for r in results if not r.ok][:3],
        "sample_output": ok[0].text[:200] if ok else "",
    }
