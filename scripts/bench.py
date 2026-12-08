"""Serve each model, run the speed workloads at concurrency 1, 4 and 8, record memory and power."""

from __future__ import annotations

import argparse
import os
import time

import httpx

from plbench.bench import run_level
from plbench.client import stream_chat
from plbench.config import CHAT_EXTRA, CONFIGS, by_name
from plbench.io import (
    DATA,
    LOGS,
    RESULTS,
    machine_info,
    now_iso,
    package_versions,
    read_json,
    write_json,
)
from plbench.memory import MemorySampler, footprint_bytes
from plbench.power import PowerWindow, gpu_utilisation_percent
from plbench.prompts import with_nonce
from plbench.servers import request_model_name, start_server

LEVELS = [1, 4, 8]


def requests_for(concurrency: int, smoke: bool) -> int:
    if smoke:
        return concurrency
    return 8 if concurrency == 1 else 16


def bench_config(cfg, prompts: dict, rounds: int, max_tokens: int, long_tokens: int, smoke: bool):
    t_start = time.perf_counter()
    gpu_before = gpu_utilisation_percent()  # other jobs' GPU use, measured before our server starts
    server = start_server(cfg, LOGS)
    model = request_model_name(cfg)
    try:
        with MemorySampler(server.pid) as mem:
            with httpx.Client() as c:
                t0 = time.perf_counter()
                for p in prompts["chat"][:2]:  # warm-up: loads weights and compiles kernels
                    r = stream_chat(c, server.base_url, model, with_nonce(p), 32, CHAT_EXTRA)
                    if not r.ok:
                        raise RuntimeError(f"warm-up failed: {r.error}")
                warmup_s = time.perf_counter() - t0
            fp = footprint_bytes(server.pid)
            loaded_gib = round(fp[0] / 1024**3, 3) if fp else None
            rounds_out = []
            with PowerWindow() as power:
                for rnd in range(rounds):
                    levels = []
                    for conc in LEVELS:
                        n = requests_for(conc, smoke)
                        lv = run_level(server.base_url, model, prompts["chat"][:n], conc,
                                       max_tokens, CHAT_EXTRA)
                        levels.append(lv)
                        print(f"  {cfg.name} round {rnd} c={conc}: "
                              f"{lv['aggregate_output_tps']:.1f} tok/s aggregate, "
                              f"ttft median {lv['ttft_s']['median']:.3f} s", flush=True)
                    n_long = 1 if smoke else len(prompts["long"])
                    lng = run_level(server.base_url, model, prompts["long"][:n_long], 1,
                                    long_tokens, CHAT_EXTRA)
                    print(f"  {cfg.name} round {rnd} long: ttft median "
                          f"{lng['ttft_s']['median']:.3f} s", flush=True)
                    rounds_out.append({"levels": levels, "long_prompt": lng})
        return {
            "config": cfg.__dict__,
            "command": [server.command[0].split("/")[-1], *server.command[1:]],
            "started": now_iso(),
            "gpu_busy_before_start_percent": gpu_before,
            "weights_gb": round(server.weights_bytes / 1e9, 3),
            "warmup_s": warmup_s,
            "loaded_footprint_gib": loaded_gib,
            "memory": mem.result(),
            "power_during_timed_runs": power.result(),
            "max_tokens": max_tokens,
            "long_prompt_max_tokens": long_tokens,
            "rounds": rounds_out,
            "stage_wall_s": time.perf_counter() - t_start,
        }
    finally:
        server.stop()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="config names to run (default: all)")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--long-max-tokens", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="tiny run that proves the pipeline")
    ap.add_argument("--out-dir", default=None, help="write results here instead of results/")
    ap.add_argument("--note", default=None, help="free-text description stored with a variation run")
    args = ap.parse_args()
    prompts = read_json(DATA / "prompts.json")
    cfgs = [by_name(n) for n in args.only] if args.only else CONFIGS
    out_dir = RESULTS / "smoke" if args.smoke else RESULTS
    if args.out_dir:
        out_dir = RESULTS / args.out_dir
    rounds = 1 if args.smoke else args.rounds
    max_tokens = 32 if args.smoke else args.max_tokens
    for cfg in cfgs:
        print(f"benchmarking {cfg.name}", flush=True)
        res = bench_config(cfg, prompts, rounds, max_tokens, args.long_max_tokens, args.smoke)
        res["machine"] = machine_info()
        res["versions"] = package_versions()
        res["note"] = args.note
        res["llama_env"] = {k: v for k, v in os.environ.items() if k.startswith("LLAMA_ARG_")}
        write_json(out_dir / f"bench_{cfg.name}.json", res)
        print(f"  done in {res['stage_wall_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
