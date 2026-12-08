"""Wait until the machine is quiet enough to time: no heavy foreign processes, and two short
calibration runs that agree within 5%. Gives up after --max-wait-min and records that it did."""

from __future__ import annotations

import argparse
import contextlib
import os
import time

import psutil

from plbench.bench import run_level
from plbench.config import CHAT_EXTRA, by_name
from plbench.io import DATA, LOGS, RESULTS, now_iso, read_json, write_json
from plbench.servers import request_model_name, start_server

CALIBRATION_CONFIG = "qwen3-1.7b-mlx-4bit"
HEAVY_CPU_PERCENT = 30.0
HEAVY_NAMES = ("python", "llama", "mlx", "ollama", "torch")


def heavy_processes() -> list[dict]:
    """Foreign processes that look like model or training jobs and use real CPU right now."""
    me = {os.getpid(), *(p.pid for p in psutil.Process().children(recursive=True))}
    procs = list(psutil.process_iter(["pid", "name", "cmdline"]))
    for p in procs:
        with contextlib.suppress(psutil.Error):
            p.cpu_percent(None)
    time.sleep(2.0)
    heavy = []
    for p in procs:
        try:
            if p.pid in me:
                continue
            cpu = p.cpu_percent(None)
            cmd = " ".join(p.info["cmdline"] or [])[:160]
            if cpu >= HEAVY_CPU_PERCENT and any(k in cmd.lower() for k in HEAVY_NAMES):
                heavy.append({"pid": p.pid, "cpu_percent": round(cpu, 1), "cmd": cmd})
        except psutil.Error:
            pass
    return heavy


def calibrate(base_url: str, model: str, prompts: list[str]) -> float:
    lv = run_level(base_url, model, prompts[:4], 1, 128, CHAT_EXTRA)
    return lv["decode_tps_per_request"]["median"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-wait-min", type=float, default=60.0)
    ap.add_argument("--retry-every-min", type=float, default=3.0)
    args = ap.parse_args()
    prompts = read_json(DATA / "prompts.json")["chat"]
    cfg = by_name(CALIBRATION_CONFIG)
    deadline = time.time() + args.max_wait_min * 60
    attempts = []
    idle = False
    while True:
        heavy = heavy_processes()
        server = start_server(cfg, LOGS)
        try:
            calibrate(server.base_url, request_model_name(cfg), prompts)  # warm-up
            a = calibrate(server.base_url, request_model_name(cfg), prompts)
            b = calibrate(server.base_url, request_model_name(cfg), prompts)
        finally:
            server.stop()
        spread = abs(a - b) / max(a, b)
        load1, load5, _ = os.getloadavg()
        attempt = {"at": now_iso(), "heavy_processes": heavy, "calibration_decode_tps": [a, b],
                   "spread": spread, "loadavg_1m": load1, "loadavg_5m": load5}
        attempts.append(attempt)
        print(f"{attempt['at']}: {len(heavy)} heavy processes, calibration {a:.1f} / {b:.1f} tok/s "
              f"(spread {spread:.1%}), load {load1:.1f}", flush=True)
        if not heavy and spread <= 0.05:
            idle = True
            break
        if time.time() + args.retry_every_min * 60 > deadline:
            break
        time.sleep(args.retry_every_min * 60)
    write_json(RESULTS / "idle_check.json", {
        "calibration_config": CALIBRATION_CONFIG, "idle": idle,
        "rule": "no foreign model/training process above 30% CPU, two calibration runs within 5%",
        "attempts": attempts,
    })
    print("machine idle" if idle else "machine still busy; timing anyway and recording that", flush=True)


if __name__ == "__main__":
    main()
