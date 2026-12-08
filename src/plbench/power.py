"""Whole-machine power draw on a MacBook, read from the battery controller without root.

The controller adds one milliwatt sample per second to an accumulator and publishes it about once a
minute, so the mean over a window is the change in the accumulator divided by the change in its count.
"""

from __future__ import annotations

import re
import subprocess
import time

_FIELDS = {
    "load": re.compile(r'"AccumulatedSystemLoad"=(\d+)'),
    "count": re.compile(r'"SystemLoadAccumulatorCount"=(\d+)'),
}


def read_accumulator() -> tuple[int, int] | None:
    """(accumulated milliwatt samples, sample count), or None when the telemetry is not available."""
    try:
        out = subprocess.run(
            ["ioreg", "-rn", "AppleSmartBattery"], capture_output=True, text=True, timeout=5
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    vals = {k: rx.search(out) for k, rx in _FIELDS.items()}
    if not all(vals.values()):
        return None
    return int(vals["load"].group(1)), int(vals["count"].group(1))


def mean_watts(start: tuple[int, int], end: tuple[int, int]) -> float | None:
    d_load, d_count = end[0] - start[0], end[1] - start[1]
    if d_count <= 0:
        return None
    return d_load / d_count / 1000.0


class PowerWindow:
    """Mean whole-system power over a block; includes every other process running on the machine."""

    def __enter__(self) -> PowerWindow:
        self.start = read_accumulator()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.end = read_accumulator()
        self.wall_s = time.perf_counter() - self.t0

    def result(self) -> dict | None:
        if not self.start or not self.end:
            return None
        w = mean_watts(self.start, self.end)
        if w is None:
            return None
        return {"mean_watts": round(w, 1), "samples": self.end[1] - self.start[1],
                "window_s": round(self.wall_s, 1)}


def idle_power(seconds: float = 130.0) -> dict | None:
    """Mean whole-system power while this benchmark does nothing (other jobs may still run)."""
    with PowerWindow() as pw:
        time.sleep(seconds)
    return pw.result()


_GPU = re.compile(r'"Device Utilization %"=(\d+)')


def gpu_utilisation_percent(samples: int = 10, interval_s: float = 0.5) -> float | None:
    """Mean whole-GPU utilisation over a few seconds, as reported by the GPU driver."""
    vals = []
    for _ in range(samples):
        try:
            out = subprocess.run(["ioreg", "-r", "-c", "IOAccelerator", "-d", "1"], capture_output=True,
                                 text=True, timeout=5, check=False).stdout
        except (OSError, subprocess.TimeoutExpired):
            return None
        m = _GPU.search(out)
        if m:
            vals.append(int(m.group(1)))
        time.sleep(interval_s)
    return sum(vals) / len(vals) if vals else None
