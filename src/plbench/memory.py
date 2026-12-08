"""Memory of a server process on macOS.

Resident set size (RSS) misses most of the GPU buffers that Apple-silicon servers allocate, so we also
read the kernel's physical footprint, the figure Activity Monitor shows as "Memory", which includes them.
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import sys
import threading
import time

import psutil

RUSAGE_INFO_V4 = 4
# Index of fields in rusage_info_v4 after the 16-byte uuid (see <sys/resource.h>).
_PHYS_FOOTPRINT = 7
_LIFETIME_MAX_PHYS_FOOTPRINT = 28
_V4_FIELDS = 35


class _RusageV4(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("vals", ctypes.c_uint64 * _V4_FIELDS)]


_libc = ctypes.CDLL(ctypes.util.find_library("c")) if sys.platform == "darwin" else None


def footprint_bytes(pid: int) -> tuple[int, int] | None:
    """(current, lifetime peak) physical footprint in bytes, or None off macOS or on error."""
    if _libc is None:
        return None
    buf = _RusageV4()
    if _libc.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(RUSAGE_INFO_V4), ctypes.byref(buf)) != 0:
        return None
    return int(buf.vals[_PHYS_FOOTPRINT]), int(buf.vals[_LIFETIME_MAX_PHYS_FOOTPRINT])


def process_tree_rss(pid: int) -> int:
    try:
        proc = psutil.Process(pid)
        procs = [proc, *proc.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0
    total = 0
    for p in procs:
        with contextlib.suppress(psutil.NoSuchProcess):
            total += p.memory_info().rss
    return total


class MemorySampler:
    """Polls RSS and footprint of one process in a background thread and keeps the maxima."""

    def __init__(self, pid: int, interval_s: float = 0.25):
        self.pid = pid
        self.interval_s = interval_s
        self.max_rss = 0
        self.max_footprint = 0
        self.kernel_peak_footprint = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        self.max_rss = max(self.max_rss, process_tree_rss(self.pid))
        fp = footprint_bytes(self.pid)
        if fp:
            self.max_footprint = max(self.max_footprint, fp[0])
            self.kernel_peak_footprint = max(self.kernel_peak_footprint, fp[1])

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            time.sleep(self.interval_s)

    def __enter__(self) -> MemorySampler:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()

    def result(self) -> dict:
        gib = 1024**3
        return {
            "peak_rss_gib": round(self.max_rss / gib, 3),
            "peak_footprint_gib": round(self.max_footprint / gib, 3),
            "kernel_lifetime_peak_footprint_gib": round(self.kernel_peak_footprint / gib, 3),
        }
