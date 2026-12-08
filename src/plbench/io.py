"""Paths and JSON helpers shared by the scripts."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Local folders are written relative to the repository or the home folder, so results name no user.
    text = json.dumps(obj, indent=2).replace(str(ROOT), ".").replace(str(Path.home()), "~")
    path.write_text(text + "\n")


def read_json(path: Path):
    return json.loads(path.read_text())


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def machine_info() -> dict:
    def sysctl(key: str) -> str:
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""

    mem = sysctl("hw.memsize")
    return {
        "chip": sysctl("machdep.cpu.brand_string"),
        "memory_gib": round(int(mem) / 1024**3) if mem.isdigit() else None,
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
    }


def package_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for pkg in ["mlx", "mlx-lm", "httpx"]:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    try:
        v = subprocess.run(["llama-server", "--version"], capture_output=True, text=True)
        out["llama.cpp"] = (v.stdout + v.stderr).strip().splitlines()[0]
    except (OSError, IndexError):
        out["llama.cpp"] = None
    return out
