"""Start and stop local OpenAI-compatible servers (mlx_lm.server and llama.cpp's llama-server)."""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from .config import ServeConfig


def free_port() -> int:
    # Bind port 0 so we never answer from another job's server on a well-known port.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def resolve_model_path(cfg: ServeConfig) -> str:
    from huggingface_hub import snapshot_download

    from .config import MODELS

    if cfg.local:
        path = MODELS / cfg.local
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run scripts/convert_models.py first")
        return str(path)
    return snapshot_download(cfg.repo)


def build_command(cfg: ServeConfig, model_path: str, port: int) -> list[str]:
    if cfg.server == "mlx_lm.server":
        return [
            sys.executable, "-m", "mlx_lm.server",
            "--model", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--chat-template-args", '{"enable_thinking": false}',
            "--log-level", "WARNING",
        ]
    if cfg.server == "llama-server":
        binary = shutil.which("llama-server")
        if binary is None:
            raise RuntimeError("llama-server not found; install llama.cpp (brew install llama.cpp)")
        return [
            binary,
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "-ngl", "999",
            "-c", "16384",
            "-np", "8",
            "--kv-unified",
            # Read weights into memory instead of mapping the file, so the footprint counter sees them
            # the same way it sees MLX's weights.
            "--load-mode", "none",
            "--reasoning-budget", "0",
            "--chat-template-kwargs", '{"enable_thinking": false}',
        ]
    raise ValueError(f"unknown server {cfg.server}")


def weights_bytes(path: str) -> int:
    p = Path(path)
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and f.suffix == ".safetensors")


@dataclass
class RunningServer:
    proc: subprocess.Popen
    base_url: str
    command: list[str]
    log_path: Path
    weights_bytes: int

    @property
    def pid(self) -> int:
        return self.proc.pid

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def start_server(cfg: ServeConfig, log_dir: Path, ready_timeout_s: float = 600.0) -> RunningServer:
    model_path = resolve_model_path(cfg)
    port = free_port()
    cmd = build_command(cfg, model_path, port)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{cfg.name}.log"
    with open(log_path, "w") as log:  # the child keeps its own copy of the file descriptor
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
    base_url = f"http://127.0.0.1:{port}"
    server = RunningServer(proc, base_url, cmd, log_path, weights_bytes(model_path))
    deadline = time.time() + ready_timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early, see {log_path}")
        try:
            r = httpx.get(f"{base_url}/v1/models", timeout=2.0)
            if r.status_code == 200:
                return server
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    server.stop()
    raise TimeoutError(f"server not ready after {ready_timeout_s} s, see {log_path}")


def request_model_name(cfg: ServeConfig) -> str:
    # mlx_lm.server loads whatever the request names unless it is "default_model".
    return "default_model" if cfg.server == "mlx_lm.server" else cfg.name
