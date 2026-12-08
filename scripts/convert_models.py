"""Build every local quantisation of Qwen3-1.7B from the original Hugging Face weights.

MLX: 4-bit and 8-bit affine (group size 64) with mlx_lm.convert.
GGUF: F16 with llama.cpp's convert_hf_to_gguf.py, then Q8_0 and Q4_K_M with llama-quantize.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

from huggingface_hub import snapshot_download

from plbench.config import BASE_REPO_1_7B, LLAMA_CPP_COMMIT, MODELS
from plbench.io import RESULTS, ROOT, write_json

LLAMA_SRC = ROOT / ".cache" / "llama.cpp"


def run(cmd: list[str], env: dict | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def ensure_llama_src() -> None:
    if (LLAMA_SRC / "convert_hf_to_gguf.py").exists():
        return
    LLAMA_SRC.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "clone", "--filter=blob:none", "--no-checkout",
         "https://github.com/ggml-org/llama.cpp.git", str(LLAMA_SRC)])
    run(["git", "-C", str(LLAMA_SRC), "sparse-checkout", "set", "gguf-py", "conversion"])
    run(["git", "-C", str(LLAMA_SRC), "checkout", LLAMA_CPP_COMMIT])


def main() -> None:
    timings = {}
    src = snapshot_download(BASE_REPO_1_7B)
    MODELS.mkdir(parents=True, exist_ok=True)
    for bits in (4, 8):
        out = MODELS / f"qwen3-1.7b-mlx-{bits}bit"
        if not out.exists():
            t = time.perf_counter()
            run([sys.executable, "-m", "mlx_lm.convert", "--hf-path", src, "--mlx-path", str(out),
                 "-q", "--q-bits", str(bits), "--q-group-size", "64"])
            timings[out.name] = time.perf_counter() - t
    ensure_llama_src()
    f16 = MODELS / "qwen3-1.7b-f16.gguf"
    if not f16.exists():
        t = time.perf_counter()
        env = {**os.environ, "PYTHONPATH": str(LLAMA_SRC / "gguf-py")}
        run([sys.executable, str(LLAMA_SRC / "convert_hf_to_gguf.py"), src,
             "--outtype", "f16", "--outfile", str(f16)], env=env)
        timings[f16.name] = time.perf_counter() - t
    for q in ("Q8_0", "Q4_K_M"):
        out = MODELS / f"qwen3-1.7b-{q.lower()}.gguf"
        if not out.exists():
            t = time.perf_counter()
            run(["llama-quantize", str(f16), str(out), q])
            timings[out.name] = time.perf_counter() - t
    sizes = {p.name: sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir()
             else p.stat().st_size for p in sorted(MODELS.iterdir())}
    write_json(RESULTS / "conversions.json", {"source_repo": BASE_REPO_1_7B,
               "llama_cpp_commit": LLAMA_CPP_COMMIT, "bytes_on_disk": sizes, "seconds": timings})
    print(sizes)


if __name__ == "__main__":
    main()
