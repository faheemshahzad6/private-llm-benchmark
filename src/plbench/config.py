"""The models and serving programs this benchmark measures."""

from __future__ import annotations

from dataclasses import dataclass

from .io import ROOT

MODELS = ROOT / "models"
BASE_REPO_1_7B = "Qwen/Qwen3-1.7B"
# The llama.cpp release installed by Homebrew (1.1.1); the GGUF converter is taken from the same commit.
LLAMA_CPP_COMMIT = "1579b02545274244eb159d204218d8dfab37baf0"


@dataclass(frozen=True)
class ServeConfig:
    name: str  # short id used in result files
    model: str  # base model the weights come from
    quant: str
    server: str  # "mlx_lm.server" or "llama-server"
    repo: str | None = None  # Hugging Face repo holding the served weights
    local: str | None = None  # or a file or folder under models/, built by convert_models.py

    @property
    def size_class(self) -> str:
        return self.model.split("-")[-1]


CONFIGS = [
    ServeConfig("qwen3-1.7b-mlx-4bit", BASE_REPO_1_7B, "4-bit", "mlx_lm.server",
                local="qwen3-1.7b-mlx-4bit"),
    ServeConfig("qwen3-1.7b-mlx-8bit", BASE_REPO_1_7B, "8-bit", "mlx_lm.server",
                local="qwen3-1.7b-mlx-8bit"),
    ServeConfig("qwen3-1.7b-llamacpp-q4km", BASE_REPO_1_7B, "Q4_K_M", "llama-server",
                local="qwen3-1.7b-q4_k_m.gguf"),
    ServeConfig("qwen3-1.7b-llamacpp-q8", BASE_REPO_1_7B, "Q8_0", "llama-server",
                local="qwen3-1.7b-q8_0.gguf"),
    ServeConfig("qwen3-8b-mlx-4bit", "Qwen/Qwen3-8B", "4-bit", "mlx_lm.server",
                repo="mlx-community/Qwen3-8B-4bit"),
    ServeConfig("qwen3-14b-mlx-4bit", "Qwen/Qwen3-14B", "4-bit", "mlx_lm.server",
                repo="mlx-community/Qwen3-14B-4bit"),
]

# The 4-bit against 8-bit comparison: the same base model on both serving programs.
QUALITY_CONFIGS = [
    "qwen3-1.7b-mlx-4bit", "qwen3-1.7b-mlx-8bit",
    "qwen3-1.7b-llamacpp-q4km", "qwen3-1.7b-llamacpp-q8",
]
# Larger models at 4-bit on the same task, as a reference for what size buys.
QUALITY_REFERENCE_CONFIGS = ["qwen3-8b-mlx-4bit", "qwen3-14b-mlx-4bit"]

# Thinking is switched off through the chat template on both servers, so replies are answers only.
CHAT_EXTRA = {"chat_template_kwargs": {"enable_thinking": False}}


def by_name(name: str) -> ServeConfig:
    for c in CONFIGS:
        if c.name == name:
            return c
    raise KeyError(name)
