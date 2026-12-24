"""Settings, read once from the environment (and an optional, git-ignored .env file)."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA = Path(os.getenv("DRA_DATA") or ROOT / "data")
MODELS_DIR = ROOT / "models"
RUNS_DIR = ROOT / "runs"

# "ollama" (default, a small local model), "openai" (any OpenAI-compatible endpoint) or "anthropic"
# (default when ANTHROPIC_API_KEY is set).
LLM_PROVIDER = os.getenv("LLM_PROVIDER") or (
    "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "ollama"
)
LLM_MODEL = os.getenv("LLM_MODEL") or (
    "claude-opus-5-6" if LLM_PROVIDER == "anthropic" else "qwen2.5:0.5b"
)
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL") or "http://localhost:11434/v1"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or "ollama"
