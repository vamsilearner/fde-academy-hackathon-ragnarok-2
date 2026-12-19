"""Configuration and environment loading for LaneSure Claims AI Assistant."""
from __future__ import annotations

import os
from datetime import date

APP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(APP_DIR, ".."))


def load_dotenv() -> None:
    """Load app/.env without overriding variables already set in the environment."""
    env_path = os.path.join(APP_DIR, ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, encoding="utf-8-sig") as fh:
        for line in fh:
            key, eq, val = line.strip().partition("=")
            if eq and not key.startswith("#") and val.strip():
                os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


load_dotenv()

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(REPO_DIR, "data"))
CACHE_DIR = os.environ.get("CACHE_DIR", os.path.join(APP_DIR, ".cache"))
os.makedirs(CACHE_DIR, exist_ok=True)

# Hackathon scenario date ("today")
SCENARIO_DATE = date.fromisoformat(os.environ.get("SCENARIO_DATE", "2026-12-18"))

# OpenRouter-first open-source LLM fallback chain (base_url|model|KEY_ENV_NAME)
DEFAULT_LLM_CHAIN = (
    "https://openrouter.ai/api/v1|meta-llama/llama-3.3-70b-instruct:free|OPENROUTER_API_KEY,"
    "https://openrouter.ai/api/v1|google/gemma-4-31b-it:free|OPENROUTER_API_KEY,"
    "https://openrouter.ai/api/v1|qwen/qwen3-32b:free|OPENROUTER_API_KEY,"
    "https://api.groq.com/openai/v1|openai/gpt-oss-120b|GROQ_API_KEY,"
    "https://api.groq.com/openai/v1|openai/gpt-oss-20b|GROQ_API_KEY"
)


def get_llm_chain() -> list[tuple[str, str, str]]:
    raw = os.environ.get("LLM_CHAIN", DEFAULT_LLM_CHAIN)
    chain: list[tuple[str, str, str]] = []
    for item in raw.split(","):
        parts = [p.strip() for p in item.split("|")]
        if len(parts) == 3 and all(parts):
            chain.append((parts[0], parts[1], parts[2]))
    return chain


REGION_WEST_3_CITIES = {"pune", "kolhapur", "satara"}
METRO_CITIES = {"mumbai", "delhi", "new delhi", "bengaluru", "bangalore", "chennai", "kolkata", "hyderabad"}
