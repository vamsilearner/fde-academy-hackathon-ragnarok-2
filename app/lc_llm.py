"""LangChain ChatOpenAI multi-provider fallback router (OpenRouter primary -> Groq fallback).

Uses `langchain_openai.ChatOpenAI` with `.with_fallbacks([...])` and native LangSmith
observability (`LANGCHAIN_TRACING_V2=true`), while cleanly degrading to `llm.llm_router`
if LangChain or external keys are unavailable.
"""
from __future__ import annotations

import os
from typing import Any, Optional

from llm import llm_router

OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
GROQ_BASE_URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
OPENROUTER_MODELS = [
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemma-4-31b-it:free",
    "qwen/qwen3-32b:free",
]
GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

try:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI

    LANGCHAIN_OPENAI_AVAILABLE = True
except ImportError:
    LANGCHAIN_OPENAI_AVAILABLE = False


class LangChainLLMRouter:
    """OpenRouter-first LangChain runnable with automatic `.with_fallbacks()` failover to Groq."""

    def __init__(self) -> None:
        self.chain: Any = None
        self.configured_models: list[str] = []
        self._build_chain()

    def _build_chain(self) -> None:
        if not LANGCHAIN_OPENAI_AVAILABLE:
            return
        openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        groq_key = os.environ.get("GROQ_API_KEY", "").strip()

        candidates: list[Any] = []
        if openrouter_key:
            for model_name in OPENROUTER_MODELS:
                candidates.append(
                    ChatOpenAI(
                        model=model_name,
                        api_key=openrouter_key,
                        base_url=OPENROUTER_BASE_URL,
                        temperature=0.0,
                        max_tokens=512,
                        timeout=25,
                        default_headers={
                            "HTTP-Referer": "https://fde-academy-hackathon-ragnarok.onrender.com/",
                            "X-Title": "LaneSure Claims Desk (LangGraph Edition)",
                        },
                    )
                )
                self.configured_models.append(f"openrouter:{model_name}")
        if groq_key:
            for model_name in GROQ_MODELS:
                candidates.append(
                    ChatOpenAI(
                        model=model_name,
                        api_key=groq_key,
                        base_url=GROQ_BASE_URL,
                        temperature=0.0,
                        max_tokens=512,
                        timeout=25,
                    )
                )
                self.configured_models.append(f"groq:{model_name}")

        if candidates:
            primary = candidates[0]
            self.chain = primary.with_fallbacks(candidates[1:]) if len(candidates) > 1 else primary

    def invoke(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        """Invoke the LangChain fallback runnable, falling back cleanly to native router if offline."""
        if self.chain is not None and LANGCHAIN_OPENAI_AVAILABLE:
            try:
                res = self.chain.invoke(
                    [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
                )
                content = getattr(res, "content", None)
                if content:
                    return str(content).strip()
            except Exception:
                pass
        return llm_router.chat(system_prompt, user_prompt)


lc_llm_router = LangChainLLMRouter()
