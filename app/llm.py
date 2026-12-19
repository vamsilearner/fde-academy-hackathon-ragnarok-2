"""OpenRouter-first open-source LLM router with fallback chain, prompt caching, and Whisper STT."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from typing import Optional

import httpx

from config import CACHE_DIR, get_llm_chain

LLM_CACHE_PATH = os.path.join(CACHE_DIR, "llm_cache.json")


class LLMRouter:
    """Calls OpenRouter / Groq / OpenAI-compatible endpoints with automatic failover and caching."""

    def __init__(self) -> None:
        self._cache: dict[str, str] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        if os.path.exists(LLM_CACHE_PATH):
            try:
                with open(LLM_CACHE_PATH, encoding="utf-8") as fh:
                    self._cache = json.load(fh)
            except Exception:
                self._cache = {}

    def _save_cache(self) -> None:
        try:
            with open(LLM_CACHE_PATH, "w", encoding="utf-8") as fh:
                json.dump(self._cache, fh, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def has_configured_provider(self) -> bool:
        if os.environ.get("LLM_MOCK"):
            return False
        for _, _, key_env in get_llm_chain():
            if key_env == "NONE" or os.environ.get(key_env, "").strip():
                return True
        return False

    def complete(
        self,
        prompt: str,
        system: str = "You are LaneSure General Insurance's claims desk AI assistant. Answer concisely and accurately from the provided sources only.",
        max_tokens: int = 450,
        temperature: float = 0.0,
        use_cache: bool = True,
    ) -> Optional[str]:
        if os.environ.get("LLM_MOCK"):
            return None

        cache_key = hashlib.sha256(f"{system}\n---\n{prompt}".encode("utf-8")).hexdigest()
        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        for base_url, model, key_env in get_llm_chain():
            api_key = os.environ.get(key_env, "").strip()
            if key_env != "NONE" and not api_key:
                continue
            headers = {
                "Authorization": f"Bearer {api_key or 'none'}",
                "Content-Type": "application/json",
            }
            if "openrouter.ai" in base_url:
                headers["HTTP-Referer"] = "https://lanesure-claims-ai.local"
                headers["X-Title"] = "LaneSure Claims AI (RAGnarok)"
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            try:
                resp = httpx.post(
                    f"{base_url.rstrip('/')}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=35.0,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    if content and content.strip():
                        cleaned = content.strip()
                        if use_cache:
                            self._cache[cache_key] = cleaned
                            self._save_cache()
                        return cleaned
            except Exception:
                continue
        return None

    def transcribe_audio_bytes(self, audio_bytes: bytes, filename: str = "audio.wav") -> Optional[str]:
        """Transcribe speech via Groq Whisper (free tier) or OpenRouter compatible STT."""
        groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        if not groq_key:
            return None
        try:
            files = {"file": (filename, audio_bytes, "audio/wav")}
            data = {"model": "whisper-large-v3-turbo", "response_format": "json"}
            resp = httpx.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {groq_key}"},
                files=files,
                data=data,
                timeout=45.0,
            )
            if resp.status_code == 200:
                return resp.json().get("text", "").strip()
        except Exception:
            return None
        return None

    def vision_ocr(self, image_path: str, instruction: str) -> Optional[str]:
        """Optional OpenRouter Vision OCR fallback for handwritten notes / complex scans."""
        or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not or_key:
            return None
        try:
            with open(image_path, "rb") as fh:
                b64 = base64.b64encode(fh.read()).decode("ascii")
            ext = os.path.splitext(image_path)[1].lower().lstrip(".") or "png"
            mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
            payload = {
                "model": "google/gemma-4-31b-it:free",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": instruction},
                            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                        ],
                    }
                ],
                "max_tokens": 600,
                "temperature": 0.0,
            }
            resp = httpx.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {or_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=45.0,
            )
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            return None
        return None


llm_router = LLMRouter()
