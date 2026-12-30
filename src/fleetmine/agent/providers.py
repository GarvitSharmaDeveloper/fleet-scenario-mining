"""A small interface over the language model, with three back ends:

* ``ollama``  - a local model served by Ollama (default)
* ``openai``  - any OpenAI-compatible chat completions endpoint
* ``gemini``  - Google's Gemini REST API

Configuration comes from environment variables only (see ``.env.example``).
"""

from __future__ import annotations

import os
from typing import Protocol

import httpx

TIMEOUT_S = float(os.environ.get("FLEETMINE_LLM_TIMEOUT", "180"))


class LLMProvider(Protocol):
    name: str
    model: str

    def complete(self, system: str, prompt: str, max_tokens: int = 256, temperature: float = 0.0) -> str: ...


class OllamaProvider:
    name = "ollama"

    def __init__(self, model: str | None = None, base_url: str | None = None):
        self.model = model or os.environ.get("FLEETMINE_LLM_MODEL", "qwen2.5-coder:7b")
        self.base_url = (base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")

    def complete(self, system: str, prompt: str, max_tokens: int = 256, temperature: float = 0.0) -> str:
        body = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            # fixed seed and zero temperature: the same question gives the same SQL
            "options": {"temperature": temperature, "num_predict": max_tokens, "seed": 0},
        }
        r = httpx.post(f"{self.base_url}/api/chat", json=body, timeout=TIMEOUT_S)
        r.raise_for_status()
        return r.json()["message"]["content"]


class OpenAICompatibleProvider:
    name = "openai"

    def __init__(self, model: str | None = None, base_url: str | None = None):
        self.model = model or os.environ.get("FLEETMINE_LLM_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")

    def complete(self, system: str, prompt: str, max_tokens: int = 256, temperature: float = 0.0) -> str:
        headers = {}
        key = os.environ.get("OPENAI_API_KEY")
        if key:  # local servers such as vLLM or LM Studio need no key
            headers["Authorization"] = f"Bearer {key}"
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=TIMEOUT_S)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class GeminiProvider:
    name = "gemini"

    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("FLEETMINE_LLM_MODEL", "gemini-2.0-flash")

    def complete(self, system: str, prompt: str, max_tokens: int = 256, temperature: float = 0.0) -> str:
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature},
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        r = httpx.post(url, json=body, headers={"x-goog-api-key": key}, timeout=TIMEOUT_S)
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]


PROVIDERS = {"ollama": OllamaProvider, "openai": OpenAICompatibleProvider, "gemini": GeminiProvider}


def get_provider(name: str | None = None) -> LLMProvider:
    name = name or os.environ.get("FLEETMINE_LLM_PROVIDER", "ollama")
    if name not in PROVIDERS:
        raise ValueError(f"unknown provider {name!r}; choose one of {sorted(PROVIDERS)}")
    return PROVIDERS[name]()
