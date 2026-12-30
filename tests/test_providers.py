"""The three model back ends build the right request and read the right
field of the response. No network: httpx.post is replaced."""

import httpx
import pytest

from fleetmine.agent import providers


class Recorder:
    def __init__(self, payload: dict):
        self.payload = payload
        self.calls = []

    def __call__(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers or {}})
        return httpx.Response(200, json=self.payload, request=httpx.Request("POST", url))


@pytest.fixture
def post(monkeypatch):
    def install(payload: dict) -> Recorder:
        rec = Recorder(payload)
        monkeypatch.setattr(providers.httpx, "post", rec)
        return rec

    return install


def test_ollama_request_is_deterministic_and_capped(post, monkeypatch):
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    rec = post({"message": {"content": "SELECT 1"}})
    out = providers.OllamaProvider(model="m").complete("sys", "question", max_tokens=64)
    call = rec.calls[0]
    assert out == "SELECT 1"
    assert call["url"] == "http://localhost:11434/api/chat"
    assert call["json"]["options"] == {"temperature": 0.0, "num_predict": 64, "seed": 0}
    assert [m["role"] for m in call["json"]["messages"]] == ["system", "user"]
    assert call["json"]["stream"] is False


def test_openai_compatible_sends_the_key_only_when_there_is_one(post, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8001/v1/")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    rec = post({"choices": [{"message": {"content": "SELECT 2"}}]})
    provider = providers.OpenAICompatibleProvider(model="m")
    assert provider.complete("sys", "question", max_tokens=32) == "SELECT 2"
    assert rec.calls[0]["url"] == "http://localhost:8001/v1/chat/completions"
    assert "Authorization" not in rec.calls[0]["headers"]
    assert rec.calls[0]["json"]["max_tokens"] == 32

    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    provider.complete("sys", "question")
    assert rec.calls[1]["headers"]["Authorization"] == "Bearer not-a-real-key"


def test_gemini_needs_a_key_and_keeps_it_out_of_the_url(post, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    rec = post({"candidates": [{"content": {"parts": [{"text": "SELECT 3"}]}}]})
    provider = providers.GeminiProvider(model="m")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        provider.complete("sys", "question")
    assert rec.calls == []

    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    assert provider.complete("sys", "question", max_tokens=48) == "SELECT 3"
    call = rec.calls[0]
    assert call["url"].endswith("/models/m:generateContent") and "not-a-real-key" not in call["url"]
    assert call["headers"]["x-goog-api-key"] == "not-a-real-key"
    assert call["json"]["generationConfig"]["maxOutputTokens"] == 48
    assert call["json"]["systemInstruction"]["parts"][0]["text"] == "sys"


def test_provider_is_chosen_from_the_environment(monkeypatch):
    monkeypatch.delenv("FLEETMINE_LLM_PROVIDER", raising=False)
    assert providers.get_provider().name == "ollama"
    monkeypatch.setenv("FLEETMINE_LLM_PROVIDER", "openai")
    assert providers.get_provider().name == "openai"
    assert providers.get_provider("gemini").name == "gemini"
    with pytest.raises(ValueError, match="unknown provider"):
        providers.get_provider("nope")


def test_http_errors_are_not_swallowed(monkeypatch):
    def fail(url, json=None, headers=None, timeout=None):
        return httpx.Response(500, text="boom", request=httpx.Request("POST", url))

    monkeypatch.setattr(providers.httpx, "post", fail)
    with pytest.raises(httpx.HTTPStatusError):
        providers.OllamaProvider(model="m").complete("sys", "question")
