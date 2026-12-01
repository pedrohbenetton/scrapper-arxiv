"""Unit tests for GeminiLLMClient and 404 fallback model discovery."""

from __future__ import annotations

import json

import httpx
import pytest

from paperbot.llm.gemini import GeminiLLMClient


def test_gemini_client_complete_payload_and_response() -> None:
    captured: list[tuple[str, str, dict, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(
            (
                request.method,
                str(request.url),
                body,
                request.headers.get("x-goog-api-key"),
            )
        )
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "Resposta OK"}]}}]},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        llm = GeminiLLMClient(
            api_key="test-key",
            client=http_client,
            sleep_fn=lambda _s: None,
        )
        out = llm.complete("Avalie este paper", system="Seja conciso.", temperature=0.1)

    assert out == "Resposta OK"
    assert len(captured) == 1
    method, url, body, api_key = captured[0]
    assert method == "POST"
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent"
    assert api_key == "test-key"
    assert body["contents"] == [{"role": "user", "parts": [{"text": "Avalie este paper"}]}]
    assert body["systemInstruction"] == {"parts": [{"text": "Seja conciso."}]}
    assert body["generationConfig"] == {"temperature": 0.1}


def test_gemini_client_discovers_fallback_model_on_404_and_reuses_it() -> None:
    requests_seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append((request.method, str(request.url)))
        if request.method == "POST" and "models/gemini-2.5-flash:generateContent" in str(request.url):
            return httpx.Response(404, json={"error": {"message": "Not found"}})
        if request.method == "GET" and "/v1beta/models" in str(request.url):
            assert request.headers.get("x-goog-api-key") == "test-key"
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "models/gemini-2.5-flash-tts",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-3.5-flash-lite",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-3.8-flash-preview",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-3.8-flash",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-4.0-flash",
                            "supportedGenerationMethods": ["embedContent"],
                        },
                    ]
                },
            )
        if request.method == "POST" and "models/gemini-3.8-flash:generateContent" in str(request.url):
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "Fallback OK"}]}}]},
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        llm = GeminiLLMClient(
            api_key="test-key",
            model="gemini-2.5-flash",
            client=http_client,
            sleep_fn=lambda _s: None,
        )
        first = llm.complete("Primeira chamada")
        second = llm.complete("Segunda chamada")

    assert first == "Fallback OK"
    assert second == "Fallback OK"
    assert requests_seen == [
        ("POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"),
        ("GET", "https://generativelanguage.googleapis.com/v1beta/models?pageSize=100"),
        ("POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent"),
        ("POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent"),
    ]


def test_gemini_client_does_not_discover_models_on_non_404() -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        return httpx.Response(403, json={"error": {"message": "Forbidden"}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        llm = GeminiLLMClient(
            api_key="bad-key",
            client=http_client,
            sleep_fn=lambda _s: None,
        )
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            llm.complete("Hello")

    assert exc_info.value.response.status_code == 403
    assert len(calls) == 1
