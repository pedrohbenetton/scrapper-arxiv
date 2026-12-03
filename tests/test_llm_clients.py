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
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-lite-latest:generateContent"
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


def test_gemini_client_respects_request_interval_and_ignores_thought_parts() -> None:
    now = 100.0
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal now
        now += 1.0
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Raciocinio interno...", "thought": True},
                                {"text": '{"score": 9, "reason": "Relevante"}'},
                            ]
                        }
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        llm = GeminiLLMClient(
            api_key="test-key",
            client=http_client,
            request_interval_seconds=13.0,
            sleep_fn=fake_sleep,
            clock_fn=fake_clock,
        )
        out1 = llm.complete("Call 1")
        now += 1.0
        out2 = llm.complete("Call 2")

    assert out1 == '{"score": 9, "reason": "Relevante"}'
    assert out2 == '{"score": 9, "reason": "Relevante"}'
    assert sleeps == [12.0]


def test_gemini_client_falls_back_to_flash_lite_on_429() -> None:
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        if "models/gemini-flash-latest:generateContent" in str(request.url):
            return httpx.Response(429, json={"error": {"message": "Quota exceeded"}})
        if "models/gemini-flash-lite-latest:generateContent" in str(request.url):
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "Lite OK"}]}}]},
            )
        raise AssertionError(f"Unexpected URL: {request.url}")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        llm = GeminiLLMClient(
            api_key="test-key",
            model="gemini-flash-latest",
            client=http_client,
            sleep_fn=lambda _s: None,
        )
        out = llm.complete("Avalie este lote")

    assert out == "Lite OK"
    assert urls.count("https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent") == 4
    assert urls[-1] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-lite-latest:generateContent"


def test_gemini_client_falls_back_on_503_high_demand() -> None:
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        if "models/gemini-flash-lite-latest:generateContent" in str(request.url):
            return httpx.Response(
                503,
                json={"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}},
            )
        if "models/gemini-flash-latest:generateContent" in str(request.url):
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "Flash OK"}]}}]},
            )
        raise AssertionError(f"Unexpected URL: {request.url}")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        llm = GeminiLLMClient(
            api_key="test-key",
            model="gemini-flash-lite-latest",
            client=http_client,
            sleep_fn=lambda _s: None,
        )
        first = llm.complete("Lote 1")
        second = llm.complete("Lote 2")

    assert first == "Flash OK"
    assert second == "Flash OK"
    assert urls.count("https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-lite-latest:generateContent") == 4
    assert urls[-2:] == [
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent",
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent",
    ]
