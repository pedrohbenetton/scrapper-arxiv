"""Google Gemini LLM client implementation."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

import httpx

from paperbot.http import request_with_retry
from paperbot.llm.base import LLMClient

_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class GeminiLLMClient(LLMClient):
    """LLMClient backed by the Google Gemini generateContent REST API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
        *,
        base_url: str | None = None,
        client: httpx.Client | None = None,
        timeout: float = 60.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        if not resolved_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiLLMClient.")
        self._api_key = resolved_key
        self._model = model
        self._base_url = (base_url or _DEFAULT_BASE_URL).rstrip("/")
        self._client = client
        self._timeout = timeout
        self._sleep_fn = sleep_fn

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Generate a completion using Gemini's generateContent endpoint."""
        url = f"{self._base_url}/models/{self._model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}

        data = self._post_json(url, headers=headers, json=payload)
        return _extract_gemini_text(data)

    def _post_json(self, url: str, **kwargs: Any) -> dict[str, Any]:
        if self._client is not None:
            response = request_with_retry(
                self._client,
                "POST",
                url,
                sleep_fn=self._sleep_fn,
                **kwargs,
            )
            return response.json()

        with httpx.Client(timeout=self._timeout) as client:
            response = request_with_retry(
                client,
                "POST",
                url,
                sleep_fn=self._sleep_fn,
                **kwargs,
            )
            return response.json()


def _extract_gemini_text(data: dict[str, Any]) -> str:
    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError(f"Gemini response returned no candidates: {data}")
    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    texts = [part["text"] for part in parts if isinstance(part, dict) and "text" in part]
    result = "".join(texts).strip()
    if not result:
        raise ValueError(f"Gemini response returned empty text: {data}")
    return result
