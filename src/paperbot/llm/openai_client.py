"""OpenAI and OpenAI-compatible LLM client implementation."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

import httpx

from paperbot.http import request_with_retry
from paperbot.llm.base import LLMClient

_DEFAULT_BASE_URL = "https://api.openai.com/v1"


class OpenAILLMClient(LLMClient):
    """LLMClient for OpenAI and OpenAI-compatible /chat/completions APIs (e.g. Ollama)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        *,
        base_url: str | None = None,
        require_api_key: bool = True,
        client: httpx.Client | None = None,
        timeout: float = 60.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        if require_api_key and not resolved_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAILLMClient.")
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
        """Generate a completion using an OpenAI-compatible /chat/completions endpoint."""
        url = f"{self._base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
        }

        data = self._post_json(url, headers=headers, json=payload)
        return _extract_openai_text(data)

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


def _extract_openai_text(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        raise ValueError(f"OpenAI response returned no choices: {data}")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"OpenAI response returned empty content: {data}")
    return content.strip()
