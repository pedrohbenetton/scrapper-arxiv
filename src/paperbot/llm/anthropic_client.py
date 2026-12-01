"""Anthropic Claude LLM client implementation."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

import httpx

from paperbot.http import request_with_retry
from paperbot.llm.base import LLMClient

_DEFAULT_BASE_URL = "https://api.anthropic.com"
_ANTHROPIC_VERSION = "2023-06-01"


class AnthropicLLMClient(LLMClient):
    """LLMClient backed by the Anthropic Messages REST API (/v1/messages)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-3-5-haiku-latest",
        *,
        base_url: str | None = None,
        max_tokens: int = 1024,
        client: httpx.Client | None = None,
        timeout: float = 60.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        if not resolved_key:
            raise ValueError("ANTHROPIC_API_KEY is required for AnthropicLLMClient.")
        self._api_key = resolved_key
        self._model = model
        self._base_url = (base_url or _DEFAULT_BASE_URL).rstrip("/")
        self._max_tokens = max_tokens
        self._client = client
        self._timeout = timeout
        self._sleep_fn = sleep_fn

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Generate a completion using Anthropic's /v1/messages endpoint."""
        url = f"{self._base_url}/v1/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
        }
        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            payload["system"] = system

        data = self._post_json(url, headers=headers, json=payload)
        return _extract_anthropic_text(data)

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


def _extract_anthropic_text(data: dict[str, Any]) -> str:
    blocks = data.get("content") or []
    texts = [
        block["text"]
        for block in blocks
        if isinstance(block, dict) and block.get("type") == "text" and "text" in block
    ]
    result = "".join(texts).strip()
    if not result:
        raise ValueError(f"Anthropic response returned empty text: {data}")
    return result
