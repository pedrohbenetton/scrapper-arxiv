"""Google Gemini LLM client implementation."""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable
from typing import Any

import httpx

from paperbot.http import request_with_retry
from paperbot.llm.base import LLMClient
from paperbot.logging_utils import get_logger, log_event

_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_EXCLUDED_FLASH_TOKENS = (
    "tts",
    "image",
    "audio",
    "live",
    "embedding",
    "robotics",
    "computer-use",
    "customtools",
)
_VERSION_PREFIX_RE = re.compile(r"^gemini-(\d+)(?:\.(\d+))?")

_logger = get_logger(__name__)


def _candidate_rank(model_id: str) -> tuple[int, tuple[int, int], int, int, str]:
    lower = model_id.lower()
    if lower == "gemini-flash-latest":
        return (3, (999, 999), 1, 1, model_id)
    if lower == "gemini-flash-lite-latest":
        return (2, (999, 999), 1, 0, model_id)

    match = _VERSION_PREFIX_RE.match(lower)
    major = int(match.group(1)) if match else 0
    minor = int(match.group(2)) if match and match.group(2) is not None else 0
    is_stable = 0 if ("preview" in lower or "exp" in lower) else 1
    not_lite = 0 if "lite" in lower else 1
    return (1, (major, minor), is_stable, not_lite, model_id)


def _select_fallback_model(models: list[dict[str, Any]], current_model: str) -> str | None:
    candidates: list[str] = []
    for entry in models:
        if not isinstance(entry, dict):
            continue
        methods = entry.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        raw_name = str(entry.get("name") or "")
        model_id = raw_name.removeprefix("models/").strip()
        lower = model_id.lower()
        if not lower.startswith("gemini-") or "flash" not in lower:
            continue
        if model_id == current_model:
            continue
        if any(token in lower for token in _EXCLUDED_FLASH_TOKENS):
            continue
        candidates.append(model_id)

    if not candidates:
        return None
    return max(candidates, key=_candidate_rank)


class GeminiLLMClient(LLMClient):
    """LLMClient backed by the Google Gemini generateContent REST API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-flash-latest",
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
        self._fallback_attempted = False

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Generate a completion using Gemini's generateContent endpoint."""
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

        url = self._generate_url(self._model)
        try:
            data = self._post_json(url, headers=headers, json=payload)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404 or self._fallback_attempted:
                raise
            self._fallback_attempted = True
            fallback_model = self._discover_fallback_model()
            if not fallback_model:
                raise
            log_event(
                _logger,
                logging.WARNING,
                "gemini_model_fallback",
                old_model=self._model,
                new_model=fallback_model,
            )
            self._model = fallback_model
            data = self._post_json(
                self._generate_url(self._model),
                headers=headers,
                json=payload,
            )
        return _extract_gemini_text(data)

    def _generate_url(self, model: str) -> str:
        return f"{self._base_url}/models/{model}:generateContent"

    def _discover_fallback_model(self) -> str | None:
        models_url = f"{self._base_url}/models"
        headers = {"x-goog-api-key": self._api_key}
        try:
            data = self._request_json(
                "GET",
                models_url,
                headers=headers,
                params={"pageSize": 100},
                max_retries=1,
            )
        except Exception:  # noqa: BLE001 - preserve original 404 if discovery fails
            return None
        models = data.get("models")
        if not isinstance(models, list):
            return None
        return _select_fallback_model(models, self._model)

    def _post_json(self, url: str, **kwargs: Any) -> dict[str, Any]:
        return self._request_json("POST", url, max_retries=4, **kwargs)

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        max_retries: int = 4,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self._client is not None:
            response = request_with_retry(
                self._client,
                method,
                url,
                max_retries=max_retries,
                sleep_fn=self._sleep_fn,
                **kwargs,
            )
            return response.json()

        with httpx.Client(timeout=self._timeout) as client:
            response = request_with_retry(
                client,
                method,
                url,
                max_retries=max_retries,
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
