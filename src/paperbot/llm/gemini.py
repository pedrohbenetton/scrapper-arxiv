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
_FLASH_FALLBACK_MODEL = "gemini-flash-latest"
_LITE_FALLBACK_MODEL = "gemini-flash-lite-latest"
_MAX_FALLBACKS = 2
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
    if lower == _FLASH_FALLBACK_MODEL:
        return (3, (999, 999), 1, 1, model_id)
    if lower == _LITE_FALLBACK_MODEL:
        return (2, (999, 999), 1, 0, model_id)

    match = _VERSION_PREFIX_RE.match(lower)
    major = int(match.group(1)) if match else 0
    minor = int(match.group(2)) if match and match.group(2) is not None else 0
    is_stable = 0 if ("preview" in lower or "exp" in lower) else 1
    not_lite = 0 if "lite" in lower else 1
    return (1, (major, minor), is_stable, not_lite, model_id)


def _select_fallback_model(
    models: list[dict[str, Any]],
    excluded_models: set[str],
) -> str | None:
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
        if model_id in excluded_models:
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
        model: str = _LITE_FALLBACK_MODEL,
        *,
        base_url: str | None = None,
        client: httpx.Client | None = None,
        timeout: float = 60.0,
        request_interval_seconds: float = 0.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        if not resolved_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiLLMClient.")
        self._api_key = resolved_key
        self._model = model
        self._base_url = (base_url or _DEFAULT_BASE_URL).rstrip("/")
        self._client = client
        self._timeout = timeout
        self._request_interval_seconds = max(0.0, float(request_interval_seconds))
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn
        self._last_request_at: float | None = None
        self._tried_models: set[str] = {model}
        self._fallback_count = 0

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

        while True:
            try:
                data = self._post_json(
                    self._generate_url(self._model),
                    headers=headers,
                    json=payload,
                )
                return _extract_gemini_text(data)
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if self._fallback_count >= _MAX_FALLBACKS or status not in {404, 429, 503}:
                    raise
                fallback_model = self._choose_fallback_model(status)
                if not fallback_model:
                    raise
                self._fallback_count += 1
                self._tried_models.add(fallback_model)
                event_name = (
                    "gemini_model_fallback" if status == 404 else "gemini_availability_fallback"
                )
                log_event(
                    _logger,
                    logging.WARNING,
                    event_name,
                    status=status,
                    old_model=self._model,
                    new_model=fallback_model,
                )
                self._model = fallback_model

    def _choose_fallback_model(self, status: int) -> str | None:
        if status == 404:
            return self._discover_fallback_model()
        counterpart = (
            _LITE_FALLBACK_MODEL
            if "lite" not in self._model.lower()
            else _FLASH_FALLBACK_MODEL
        )
        if counterpart not in self._tried_models:
            return counterpart
        return self._discover_fallback_model()

    def _generate_url(self, model: str) -> str:
        return f"{self._base_url}/models/{model}:generateContent"

    def _respect_rate_limit(self) -> None:
        if self._last_request_at is not None and self._request_interval_seconds > 0:
            elapsed = self._clock_fn() - self._last_request_at
            remaining = self._request_interval_seconds - elapsed
            if remaining > 0:
                self._sleep_fn(remaining)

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
                base_delay=1.0,
                paced=False,
            )
        except Exception:  # noqa: BLE001 - preserve original HTTP error if discovery fails
            return None
        models = data.get("models")
        if not isinstance(models, list):
            return None
        return _select_fallback_model(models, self._tried_models)

    def _post_json(self, url: str, **kwargs: Any) -> dict[str, Any]:
        return self._request_json(
            "POST",
            url,
            max_retries=3,
            base_delay=5.0,
            paced=True,
            **kwargs,
        )

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        max_retries: int = 3,
        base_delay: float = 5.0,
        paced: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if paced:
            self._respect_rate_limit()
        try:
            if self._client is not None:
                response = request_with_retry(
                    self._client,
                    method,
                    url,
                    max_retries=max_retries,
                    base_delay=base_delay,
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
                    base_delay=base_delay,
                    sleep_fn=self._sleep_fn,
                    **kwargs,
                )
                return response.json()
        finally:
            if paced:
                self._last_request_at = self._clock_fn()


def _extract_gemini_text(data: dict[str, Any]) -> str:
    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError(f"Gemini response returned no candidates: {data}")
    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    non_thought_texts = [
        part["text"]
        for part in parts
        if isinstance(part, dict) and "text" in part and not part.get("thought")
    ]
    texts = non_thought_texts or [
        part["text"] for part in parts if isinstance(part, dict) and "text" in part
    ]
    result = "".join(texts).strip()
    if not result:
        raise ValueError(f"Gemini response returned empty text: {data}")
    return result
