"""HTTP request helpers with retry and exponential backoff."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import httpx

_RETRYABLE_STATUS_CODES = {429}


def _is_retryable_status(status_code: int) -> bool:
    return status_code in _RETRYABLE_STATUS_CODES or 500 <= status_code < 600


def _compute_delay(
    attempt: int,
    base_delay: float,
    response: httpx.Response | None = None,
) -> float:
    delay = base_delay * (2**attempt)
    if response is not None and response.status_code in {429, 503}:
        retry_after_raw = response.headers.get("Retry-After")
        if retry_after_raw is not None:
            try:
                retry_after = float(retry_after_raw.strip())
            except ValueError:
                retry_after = 0.0
            if retry_after > delay:
                delay = retry_after
    return max(0.0, delay)


def request_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    **kwargs: Any,
) -> httpx.Response:
    """Execute an HTTP request with retries on transient errors, 429, and 5xx.

    Non-retryable 4xx responses raise ``httpx.HTTPStatusError`` immediately.
    """
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")

    for attempt in range(max_retries + 1):
        try:
            response = client.request(method, url, **kwargs)
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt >= max_retries:
                raise
            sleep_fn(_compute_delay(attempt, base_delay))
            continue

        if response.status_code < 400:
            return response

        if _is_retryable_status(response.status_code):
            if attempt >= max_retries:
                response.raise_for_status()
            sleep_fn(_compute_delay(attempt, base_delay, response))
            continue

        response.raise_for_status()

    raise RuntimeError("Unreachable retry loop termination")
