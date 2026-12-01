"""Tests for paperbot.sources.arxiv and paperbot.http."""

from __future__ import annotations

from datetime import timezone
from pathlib import Path

import httpx
import pytest

from paperbot.http import request_with_retry
from paperbot.sources.arxiv import ArxivSource

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "arxiv_feed.xml"


class FakeClock:
    """Deterministic monotonic clock + sleep pair for rate-limit and backoff tests."""

    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial
        self.sleeps: list[float] = []
        self.request_times: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_arxiv_source_parses_atom_feed_and_normalizes_fields() -> None:
    xml_body = FIXTURE_PATH.read_text(encoding="utf-8")
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return httpx.Response(200, text=xml_body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    clock = FakeClock()
    source = ArxivSource(
        request_interval_seconds=3.0,
        client=client,
        sleep_fn=clock.sleep,
        clock_fn=clock.time,
    )

    assert source.name == "arxiv"
    papers = source.fetch(categories=["cs.LG"], max_results=25)

    assert len(seen_requests) == 1
    assert "cat:cs.LG" in str(seen_requests[0].url.params.get("search_query", ""))
    assert str(seen_requests[0].url.params.get("max_results")) == "25"

    assert len(papers) == 3

    first = papers[0]
    assert first.arxiv_id == "2501.01234"
    assert first.raw_id == "http://arxiv.org/abs/2501.01234v2"
    assert first.title == "Efficient Tool-Use Agents with Long-Horizon Planning"
    assert first.abstract == (
        "We propose a lightweight framework for LLM agents that performs "
        "multi-step tool use and planning with 35% lower token cost."
    )
    assert first.authors == ["Ana Silva", "Bruno Souza", "Carla Dias"]
    assert first.categories == ["cs.LG", "cs.AI", "cs.CL"]
    assert first.published_at.year == 2025
    assert first.published_at.tzinfo is not None
    assert first.published_at.utcoffset() == timezone.utc.utcoffset(first.published_at)
    assert first.abs_url == "https://arxiv.org/abs/2501.01234"
    assert first.pdf_url == "https://arxiv.org/pdf/2501.01234"
    assert first.source == "arxiv"

    third = papers[2]
    assert third.arxiv_id == "hep-th/9901001"
    assert third.abs_url == "https://arxiv.org/abs/hep-th/9901001"
    assert third.pdf_url == "https://arxiv.org/pdf/hep-th/9901001"


def test_arxiv_source_enforces_rate_limit_across_categories() -> None:
    xml_body = FIXTURE_PATH.read_text(encoding="utf-8")
    clock = FakeClock(initial=1000.0)

    def handler(request: httpx.Request) -> httpx.Response:
        clock.request_times.append(clock.time())
        return httpx.Response(200, text=xml_body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = ArxivSource(
        request_interval_seconds=3.0,
        client=client,
        sleep_fn=clock.sleep,
        clock_fn=clock.time,
    )

    papers = source.fetch(categories=["cs.LG", "cs.AI", "cs.CL"], max_results=10)

    assert len(clock.request_times) == 3
    assert clock.request_times[1] - clock.request_times[0] >= 3.0
    assert clock.request_times[2] - clock.request_times[1] >= 3.0
    assert sum(clock.sleeps) >= 6.0
    assert len(papers) >= 3


def test_arxiv_source_continues_when_one_category_fails() -> None:
    xml_body = FIXTURE_PATH.read_text(encoding="utf-8")
    clock = FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        query = request.url.params.get("search_query", "")
        if "cs.BAD" in query:
            return httpx.Response(500, text="Internal Server Error")
        return httpx.Response(200, text=xml_body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = ArxivSource(
        request_interval_seconds=3.0,
        client=client,
        sleep_fn=clock.sleep,
        clock_fn=clock.time,
    )

    papers = source.fetch(categories=["cs.BAD", "cs.LG"], max_results=5)
    assert len(papers) == 3
    assert papers[0].arxiv_id == "2501.01234"


def test_request_with_retry_handles_429_5xx_and_non_retryable_404() -> None:
    sleeps: list[float] = []
    attempts = 0

    def retry_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "4"}, text="rate limited")
        if attempts == 2:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, text="ok")

    client = httpx.Client(transport=httpx.MockTransport(retry_handler))
    resp = request_with_retry(
        client,
        "GET",
        "https://export.arxiv.org/api/query",
        max_retries=3,
        base_delay=1.0,
        sleep_fn=sleeps.append,
    )
    assert resp.status_code == 200
    assert attempts == 3
    assert sleeps == [4.0, 2.0]

    # Non-retryable 404 must fail immediately with 0 sleeps.
    sleeps_404: list[float] = []
    attempts_404 = 0

    def not_found_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_404
        attempts_404 += 1
        return httpx.Response(404, text="not found")

    client_404 = httpx.Client(transport=httpx.MockTransport(not_found_handler))
    with pytest.raises(httpx.HTTPStatusError):
        request_with_retry(
            client_404,
            "GET",
            "https://export.arxiv.org/api/query",
            max_retries=3,
            base_delay=1.0,
            sleep_fn=sleeps_404.append,
        )
    assert attempts_404 == 1
    assert sleeps_404 == []
