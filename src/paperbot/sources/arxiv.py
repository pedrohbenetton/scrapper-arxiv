"""arXiv Atom API paper source implementation."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import datetime, timezone

import httpx

from paperbot.http import request_with_retry
from paperbot.logging_utils import get_logger, log_event
from paperbot.models import Paper, normalize_arxiv_id
from paperbot.sources.base import Source

_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_ARXIV_API_URL = "https://export.arxiv.org/api/query"
_DEFAULT_INTERVAL_SECONDS = 3.0

_logger = get_logger(__name__)


def _collapse_whitespace(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(text.split())


def _parse_published_at(entry: ET.Element) -> datetime:
    raw_ts = (
        entry.findtext(f"{_ATOM_NS}published")
        or entry.findtext(f"{_ATOM_NS}updated")
        or ""
    ).strip()
    if not raw_ts:
        return datetime.now(timezone.utc)
    dt = datetime.fromisoformat(raw_ts)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_atom_feed(xml_text: str) -> list[Paper]:
    root = ET.fromstring(xml_text)
    papers: list[Paper] = []

    for entry in root.findall(f"{_ATOM_NS}entry"):
        raw_id = (entry.findtext(f"{_ATOM_NS}id") or "").strip()
        if not raw_id:
            continue
        arxiv_id = normalize_arxiv_id(raw_id)
        if not arxiv_id:
            continue

        title = _collapse_whitespace(entry.findtext(f"{_ATOM_NS}title"))
        abstract = _collapse_whitespace(entry.findtext(f"{_ATOM_NS}summary"))

        authors: list[str] = []
        for author_el in entry.findall(f"{_ATOM_NS}author"):
            name = _collapse_whitespace(author_el.findtext(f"{_ATOM_NS}name"))
            if name:
                authors.append(name)

        categories: list[str] = []
        seen_cats: set[str] = set()
        for cat_el in entry.findall(f"{_ATOM_NS}category"):
            term = (cat_el.attrib.get("term") or "").strip()
            if term and term not in seen_cats:
                seen_cats.add(term)
                categories.append(term)

        papers.append(
            Paper(
                arxiv_id=arxiv_id,
                title=title,
                abstract=abstract,
                authors=authors,
                categories=categories,
                published_at=_parse_published_at(entry),
                abs_url=f"https://arxiv.org/abs/{arxiv_id}",
                pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
                source="arxiv",
                raw_id=raw_id,
            )
        )

    return papers


class ArxivSource(Source):
    """Collects recent papers from the official arXiv Atom query API."""

    name: str = "arxiv"

    def __init__(
        self,
        request_interval_seconds: float = _DEFAULT_INTERVAL_SECONDS,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.request_interval_seconds = max(0.0, float(request_interval_seconds))
        self._client = client
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn
        self._last_request_at: float | None = None

    def _respect_rate_limit(self) -> None:
        if self._last_request_at is not None and self.request_interval_seconds > 0:
            elapsed = self._clock_fn() - self._last_request_at
            remaining = self.request_interval_seconds - elapsed
            if remaining > 0:
                self._sleep_fn(remaining)

    def _fetch_category(
        self,
        client: httpx.Client,
        category: str,
        max_results: int,
    ) -> list[Paper]:
        self._respect_rate_limit()
        try:
            response = request_with_retry(
                client,
                "GET",
                _ARXIV_API_URL,
                params={
                    "search_query": f"cat:{category}",
                    "start": 0,
                    "max_results": max_results,
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                },
                sleep_fn=self._sleep_fn,
            )
        finally:
            self._last_request_at = self._clock_fn()

        return _parse_atom_feed(response.text)

    def fetch(self, categories: list[str], max_results: int) -> list[Paper]:
        """Fetch recent papers across all configured arXiv categories."""
        if not categories:
            return []

        collected: list[Paper] = []
        seen_ids: set[str] = set()
        failures = 0

        def _run_with_client(client: httpx.Client) -> None:
            nonlocal failures
            for category in categories:
                try:
                    papers = self._fetch_category(client, category, max_results)
                except Exception as exc:  # noqa: BLE001
                    failures += 1
                    log_event(
                        _logger,
                        "error",
                        "arxiv_category_fetch_failed",
                        category=category,
                        error=str(exc),
                    )
                    continue

                for paper in papers:
                    if paper.arxiv_id in seen_ids:
                        continue
                    seen_ids.add(paper.arxiv_id)
                    collected.append(paper)

                log_event(
                    _logger,
                    "info",
                    "arxiv_category_fetched",
                    category=category,
                    count=len(papers),
                )

        if self._client is not None:
            _run_with_client(self._client)
        else:
            with httpx.Client(timeout=30.0) as client:
                _run_with_client(client)

        if failures == len(categories):
            raise RuntimeError("All arXiv category requests failed.")

        return collected
