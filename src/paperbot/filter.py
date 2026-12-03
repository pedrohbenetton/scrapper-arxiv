"""Keyword pre-filtering and LLM-based relevance scoring and ranking."""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any

import httpx

from paperbot.llm.base import LLMClient
from paperbot.logging_utils import get_logger, log_event
from paperbot.models import FilterConfig, Paper, ScoredPaper, normalize_arxiv_id

logger = get_logger(__name__)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)

_SCORING_SYSTEM_PROMPT = (
    "You are an expert scientific paper relevance evaluator. "
    "Evaluate how well a paper matches the user's research interests. "
    "Respond ONLY with a valid JSON object containing exactly two keys: "
    '"score" (a number from 0 to 10) and "reason" (a short justification in Portuguese PT-BR).'
)

_BATCH_SCORING_SYSTEM_PROMPT = (
    "You are an expert scientific paper relevance evaluator. "
    "Evaluate how well each paper matches the user's research interests. "
    "Respond ONLY with a valid JSON array where each element has exactly three keys: "
    '"arxiv_id" (the paper ID), "score" (a number from 0 to 10), and '
    '"reason" (a short justification in Portuguese PT-BR).'
)


def _format_error(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        body = exc.response.text[:300].strip()
        if body:
            return f"{exc} | body={body}"
    return str(exc)


def prefilter_papers(papers: list[Paper], filter_config: FilterConfig) -> list[Paper]:
    """Filter papers cheaply using case-insensitive exclude and include keywords.

    Exclusion takes precedence over inclusion. If `include_keywords` is empty,
    all non-excluded papers pass.
    """
    exclude_terms = [kw.strip().lower() for kw in filter_config.exclude_keywords if kw.strip()]
    include_terms = [kw.strip().lower() for kw in filter_config.include_keywords if kw.strip()]

    passed: list[Paper] = []
    for paper in papers:
        haystack = f"{paper.title}\n{paper.abstract}".lower()
        if any(term in haystack for term in exclude_terms):
            continue
        if include_terms and not any(term in haystack for term in include_terms):
            continue
        passed.append(paper)

    log_event(
        logger,
        logging.INFO,
        "prefilter_complete",
        input_count=len(papers),
        passed_count=len(passed),
    )
    return passed


def score_and_rank_papers(
    papers: list[Paper],
    interests: str,
    llm_client: LLMClient,
    filter_config: FilterConfig,
    *,
    temperature: float = 0.2,
) -> list[ScoredPaper]:
    """Score papers with an LLM against interests, filter by min_score, sort, and cap."""
    if filter_config.batch_size > 1:
        scored = _score_papers_in_batches(
            papers,
            interests,
            llm_client,
            filter_config,
            temperature=temperature,
        )
    else:
        scored = _score_papers_individually(
            papers,
            interests,
            llm_client,
            filter_config,
            temperature=temperature,
        )

    scored.sort(key=lambda sp: (sp.score, sp.paper.published_at), reverse=True)
    cap = max(0, filter_config.max_per_day)
    selected = scored[:cap]

    log_event(
        logger,
        logging.INFO,
        "scoring_complete",
        input_count=len(papers),
        above_threshold_count=len(scored),
        selected_count=len(selected),
    )
    return selected


def _score_papers_individually(
    papers: list[Paper],
    interests: str,
    llm_client: LLMClient,
    filter_config: FilterConfig,
    *,
    temperature: float,
) -> list[ScoredPaper]:
    scored: list[ScoredPaper] = []
    for paper in papers:
        prompt = _build_scoring_prompt(paper, interests)
        try:
            raw_response = llm_client.complete(
                prompt,
                system=_SCORING_SYSTEM_PROMPT,
                temperature=temperature,
            )
            score, reason = _parse_scoring_response(raw_response)
        except Exception as exc:
            log_event(
                logger,
                logging.ERROR,
                "paper_scoring_failed",
                arxiv_id=paper.arxiv_id,
                error=_format_error(exc),
            )
            continue

        if score >= filter_config.min_score:
            scored.append(ScoredPaper(paper=paper, score=score, reason=reason))
    return scored


def _score_papers_in_batches(
    papers: list[Paper],
    interests: str,
    llm_client: LLMClient,
    filter_config: FilterConfig,
    *,
    temperature: float,
) -> list[ScoredPaper]:
    scored: list[ScoredPaper] = []
    batch_size = max(1, filter_config.batch_size)

    for start in range(0, len(papers), batch_size):
        batch = papers[start : start + batch_size]
        prompt = _build_batch_scoring_prompt(batch, interests)
        try:
            raw_response = llm_client.complete(
                prompt,
                system=_BATCH_SCORING_SYSTEM_PROMPT,
                temperature=temperature,
            )
            parsed = _parse_batch_scoring_response(raw_response)
        except Exception as exc:
            log_event(
                logger,
                logging.ERROR,
                "batch_scoring_failed",
                batch_start=start,
                batch_size=len(batch),
                error=_format_error(exc),
            )
            continue

        for paper in batch:
            entry = parsed.get(normalize_arxiv_id(paper.arxiv_id))
            if entry is None:
                continue
            score, reason = entry
            if score >= filter_config.min_score:
                scored.append(ScoredPaper(paper=paper, score=score, reason=reason))

    return scored


def _build_scoring_prompt(paper: Paper, interests: str) -> str:
    return (
        f"Research interests profile:\n{interests.strip()}\n\n"
        f"Paper title: {paper.title}\n"
        f"Paper abstract:\n{paper.abstract}\n\n"
        'Return JSON only: {"score": <0..10>, "reason": "<short PT-BR justification>"}'
    )


def _build_batch_scoring_prompt(papers: list[Paper], interests: str) -> str:
    blocks = []
    for paper in papers:
        blocks.append(
            f"- arxiv_id: {paper.arxiv_id}\n"
            f"  title: {paper.title}\n"
            f"  abstract: {paper.abstract}"
        )
    joined = "\n\n".join(blocks)
    return (
        f"Research interests profile:\n{interests.strip()}\n\n"
        f"Papers to evaluate:\n{joined}\n\n"
        "Return a JSON array only with one object per paper:\n"
        '[{"arxiv_id": "<id>", "score": <0..10>, "reason": "<short PT-BR justification>"}]'
    )


def _strip_markdown_fences(raw_text: str) -> str:
    text = raw_text.strip()
    match = _CODE_FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text


def _validate_score_and_reason(raw_score: Any, raw_reason: Any) -> tuple[float, str]:
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        raise ValueError(f"Invalid score value: {raw_score!r}")
    score = float(raw_score)
    if not math.isfinite(score):
        raise ValueError(f"Non-finite score value: {raw_score!r}")
    score = max(0.0, min(10.0, score))

    reason = str(raw_reason or "").strip()
    if not reason:
        raise ValueError("LLM scoring response missing non-empty 'reason'.")
    return score, reason


def _parse_scoring_response(raw_text: str) -> tuple[float, str]:
    cleaned = _strip_markdown_fences(raw_text)
    payload: Any = json.loads(cleaned)
    if not isinstance(payload, dict):
        raise ValueError("LLM scoring response must be a JSON object.")
    return _validate_score_and_reason(payload.get("score"), payload.get("reason"))


def _parse_batch_scoring_response(raw_text: str) -> dict[str, tuple[float, str]]:
    cleaned = _strip_markdown_fences(raw_text)
    payload: Any = json.loads(cleaned)
    if isinstance(payload, dict):
        for key in ("results", "papers", "evaluations"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
        else:
            list_values = [val for val in payload.values() if isinstance(val, list)]
            if list_values:
                payload = list_values[0]

    if not isinstance(payload, list):
        raise ValueError("LLM batch scoring response must be a JSON array.")

    results: dict[str, tuple[float, str]] = {}
    for item in payload:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("arxiv_id") or item.get("id")
        if not raw_id:
            continue
        arxiv_id = normalize_arxiv_id(str(raw_id))
        if not arxiv_id:
            continue
        try:
            score, reason = _validate_score_and_reason(item.get("score"), item.get("reason"))
        except ValueError as exc:
            log_event(
                logger,
                logging.WARNING,
                "batch_paper_item_malformed",
                arxiv_id=arxiv_id,
                error=str(exc),
            )
            continue
        results[arxiv_id] = (score, reason)
    return results
