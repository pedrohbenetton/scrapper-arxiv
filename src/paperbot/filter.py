"""Keyword pre-filtering and LLM-based relevance scoring and ranking."""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any

from paperbot.llm.base import LLMClient
from paperbot.logging_utils import get_logger, log_event
from paperbot.models import FilterConfig, Paper, ScoredPaper

logger = get_logger(__name__)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)

_SCORING_SYSTEM_PROMPT = (
    "You are an expert scientific paper relevance evaluator. "
    "Evaluate how well a paper matches the user's research interests. "
    "Respond ONLY with a valid JSON object containing exactly two keys: "
    '"score" (a number from 0 to 10) and "reason" (a short justification in Portuguese PT-BR).'
)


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
                error=str(exc),
            )
            continue

        if score >= filter_config.min_score:
            scored.append(ScoredPaper(paper=paper, score=score, reason=reason))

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


def _build_scoring_prompt(paper: Paper, interests: str) -> str:
    return (
        f"Research interests profile:\n{interests.strip()}\n\n"
        f"Paper title: {paper.title}\n"
        f"Paper abstract:\n{paper.abstract}\n\n"
        'Return JSON only: {"score": <0..10>, "reason": "<short PT-BR justification>"}'
    )


def _strip_markdown_fences(raw_text: str) -> str:
    text = raw_text.strip()
    match = _CODE_FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text


def _parse_scoring_response(raw_text: str) -> tuple[float, str]:
    cleaned = _strip_markdown_fences(raw_text)
    payload: Any = json.loads(cleaned)
    if not isinstance(payload, dict):
        raise ValueError("LLM scoring response must be a JSON object.")

    raw_score = payload.get("score")
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        raise ValueError(f"Invalid score value: {raw_score!r}")
    score = float(raw_score)
    if not math.isfinite(score):
        raise ValueError(f"Non-finite score value: {raw_score!r}")
    score = max(0.0, min(10.0, score))

    reason = str(payload.get("reason", "")).strip()
    if not reason:
        raise ValueError("LLM scoring response missing non-empty 'reason'.")
    return score, reason
