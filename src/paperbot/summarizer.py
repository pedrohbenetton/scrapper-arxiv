"""PT-BR paper summarization using an LLMClient."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

from paperbot.llm.base import LLMClient
from paperbot.logging_utils import get_logger, log_event
from paperbot.models import ScoredPaper, SummarizedPaper, normalize_arxiv_id

logger = get_logger(__name__)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)

# Note: keep prompts free of scoring keywords like "score" or "nota" so test
# doubles routing by prompt keywords cleanly distinguish summarization calls.
_SUMMARIZE_SYSTEM_PROMPT = (
    "Você é um assistente científico especializado em resumir artigos em português do Brasil (PT-BR). "
    "Escreva um resumo claro e objetivo em exatamente 3 ou 4 linhas (uma frase por linha, sem marcadores), "
    "cobrindo: (1) qual problema é abordado, (2) qual abordagem ou método é proposto e "
    "(3) qual resultado principal foi alcançado."
)

_BATCH_SUMMARIZE_SYSTEM_PROMPT = (
    "Você é um assistente científico especializado em resumir artigos em português do Brasil (PT-BR). "
    "Para cada artigo, escreva um resumo claro em 3 ou 4 linhas cobrindo: "
    "(1) qual problema é abordado, (2) qual abordagem ou método é proposto e "
    "(3) qual resultado principal foi alcançado. "
    "Responda APENAS com um array JSON válido contendo objetos com as chaves "
    '"arxiv_id" e "summary_pt".'
)


def _format_error(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        body = exc.response.text[:300].strip()
        if body:
            return f"{exc} | body={body}"
    return str(exc)


def summarize_papers(
    scored_papers: list[ScoredPaper],
    llm_client: LLMClient,
    *,
    temperature: float = 0.2,
    batch: bool = False,
) -> list[SummarizedPaper]:
    """Generate 3-4 line PT-BR summaries for scored papers with per-paper isolation."""
    if not scored_papers:
        return []

    if batch and len(scored_papers) > 1:
        summarized = _summarize_in_batch(
            scored_papers,
            llm_client,
            temperature=temperature,
        )
    else:
        summarized = _summarize_individually(
            scored_papers,
            llm_client,
            temperature=temperature,
        )

    log_event(
        logger,
        logging.INFO,
        "summarization_complete",
        input_count=len(scored_papers),
        summarized_count=len(summarized),
    )
    return summarized


def _summarize_individually(
    scored_papers: list[ScoredPaper],
    llm_client: LLMClient,
    *,
    temperature: float,
) -> list[SummarizedPaper]:
    summarized: list[SummarizedPaper] = []
    for item in scored_papers:
        prompt = _build_summarization_prompt(item)
        try:
            raw_summary = llm_client.complete(
                prompt,
                system=_SUMMARIZE_SYSTEM_PROMPT,
                temperature=temperature,
            )
            summary_pt = raw_summary.strip()
            if not summary_pt:
                raise ValueError("LLM returned an empty summary.")
        except Exception as exc:
            log_event(
                logger,
                logging.ERROR,
                "paper_summarization_failed",
                arxiv_id=item.paper.arxiv_id,
                error=_format_error(exc),
            )
            continue

        summarized.append(
            SummarizedPaper(
                paper=item.paper,
                score=item.score,
                reason=item.reason,
                summary_pt=summary_pt,
            )
        )
    return summarized


def _summarize_in_batch(
    scored_papers: list[ScoredPaper],
    llm_client: LLMClient,
    *,
    temperature: float,
) -> list[SummarizedPaper]:
    prompt = _build_batch_summarization_prompt(scored_papers)
    try:
        raw_response = llm_client.complete(
            prompt,
            system=_BATCH_SUMMARIZE_SYSTEM_PROMPT,
            temperature=temperature,
        )
    except httpx.HTTPStatusError as exc:
        log_event(
            logger,
            logging.ERROR,
            "batch_summarization_failed",
            input_count=len(scored_papers),
            error=_format_error(exc),
        )
        return []
    except Exception as exc:
        log_event(
            logger,
            logging.WARNING,
            "batch_summarization_fallback_to_single",
            input_count=len(scored_papers),
            error=str(exc),
        )
        return _summarize_individually(scored_papers, llm_client, temperature=temperature)

    try:
        parsed = _parse_batch_summarization_response(raw_response)
    except Exception as exc:
        log_event(
            logger,
            logging.WARNING,
            "batch_summarization_parse_failed",
            input_count=len(scored_papers),
            error=str(exc),
        )
        return _summarize_individually(scored_papers, llm_client, temperature=temperature)

    summarized: list[SummarizedPaper] = []
    missing: list[ScoredPaper] = []
    for item in scored_papers:
        summary_pt = parsed.get(normalize_arxiv_id(item.paper.arxiv_id))
        if summary_pt:
            summarized.append(
                SummarizedPaper(
                    paper=item.paper,
                    score=item.score,
                    reason=item.reason,
                    summary_pt=summary_pt,
                )
            )
        else:
            missing.append(item)

    if missing:
        summarized.extend(
            _summarize_individually(missing, llm_client, temperature=temperature)
        )
    return summarized


def _build_summarization_prompt(item: ScoredPaper) -> str:
    return (
        f"Título do artigo: {item.paper.title}\n"
        f"Resumo original (abstract):\n{item.paper.abstract}\n\n"
        "Resuma este artigo em português (PT-BR) em 3 a 4 linhas diretas, "
        "cobrindo o problema, a abordagem proposta e o resultado principal."
    )


def _build_batch_summarization_prompt(items: list[ScoredPaper]) -> str:
    blocks = []
    for item in items:
        blocks.append(
            f"- arxiv_id: {item.paper.arxiv_id}\n"
            f"  title: {item.paper.title}\n"
            f"  abstract: {item.paper.abstract}"
        )
    joined = "\n\n".join(blocks)
    return (
        f"Artigos selecionados:\n{joined}\n\n"
        "Resuma cada artigo em português (PT-BR) em 3 a 4 linhas diretas cobrindo o problema, "
        "a abordagem proposta e o resultado principal.\n"
        'Retorne APENAS um array JSON: [{"arxiv_id": "<id>", "summary_pt": "<resumo>"}]'
    )


def _strip_markdown_fences(raw_text: str) -> str:
    text = raw_text.strip()
    match = _CODE_FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text


def _parse_batch_summarization_response(raw_text: str) -> dict[str, str]:
    cleaned = _strip_markdown_fences(raw_text)
    payload: Any = json.loads(cleaned)
    if isinstance(payload, dict):
        for key in ("summaries", "results", "papers"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
        else:
            list_values = [val for val in payload.values() if isinstance(val, list)]
            if list_values:
                payload = list_values[0]

    if not isinstance(payload, list):
        raise ValueError("LLM batch summarization response must be a JSON array.")

    summaries: dict[str, str] = {}
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        raw_id = entry.get("arxiv_id") or entry.get("id")
        if not raw_id:
            continue
        arxiv_id = normalize_arxiv_id(str(raw_id))
        summary_pt = str(entry.get("summary_pt") or entry.get("summary") or "").strip()
        if arxiv_id and summary_pt:
            summaries[arxiv_id] = summary_pt
    return summaries
