"""PT-BR paper summarization using an LLMClient."""

from __future__ import annotations

import logging

from paperbot.llm.base import LLMClient
from paperbot.logging_utils import get_logger, log_event
from paperbot.models import ScoredPaper, SummarizedPaper

logger = get_logger(__name__)

# Note: keep prompts free of scoring keywords like "score" or "nota" so test
# doubles routing by prompt keywords cleanly distinguish summarization calls.
_SUMMARIZE_SYSTEM_PROMPT = (
    "Você é um assistente científico especializado em resumir artigos em português do Brasil (PT-BR). "
    "Escreva um resumo claro e objetivo em exatamente 3 ou 4 linhas (uma frase por linha, sem marcadores), "
    "cobrindo: (1) qual problema é abordado, (2) qual abordagem ou método é proposto e "
    "(3) qual resultado principal foi alcançado."
)


def summarize_papers(
    scored_papers: list[ScoredPaper],
    llm_client: LLMClient,
    *,
    temperature: float = 0.2,
) -> list[SummarizedPaper]:
    """Generate 3-4 line PT-BR summaries for scored papers with per-paper isolation."""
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
                error=str(exc),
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

    log_event(
        logger,
        logging.INFO,
        "summarization_complete",
        input_count=len(scored_papers),
        summarized_count=len(summarized),
    )
    return summarized


def _build_summarization_prompt(item: ScoredPaper) -> str:
    return (
        f"Título do artigo: {item.paper.title}\n"
        f"Resumo original (abstract):\n{item.paper.abstract}\n\n"
        "Resuma este artigo em português (PT-BR) em 3 a 4 linhas diretas, "
        "cobrindo o problema, a abordagem proposta e o resultado principal."
    )
