"""Tests for paperbot.filter and paperbot.summarizer."""

from __future__ import annotations

from datetime import datetime, timezone

from paperbot.filter import prefilter_papers, score_and_rank_papers
from paperbot.llm.base import LLMClient
from paperbot.models import FilterConfig, Paper, ScoredPaper
from paperbot.summarizer import summarize_papers


def _make_paper(
    arxiv_id: str,
    title: str,
    abstract: str,
    published_day: int = 10,
) -> Paper:
    return Paper(
        arxiv_id=arxiv_id,
        title=title,
        abstract=abstract,
        authors=["Ana Silva", "Bruno Souza"],
        categories=["cs.LG"],
        published_at=datetime(2025, 1, published_day, 12, 0, tzinfo=timezone.utc),
        abs_url=f"https://arxiv.org/abs/{arxiv_id}",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
    )


class FakeLLMClient(LLMClient):
    """Deterministic mock LLMClient mapping prompt substrings to responses or errors."""

    def __init__(self, responder) -> None:
        self._responder = responder
        self.calls: list[dict] = []

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        self.calls.append(
            {"prompt": prompt, "system": system, "temperature": temperature}
        )
        return self._responder(prompt, system, temperature)


def test_prefilter_include_and_exclude_keywords() -> None:
    p_agent = _make_paper("2501.00001", "LLM Agent Planning", "Tool use with memory.")
    p_quant = _make_paper("2501.00002", "4-bit Quantization", "Fast inference.")
    p_survey = _make_paper("2501.00003", "A Survey on LLM Agents", "Comprehensive survey.")
    p_physics = _make_paper("2501.00004", "Quantum Gravity", "String dualities.")

    # Empty include_keywords lets papers pass unless excluded.
    cfg_open = FilterConfig(include_keywords=[], exclude_keywords=["survey"])
    passed_open = prefilter_papers([p_agent, p_quant, p_survey, p_physics], cfg_open)
    assert [p.arxiv_id for p in passed_open] == ["2501.00001", "2501.00002", "2501.00004"]

    # Case-insensitive include_keywords + exclude_keywords (exclude takes precedence).
    cfg_strict = FilterConfig(
        include_keywords=["AGENT", "quantization"],
        exclude_keywords=["SURVEY"],
    )
    passed_strict = prefilter_papers([p_agent, p_quant, p_survey, p_physics], cfg_strict)
    assert [p.arxiv_id for p in passed_strict] == ["2501.00001", "2501.00002"]


def test_score_and_rank_parses_fenced_json_filters_sorts_and_caps() -> None:
    papers = [
        _make_paper("2501.00001", "Low Paper", "Irrelevant topic", published_day=15),
        _make_paper("2501.00002", "Good Agent Paper", "Tool-use agents", published_day=10),
        _make_paper("2501.00003", "Great RAG Paper", "Hybrid retrieval", published_day=11),
        _make_paper("2501.00004", "Top Reasoning Paper", "Multi-step reasoning", published_day=12),
    ]

    def responder(prompt: str, system: str | None, temperature: float) -> str:
        if "Low Paper" in prompt:
            return '{"score": 5.5, "reason": "Fora do foco principal."}'
        if "Good Agent Paper" in prompt:
            return '```json\n{"score": 7.5, "reason": "Bom foco em agentes."}\n```'
        if "Great RAG Paper" in prompt:
            return '```\n{"score": 8.5, "reason": "Excelente abordagem de RAG."}\n```'
        if "Top Reasoning Paper" in prompt:
            return '{"score": 9.5, "reason": "Muito alinhado a raciocinio."}'
        raise AssertionError(f"Unexpected prompt: {prompt}")

    llm = FakeLLMClient(responder)
    cfg = FilterConfig(min_score=7.0, max_per_day=2)

    ranked = score_and_rank_papers(papers, "Agentes LLM e RAG", llm, cfg)

    assert len(ranked) == 2
    assert [sp.paper.arxiv_id for sp in ranked] == ["2501.00004", "2501.00003"]
    assert ranked[0].score == 9.5
    assert ranked[0].reason == "Muito alinhado a raciocinio."
    assert ranked[1].score == 8.5


def test_score_and_rank_skips_malformed_json_and_exceptions() -> None:
    papers = [
        _make_paper("2501.00001", "Broken JSON Paper", "Abstract A"),
        _make_paper("2501.00002", "Raising Error Paper", "Abstract B"),
        _make_paper("2501.00003", "Valid Paper", "Abstract C"),
    ]

    def responder(prompt: str, system: str | None, temperature: float) -> str:
        if "Broken JSON Paper" in prompt:
            return "Here is my evaluation: score is maybe 8"
        if "Raising Error Paper" in prompt:
            raise RuntimeError("LLM API timeout")
        return '{"score": 8.0, "reason": "Alinhado ao perfil."}'

    llm = FakeLLMClient(responder)
    cfg = FilterConfig(min_score=7.0, max_per_day=5)

    ranked = score_and_rank_papers(papers, "LLM interests", llm, cfg)
    assert len(ranked) == 1
    assert ranked[0].paper.arxiv_id == "2501.00003"
    assert ranked[0].score == 8.0


def test_summarize_papers_produces_pt_br_summary_and_isolates_failures() -> None:
    scored = [
        ScoredPaper(
            paper=_make_paper("2501.00010", "Agent Memory", "Long-term memory for agents."),
            score=9.0,
            reason="Forte relevancia para memoria de agentes.",
        ),
        ScoredPaper(
            paper=_make_paper("2501.00011", "Failing Summary", "Will raise error."),
            score=8.0,
            reason="Relevante.",
        ),
    ]

    def responder(prompt: str, system: str | None, temperature: float) -> str:
        if "Failing Summary" in prompt:
            raise ValueError("Transient LLM failure")
        return (
            "O artigo aborda a falta de memoria persistente em agentes LLM.\n"
            "Os autores propoem um indice episodico hierarquico com recuperacao hibrida.\n"
            "Nos experimentos, a abordagem eleva a taxa de sucesso em tarefas longas em 22%."
        )

    llm = FakeLLMClient(responder)
    summarized = summarize_papers(scored, llm, temperature=0.2)

    assert len(summarized) == 1
    item = summarized[0]
    assert item.paper.arxiv_id == "2501.00010"
    assert item.score == 9.0
    assert item.reason == "Forte relevancia para memoria de agentes."
    assert len(item.summary_pt.splitlines()) == 3
    assert "Agent Memory" in llm.calls[0]["prompt"]


def test_batch_scoring_and_batch_summarization() -> None:
    papers = [
        _make_paper("2501.00001", "Paper 1", "Abstract 1", published_day=10),
        _make_paper("2501.00002", "Paper 2", "Abstract 2", published_day=11),
        _make_paper("2501.00003", "Paper 3", "Abstract 3", published_day=12),
        _make_paper("2501.00004", "Paper 4", "Abstract 4", published_day=13),
    ]

    def score_responder(prompt: str, system: str | None, temperature: float) -> str:
        if "2501.00001" in prompt:
            return (
                '```json\n'
                '['
                '{"arxiv_id": "2501.00001", "score": 5.0, "reason": "Baixo interesse."},'
                '{"arxiv_id": "2501.00002", "score": 8.5, "reason": "Bom foco em RecSys."}'
                ']\n'
                '```'
            )
        return (
            '['
            '{"arxiv_id": "2501.00003", "score": "invalid", "reason": "Ignorado."},'
            '{"arxiv_id": "2501.00004", "score": 9.2, "reason": "Top paper em agentes."}'
            ']'
        )

    score_llm = FakeLLMClient(score_responder)
    cfg = FilterConfig(min_score=7.0, max_per_day=5, batch_size=2)
    ranked = score_and_rank_papers(papers, "RecSys e agentes", score_llm, cfg)

    assert len(score_llm.calls) == 2
    assert [sp.paper.arxiv_id for sp in ranked] == ["2501.00004", "2501.00002"]
    assert ranked[0].score == 9.2
    assert ranked[1].reason == "Bom foco em RecSys."

    def summary_responder(prompt: str, system: str | None, temperature: float) -> str:
        return (
            '```json\n'
            '['
            '{"arxiv_id": "2501.00004", "summary_pt": "Linha 1.\\nLinha 2.\\nLinha 3."},'
            '{"arxiv_id": "2501.00002", "summary_pt": "Rec A.\\nRec B.\\nRec C."}'
            ']\n'
            '```'
        )

    summary_llm = FakeLLMClient(summary_responder)
    summarized = summarize_papers(ranked, summary_llm, temperature=0.2, batch=True)

    assert len(summary_llm.calls) == 1
    assert len(summarized) == 2
    assert summarized[0].paper.arxiv_id == "2501.00004"
    assert summarized[0].reason == "Top paper em agentes."
    assert summarized[0].summary_pt == "Linha 1.\nLinha 2.\nLinha 3."
    assert summarized[1].paper.arxiv_id == "2501.00002"
    assert summarized[1].summary_pt == "Rec A.\nRec B.\nRec C."
