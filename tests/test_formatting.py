"""Tests for paperbot.formatting."""

from __future__ import annotations

from datetime import date, datetime, timezone

from paperbot.formatting import abbreviate_authors, format_papers
from paperbot.models import Paper, SummarizedPaper


def _make_summarized(
    arxiv_id: str,
    title: str,
    authors: list[str],
    score: float = 8.5,
    reason: str = "Muito relevante para agentes autonomos.",
    summary_pt: str = (
        "O trabalho investiga planejamento de longo prazo em agentes LLM.\n"
        "Propoe uma arvore de busca guiada por verificadores leves.\n"
        "Supera baselines em 19% no benchmark de execucao de ferramentas."
    ),
) -> SummarizedPaper:
    paper = Paper(
        arxiv_id=arxiv_id,
        title=title,
        abstract="Abstract text",
        authors=authors,
        categories=["cs.AI"],
        published_at=datetime(2025, 1, 14, 12, 0, tzinfo=timezone.utc),
        abs_url=f"https://arxiv.org/abs/{arxiv_id}",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
    )
    return SummarizedPaper(
        paper=paper,
        score=score,
        reason=reason,
        summary_pt=summary_pt,
    )


def test_abbreviate_authors() -> None:
    assert abbreviate_authors([]) == "Autor desconhecido"
    assert abbreviate_authors(["Ana Silva"]) == "A. Silva"
    assert abbreviate_authors(["Ana Silva", "Bruno Souza"]) == "A. Silva & B. Souza"
    assert (
        abbreviate_authors(["Ana Silva", "Bruno Souza", "Carla Dias"])
        == "A. Silva et al."
    )


def test_format_papers_digest_and_per_paper_modes() -> None:
    papers = [
        _make_summarized("2501.01234", "Agentic Planning", ["Ana Silva", "Bruno Souza", "Carla Dias"], score=9.0),
        _make_summarized("2501.05678", "Hybrid RAG", ["Diego Pereira"], score=8.0),
    ]

    digest_msgs = format_papers(
        papers, mode="digest", max_chars=4096, digest_date=date(2025, 1, 15)
    )
    assert len(digest_msgs) == 1
    msg = digest_msgs[0]
    assert len(msg) <= 4096
    assert "Agentic Planning" in msg
    assert "Hybrid RAG" in msg
    assert "A. Silva et al." in msg
    assert "D. Pereira" in msg
    assert "https://arxiv.org/abs/2501.01234" in msg
    assert "https://arxiv.org/pdf/2501.01234" in msg
    assert "https://arxiv.org/abs/2501.05678" in msg
    assert "https://arxiv.org/pdf/2501.05678" in msg
    assert "Muito relevante para agentes autonomos." in msg

    per_paper_msgs = format_papers(
        papers, mode="per_paper", max_chars=4096, digest_date=date(2025, 1, 15)
    )
    assert len(per_paper_msgs) == 2
    assert "Agentic Planning" in per_paper_msgs[0]
    assert "Hybrid RAG" not in per_paper_msgs[0]
    assert "Hybrid RAG" in per_paper_msgs[1]
    assert "https://arxiv.org/abs/2501.05678" in per_paper_msgs[1]
    assert "https://arxiv.org/pdf/2501.05678" in per_paper_msgs[1]


def test_chunking_respects_callmebot_limit_and_preserves_urls() -> None:
    long_summary = "\n".join(
        [
            "Linha 1: contexto detalhado sobre treinamento eficiente de modelos de linguagem em larga escala.",
            "Linha 2: arquitetura modular com roteamento esparso e quantizacao adaptativa de pesos.",
            "Linha 3: resultados experimentais mostram reducao de 40% em latencia sem perda de acuracia.",
        ]
    )
    papers = [
        _make_summarized(f"2501.0000{i}", f"Paper Title Number {i} on Efficient LLMs", ["Ana Silva", "Bruno Souza", "Carla Dias"], summary_pt=long_summary)
        for i in range(1, 6)
    ]

    chunks = format_papers(
        papers, mode="digest", max_chars=1500, digest_date=date(2025, 1, 15)
    )
    assert len(chunks) >= 2
    combined = "\n".join(chunks)
    for chunk in chunks:
        assert 0 < len(chunk) <= 1500

    for i in range(1, 6):
        assert f"https://arxiv.org/abs/2501.0000{i}" in combined
        assert f"https://arxiv.org/pdf/2501.0000{i}" in combined


def test_single_oversized_paper_splits_cleanly_without_breaking_urls() -> None:
    huge_summary = " ".join(["palavra"] * 90)
    paper = _make_summarized(
        "2501.99999",
        "Oversized Single Paper",
        ["Ana Silva"],
        summary_pt=huge_summary,
    )

    chunks = format_papers([paper], mode="per_paper", max_chars=300)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert 0 < len(chunk) <= 300

    combined = "\n".join(chunks)
    assert "https://arxiv.org/abs/2501.99999" in combined
    assert "https://arxiv.org/pdf/2501.99999" in combined
    assert format_papers([], mode="digest", max_chars=1500) == []
