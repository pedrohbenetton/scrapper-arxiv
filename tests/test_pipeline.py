"""Tests for paperbot.config and end-to-end paperbot.main pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from paperbot.config import load_config
from paperbot.llm.base import LLMClient
from paperbot.main import cli, run_pipeline
from paperbot.models import (
    AppConfig,
    ArxivSourceConfig,
    FilterConfig,
    LLMConfig,
    NotifierConfig,
    Paper,
    SourcesConfig,
    StorageConfig,
)
from paperbot.notifiers.base import Notifier
from paperbot.sources.base import Source
from paperbot.storage import Storage


def _make_paper(arxiv_id: str, title: str, abstract: str) -> Paper:
    return Paper(
        arxiv_id=arxiv_id,
        title=title,
        abstract=abstract,
        authors=["Ana Silva", "Bruno Souza"],
        categories=["cs.LG"],
        published_at=datetime(2025, 1, 14, 12, 0, tzinfo=timezone.utc),
        abs_url=f"https://arxiv.org/abs/{arxiv_id}",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
    )


class StubSource(Source):
    name = "arxiv"

    def __init__(self, papers: list[Paper]) -> None:
        self._papers = papers
        self.calls: list[tuple[list[str], int]] = []

    def fetch(self, categories: list[str], max_results: int) -> list[Paper]:
        self.calls.append((list(categories), max_results))
        return list(self._papers)


class StubLLM(LLMClient):
    def __init__(self, fail_summary_for: str | None = None) -> None:
        self.fail_summary_for = fail_summary_for

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        # Scoring calls ask for JSON score/reason.
        if '"score"' in prompt or "score" in (system or "").lower() or "nota" in prompt.lower():
            if "Irrelevant" in prompt:
                return '{"score": 3.0, "reason": "Fora do interesse."}'
            if "Agent" in prompt:
                return '{"score": 9.0, "reason": "Muito relevante para agentes LLM."}'
            if "RAG" in prompt:
                return '{"score": 8.0, "reason": "Relevante para RAG."}'
            return '{"score": 7.5, "reason": "Relevante."}'

        # Summarization calls
        if self.fail_summary_for and self.fail_summary_for in prompt:
            raise RuntimeError("Summary generation error")
        return (
            "Problema: melhorar planejamento e recuperacao em LLMs.\n"
            "Abordagem: combina busca hibrida e verificacao passo a passo.\n"
            "Resultado: ganho de 20% em benchmarks publicos."
        )


class SpyNotifier(Notifier):
    name = "callmebot"
    max_chars = 1500

    def __init__(self) -> None:
        self.sent_batches: list[list[str]] = []

    def send(self, messages: list[str]) -> None:
        self.sent_batches.append(list(messages))


def _build_config(tmp_path: Path, *, mode: str = "digest") -> AppConfig:
    interests_path = tmp_path / "interests.md"
    interests_path.write_text("# Interests\n- LLM agents and RAG\n", encoding="utf-8")
    return AppConfig(
        sources=SourcesConfig(
            arxiv=ArxivSourceConfig(
                enabled=True,
                categories=["cs.LG", "cs.AI"],
                max_results_per_category=10,
                request_interval_seconds=3.0,
            )
        ),
        interests_file=str(interests_path),
        filter=FilterConfig(
            include_keywords=[],
            exclude_keywords=["survey"],
            min_score=7.0,
            max_per_day=5,
        ),
        llm=LLMConfig(provider="gemini", model="gemini-2.5-flash", temperature=0.2),
        notifier=NotifierConfig(provider="callmebot", mode=mode),
        storage=StorageConfig(db_path=str(tmp_path / "data" / "paperbot.db")),
    )


def test_load_config_reads_yaml_applies_defaults_and_preserves_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
sources:
  arxiv:
    categories: [cs.LG, cs.CL]
    max_results_per_category: 15
    request_interval_seconds: 3.5
interests_file: my_interests.md
filter:
  exclude_keywords: [survey]
  min_score: 8
  max_per_day: 3
notifier:
  provider: telegram
  mode: per_paper
storage:
  db_path: custom/papers.db
""".strip(),
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("TELEGRAM_BOT_TOKEN=from_dotenv\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "from_env")

    cfg = load_config(cfg_file)
    assert cfg.sources.arxiv.categories == ["cs.LG", "cs.CL"]
    assert cfg.sources.arxiv.max_results_per_category == 15
    assert cfg.sources.arxiv.request_interval_seconds == 3.5
    assert cfg.interests_file == "my_interests.md"
    assert cfg.filter.include_keywords == []
    assert cfg.filter.exclude_keywords == ["survey"]
    assert cfg.filter.min_score == 8
    assert cfg.filter.max_per_day == 3
    assert cfg.llm.provider == "gemini"
    assert cfg.notifier.provider == "telegram"
    assert cfg.notifier.mode == "per_paper"
    assert cfg.storage.db_path == "custom/papers.db"
    # Existing process env vars must not be overwritten by .env
    import os

    assert os.environ["TELEGRAM_BOT_TOKEN"] == "from_env"

    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("notifier:\n  mode: invalid_mode\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad_cfg)


def test_run_pipeline_end_to_end_and_dedup_on_second_run(tmp_path: Path) -> None:
    cfg = _build_config(tmp_path)
    papers = [
        _make_paper("2501.00001", "Already Processed", "Agent memory"),
        _make_paper("2501.00002", "Survey on Agents", "Survey paper"),  # excluded keyword
        _make_paper("2501.00003", "Irrelevant Biology", "Protein folding"),  # score 3.0 < 7
        _make_paper("2501.00004", "Agent Tool Planning", "Autonomous tool use"),  # score 9.0
        _make_paper("2501.00005", "Hybrid RAG Systems", "Dense + sparse RAG"),  # score 8.0
    ]

    with Storage(cfg.storage.db_path) as pre_storage:
        pre_storage.init_db()
        pre_storage.mark_processed([papers[0]])

    source = StubSource(papers)
    llm = StubLLM()
    notifier = SpyNotifier()

    results = run_pipeline(
        cfg,
        dry_run=False,
        source=source,
        llm_client=llm,
        notifier=notifier,
    )

    assert [r.paper.arxiv_id for r in results] == ["2501.00004", "2501.00005"]
    assert len(notifier.sent_batches) == 1
    sent_text = "\n".join(notifier.sent_batches[0])
    assert "Agent Tool Planning" in sent_text
    assert "Hybrid RAG Systems" in sent_text
    assert "https://arxiv.org/abs/2501.00004" in sent_text

    with Storage(cfg.storage.db_path) as check_storage:
        check_storage.init_db()
        assert check_storage.is_processed("2501.00004") is True
        assert check_storage.is_processed("2501.00005") is True
        assert check_storage.is_processed("2501.00003") is False

    # Re-running with same papers must send nothing.
    notifier2 = SpyNotifier()
    second_results = run_pipeline(
        cfg,
        dry_run=False,
        source=source,
        llm_client=llm,
        notifier=notifier2,
    )
    assert second_results == []
    assert notifier2.sent_batches == []


def test_dry_run_prints_to_stdout_without_sending_or_persisting(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _build_config(tmp_path)
    papers = [
        _make_paper("2501.00010", "Agent Verification", "Reliable tool-use agents"),
    ]
    source = StubSource(papers)
    llm = StubLLM()
    notifier = SpyNotifier()

    results = run_pipeline(
        cfg,
        dry_run=True,
        source=source,
        llm_client=llm,
        notifier=notifier,
    )

    captured = capsys.readouterr()
    assert len(results) == 1
    assert "Agent Verification" in captured.out
    assert "https://arxiv.org/abs/2501.00010" in captured.out
    assert notifier.sent_batches == []

    with Storage(cfg.storage.db_path) as check_storage:
        check_storage.init_db()
        assert check_storage.is_processed("2501.00010") is False


def test_pipeline_fault_isolation_on_partial_summarization_failure(tmp_path: Path) -> None:
    cfg = _build_config(tmp_path)
    papers = [
        _make_paper("2501.00020", "Agent Broken Summary", "Will fail summarization"),
        _make_paper("2501.00021", "RAG Working Summary", "Will succeed summarization"),
    ]
    source = StubSource(papers)
    llm = StubLLM(fail_summary_for="Agent Broken Summary")
    notifier = SpyNotifier()

    results = run_pipeline(
        cfg,
        dry_run=False,
        source=source,
        llm_client=llm,
        notifier=notifier,
    )

    assert [r.paper.arxiv_id for r in results] == ["2501.00021"]
    assert len(notifier.sent_batches) == 1

    with Storage(cfg.storage.db_path) as check_storage:
        check_storage.init_db()
        assert check_storage.is_processed("2501.00021") is True
        assert check_storage.is_processed("2501.00020") is False


def test_cli_dry_run_exits_zero_when_zero_papers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "config.yaml"
    interests_file = tmp_path / "interests.md"
    interests_file.write_text("LLM Agents", encoding="utf-8")
    cfg_file.write_text(
        f"""
sources:
  arxiv:
    enabled: false
interests_file: {interests_file.name}
storage:
  db_path: {(tmp_path / "empty.db").as_posix()}
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    exit_code = cli(["--config", str(cfg_file), "--dry-run"])
    assert exit_code == 0
