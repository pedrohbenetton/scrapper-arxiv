"""End-to-end PaperBot pipeline orchestration and CLI entrypoint."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from paperbot.config import load_config
from paperbot.filter import prefilter_papers, score_and_rank_papers
from paperbot.formatting import format_papers
from paperbot.llm import create_llm_client
from paperbot.llm.base import LLMClient
from paperbot.logging_utils import get_logger, log_event
from paperbot.models import AppConfig, Paper, SummarizedPaper
from paperbot.notifiers import create_notifier
from paperbot.notifiers.base import Notifier
from paperbot.sources.arxiv import ArxivSource
from paperbot.sources.base import Source
from paperbot.storage import Storage
from paperbot.summarizer import summarize_papers

_PROVIDER_MAX_CHARS: dict[str, int] = {
    "callmebot": 1500,
    "evolution_api": 4096,
    "whatsapp_cloud_api": 4096,
    "telegram": 4096,
}


def _fetch_papers(
    config: AppConfig,
    source: Source | None,
    logger: logging.Logger,
) -> list[Paper]:
    if source is not None:
        return source.fetch(
            config.sources.arxiv.categories,
            config.sources.arxiv.max_results_per_category,
        )
    if not config.sources.arxiv.enabled:
        log_event(logger, logging.INFO, "source_disabled", source="arxiv")
        return []
    arxiv_source = ArxivSource(
        request_interval_seconds=config.sources.arxiv.request_interval_seconds
    )
    return arxiv_source.fetch(
        config.sources.arxiv.categories,
        config.sources.arxiv.max_results_per_category,
    )


def run_pipeline(
    config: AppConfig,
    *,
    dry_run: bool = False,
    source: Source | None = None,
    llm_client: LLMClient | None = None,
    notifier: Notifier | None = None,
) -> list[SummarizedPaper]:
    """Execute the PaperBot pipeline and return summarized papers processed."""
    logger = get_logger("paperbot.main")
    log_event(
        logger,
        logging.INFO,
        "pipeline_started",
        dry_run=dry_run,
        categories=config.sources.arxiv.categories,
        notifier_provider=config.notifier.provider,
        notifier_mode=config.notifier.mode,
    )

    interests_path = Path(config.interests_file)
    interests = interests_path.read_text(encoding="utf-8")

    fetched = _fetch_papers(config, source, logger)
    log_event(logger, logging.INFO, "papers_fetched", count=len(fetched))
    if not fetched:
        log_event(logger, logging.INFO, "pipeline_finished", reason="no_papers_fetched")
        return []

    with Storage(config.storage.db_path) as storage:
        storage.init_db()
        unprocessed = storage.filter_unprocessed(fetched)
        log_event(
            logger,
            logging.INFO,
            "papers_deduplicated",
            fetched=len(fetched),
            unprocessed=len(unprocessed),
        )
        if not unprocessed:
            log_event(
                logger,
                logging.INFO,
                "pipeline_finished",
                reason="no_unprocessed_papers",
            )
            return []

        prefiltered = prefilter_papers(unprocessed, config.filter)
        log_event(logger, logging.INFO, "papers_prefiltered", count=len(prefiltered))
        if not prefiltered:
            log_event(
                logger,
                logging.INFO,
                "pipeline_finished",
                reason="no_prefiltered_papers",
            )
            return []

        active_llm = llm_client if llm_client is not None else create_llm_client(config.llm)
        scored = score_and_rank_papers(
            prefiltered,
            interests,
            active_llm,
            config.filter,
            temperature=config.llm.temperature,
        )
        log_event(logger, logging.INFO, "papers_scored", selected=len(scored))
        if not scored:
            log_event(
                logger,
                logging.INFO,
                "pipeline_finished",
                reason="no_relevant_papers",
            )
            return []

        summarized = summarize_papers(
            scored,
            active_llm,
            temperature=config.llm.temperature,
            batch=config.filter.batch_size > 1,
        )
        log_event(logger, logging.INFO, "papers_summarized", count=len(summarized))
        if not summarized:
            log_event(
                logger,
                logging.INFO,
                "pipeline_finished",
                reason="no_summarized_papers",
            )
            return []

        active_notifier: Notifier | None = notifier
        if active_notifier is not None:
            max_chars = active_notifier.max_chars
        elif dry_run:
            max_chars = _PROVIDER_MAX_CHARS.get(
                config.notifier.provider.strip().lower(), 4096
            )
        else:
            active_notifier = create_notifier(config.notifier)
            max_chars = active_notifier.max_chars

        messages = format_papers(
            summarized,
            mode=config.notifier.mode,
            max_chars=max_chars,
        )
        log_event(
            logger,
            logging.INFO,
            "messages_formatted",
            chunks=len(messages),
            mode=config.notifier.mode,
            max_chars=max_chars,
        )

        if dry_run:
            for idx, message in enumerate(messages):
                if idx > 0:
                    print("\n---\n")
                print(message)
            log_event(
                logger,
                logging.INFO,
                "pipeline_finished",
                dry_run=True,
                summarized=len(summarized),
                chunks=len(messages),
            )
            return summarized

        assert active_notifier is not None
        active_notifier.send(messages)
        storage.mark_processed(summarized)
        log_event(
            logger,
            logging.INFO,
            "pipeline_finished",
            dry_run=False,
            delivered=len(summarized),
            chunks=len(messages),
        )
        return summarized


def _resolve_interests_path(config: AppConfig, config_path: str | Path) -> AppConfig:
    """Resolve relative ``interests_file`` against config directory if missing in CWD."""
    interests_path = Path(config.interests_file)
    if not interests_path.is_absolute() and not interests_path.exists():
        candidate = Path(config_path).resolve().parent / interests_path
        if candidate.exists():
            config.interests_file = str(candidate)
    return config


def cli(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for PaperBot."""
    parser = argparse.ArgumentParser(
        prog="paperbot",
        description="Monitor, filter, summarize (PT-BR), and deliver arXiv papers.",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print formatted messages to stdout without sending or updating SQLite.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    logger = get_logger("paperbot.main")
    try:
        config = load_config(args.config)
        _resolve_interests_path(config, args.config)
        run_pipeline(config, dry_run=args.dry_run)
    except Exception as exc:  # noqa: BLE001 - top-level CLI error boundary
        log_event(logger, logging.ERROR, "pipeline_failed", error=str(exc))
        print(f"paperbot error: {exc}", file=sys.stderr)
        return 1
    return 0
