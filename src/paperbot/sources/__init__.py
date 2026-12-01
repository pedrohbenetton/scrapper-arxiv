"""Pluggable paper sources package."""

from __future__ import annotations

from paperbot.models import ArxivSourceConfig, SourcesConfig
from paperbot.sources.arxiv import ArxivSource
from paperbot.sources.base import Source

__all__ = ["ArxivSource", "Source", "create_source"]


def create_source(config: ArxivSourceConfig | SourcesConfig) -> Source:
    """Instantiate the configured paper source."""
    arxiv_cfg = config.arxiv if isinstance(config, SourcesConfig) else config
    return ArxivSource(
        request_interval_seconds=arxiv_cfg.request_interval_seconds,
    )
