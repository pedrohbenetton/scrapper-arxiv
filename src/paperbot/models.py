"""Core domain and configuration dataclasses for PaperBot."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

_PREFIX_RE = re.compile(
    r"^(?:https?://arxiv\.org/(?:abs|pdf)/|oai:arXiv\.org:|arXiv:)",
    re.IGNORECASE,
)
_VERSION_RE = re.compile(r"v\d+$", re.IGNORECASE)


def normalize_arxiv_id(raw_id: str) -> str:
    """Normalize an arXiv identifier or URL to its canonical versionless ID.

    Examples:
        - "http://arxiv.org/abs/2501.01234v2" -> "2501.01234"
        - "https://arxiv.org/pdf/2501.01234v1.pdf" -> "2501.01234"
        - "https://arxiv.org/abs/hep-th/9901001v2" -> "hep-th/9901001"
    """
    cleaned = raw_id.strip()
    cleaned = cleaned.split("?", 1)[0].split("#", 1)[0]
    cleaned = _PREFIX_RE.sub("", cleaned).strip("/")
    if cleaned.lower().endswith(".pdf"):
        cleaned = cleaned[:-4]
    cleaned = _VERSION_RE.sub("", cleaned)
    return cleaned


@dataclass(slots=True)
class Paper:
    """Normalized scientific paper metadata returned by a Source."""

    arxiv_id: str
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    published_at: datetime
    abs_url: str
    pdf_url: str
    source: str = "arxiv"
    raw_id: str | None = None


@dataclass(slots=True)
class ScoredPaper:
    """Paper evaluated for relevance against the user's interest profile."""

    paper: Paper
    score: float
    reason: str


@dataclass(slots=True)
class SummarizedPaper:
    """Relevant paper enriched with a PT-BR summary."""

    paper: Paper
    score: float
    reason: str
    summary_pt: str


@dataclass(slots=True)
class ArxivSourceConfig:
    """Configuration for the arXiv source."""

    enabled: bool = True
    categories: list[str] = field(
        default_factory=lambda: ["cs.LG", "cs.AI", "cs.CL", "stat.ML"]
    )
    max_results_per_category: int = 25
    request_interval_seconds: float = 3.0


@dataclass(slots=True)
class SourcesConfig:
    """Configuration container for all paper sources."""

    arxiv: ArxivSourceConfig = field(default_factory=ArxivSourceConfig)


@dataclass(slots=True)
class FilterConfig:
    """Pre-filter and LLM ranking thresholds."""

    include_keywords: list[str] = field(default_factory=list)
    exclude_keywords: list[str] = field(default_factory=list)
    min_score: float = 7.0
    max_per_day: int = 5
    batch_size: int = 1


@dataclass(slots=True)
class LLMConfig:
    """LLM provider configuration."""

    provider: str = "gemini"
    model: str = "gemini-flash-lite-latest"
    temperature: float = 0.2
    base_url: str | None = None
    request_interval_seconds: float = 0.0


@dataclass(slots=True)
class NotifierConfig:
    """Notification delivery configuration."""

    provider: str = "callmebot"
    mode: str = "digest"


@dataclass(slots=True)
class StorageConfig:
    """SQLite persistence configuration."""

    db_path: str = "data/paperbot.db"


@dataclass(slots=True)
class AppConfig:
    """Root application configuration loaded from config.yaml."""

    sources: SourcesConfig = field(default_factory=SourcesConfig)
    interests_file: str = "interests.md"
    filter: FilterConfig = field(default_factory=FilterConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    notifier: NotifierConfig = field(default_factory=NotifierConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
