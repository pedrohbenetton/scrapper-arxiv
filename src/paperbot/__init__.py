"""PaperBot package exports."""

from paperbot.llm.base import LLMClient
from paperbot.models import (
    AppConfig,
    ArxivSourceConfig,
    FilterConfig,
    LLMConfig,
    NotifierConfig,
    Paper,
    ScoredPaper,
    SourcesConfig,
    StorageConfig,
    SummarizedPaper,
    normalize_arxiv_id,
)
from paperbot.notifiers.base import Notifier
from paperbot.sources.base import Source

__version__ = "0.1.0"

__all__ = [
    "AppConfig",
    "ArxivSourceConfig",
    "FilterConfig",
    "LLMClient",
    "LLMConfig",
    "Notifier",
    "NotifierConfig",
    "Paper",
    "ScoredPaper",
    "Source",
    "SourcesConfig",
    "StorageConfig",
    "SummarizedPaper",
    "__version__",
    "normalize_arxiv_id",
]
