"""Abstract base class for pluggable paper sources."""

from __future__ import annotations

from abc import ABC, abstractmethod

from paperbot.models import Paper


class Source(ABC):
    """Interface implemented by every paper collection source."""

    name: str = "base"

    @abstractmethod
    def fetch(self, categories: list[str], max_results: int) -> list[Paper]:
        """Fetch recent papers for the given categories."""
