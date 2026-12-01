"""Abstract base class for pluggable message notifiers."""

from __future__ import annotations

from abc import ABC, abstractmethod


class Notifier(ABC):
    """Interface implemented by every notification provider."""

    name: str
    max_chars: int

    @abstractmethod
    def send(self, messages: list[str]) -> None:
        """Deliver one or more pre-chunked messages."""
