"""Telegram Bot API notifier implementation."""

from __future__ import annotations

import time
from collections.abc import Callable

import httpx

from paperbot.http import request_with_retry
from paperbot.notifiers import deliver_chunks_with_isolation
from paperbot.notifiers.base import Notifier


class TelegramNotifier(Notifier):
    """Send notifications via the Telegram Bot API."""

    name = "telegram"
    max_chars = 4096

    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not bot_token.strip():
            raise ValueError("Telegram bot_token must not be empty.")
        if not chat_id.strip():
            raise ValueError("Telegram chat_id must not be empty.")
        self.bot_token = bot_token.strip()
        self.chat_id = chat_id.strip()
        self._client = client
        self._sleep_fn = sleep_fn

    def send(self, messages: list[str]) -> None:
        """Send pre-chunked messages via Telegram sendMessage."""
        if not messages:
            return

        endpoint = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"

        def _deliver(client: httpx.Client) -> None:
            def _send_one(text: str) -> None:
                request_with_retry(
                    client,
                    "POST",
                    endpoint,
                    json={
                        "chat_id": self.chat_id,
                        "text": text,
                        "disable_web_page_preview": False,
                    },
                    sleep_fn=self._sleep_fn,
                )

            deliver_chunks_with_isolation(self.name, messages, _send_one)

        if self._client is not None:
            _deliver(self._client)
        else:
            with httpx.Client(timeout=30.0) as client:
                _deliver(client)
