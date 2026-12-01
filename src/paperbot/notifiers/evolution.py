"""Evolution API WhatsApp notifier implementation."""

from __future__ import annotations

import time
from collections.abc import Callable

import httpx

from paperbot.http import request_with_retry
from paperbot.notifiers import deliver_chunks_with_isolation
from paperbot.notifiers.base import Notifier


class EvolutionAPINotifier(Notifier):
    """Send WhatsApp messages via a self-hosted Evolution API instance."""

    name = "evolution_api"
    max_chars = 4096

    def __init__(
        self,
        base_url: str,
        apikey: str,
        instance: str,
        to: str,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not base_url.strip():
            raise ValueError("Evolution API base_url must not be empty.")
        if not apikey.strip():
            raise ValueError("Evolution API apikey must not be empty.")
        if not instance.strip():
            raise ValueError("Evolution API instance must not be empty.")
        if not to.strip():
            raise ValueError("Evolution API recipient 'to' must not be empty.")
        self.base_url = base_url.strip().rstrip("/")
        self.apikey = apikey.strip()
        self.instance = instance.strip()
        self.to = to.strip()
        self._client = client
        self._sleep_fn = sleep_fn

    def send(self, messages: list[str]) -> None:
        """Send pre-chunked messages via Evolution API."""
        if not messages:
            return

        endpoint = f"{self.base_url}/message/sendText/{self.instance}"
        headers = {"apikey": self.apikey}

        def _deliver(client: httpx.Client) -> None:
            def _send_one(text: str) -> None:
                request_with_retry(
                    client,
                    "POST",
                    endpoint,
                    headers=headers,
                    json={"number": self.to, "text": text},
                    sleep_fn=self._sleep_fn,
                )

            deliver_chunks_with_isolation(self.name, messages, _send_one)

        if self._client is not None:
            _deliver(self._client)
        else:
            with httpx.Client(timeout=30.0) as client:
                _deliver(client)
