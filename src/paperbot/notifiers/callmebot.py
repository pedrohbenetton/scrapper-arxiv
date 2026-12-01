"""CallMeBot WhatsApp notifier implementation."""

from __future__ import annotations

import time
from collections.abc import Callable

import httpx

from paperbot.http import request_with_retry
from paperbot.notifiers import deliver_chunks_with_isolation
from paperbot.notifiers.base import Notifier

_CALLMEBOT_URL = "https://api.callmebot.com/whatsapp.php"


class CallMeBotNotifier(Notifier):
    """Send WhatsApp notifications through the CallMeBot HTTP GET API."""

    name = "callmebot"
    max_chars = 1500

    def __init__(
        self,
        phone: str,
        apikey: str,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not phone.strip():
            raise ValueError("CallMeBot phone must not be empty.")
        if not apikey.strip():
            raise ValueError("CallMeBot apikey must not be empty.")
        self.phone = phone.strip()
        self.apikey = apikey.strip()
        self._client = client
        self._sleep_fn = sleep_fn

    def send(self, messages: list[str]) -> None:
        """Send pre-chunked messages via CallMeBot."""
        if not messages:
            return

        def _deliver(client: httpx.Client) -> None:
            def _send_one(text: str) -> None:
                request_with_retry(
                    client,
                    "GET",
                    _CALLMEBOT_URL,
                    params={
                        "phone": self.phone,
                        "text": text,
                        "apikey": self.apikey,
                    },
                    sleep_fn=self._sleep_fn,
                )

            deliver_chunks_with_isolation(self.name, messages, _send_one)

        if self._client is not None:
            _deliver(self._client)
        else:
            with httpx.Client(timeout=30.0) as client:
                _deliver(client)
