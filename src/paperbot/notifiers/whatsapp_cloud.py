"""Meta WhatsApp Cloud API notifier implementation."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import httpx

from paperbot.http import request_with_retry
from paperbot.notifiers import deliver_chunks_with_isolation
from paperbot.notifiers.base import Notifier


class WhatsAppCloudNotifier(Notifier):
    """Send WhatsApp messages via Meta's official WhatsApp Cloud API."""

    name = "whatsapp_cloud_api"
    max_chars = 4096

    def __init__(
        self,
        token: str,
        phone_number_id: str,
        to: str,
        template: str | None = None,
        language_code: str = "pt_BR",
        api_version: str = "v21.0",
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not token.strip():
            raise ValueError("WhatsApp Cloud token must not be empty.")
        if not phone_number_id.strip():
            raise ValueError("WhatsApp Cloud phone_number_id must not be empty.")
        if not to.strip():
            raise ValueError("WhatsApp Cloud recipient 'to' must not be empty.")
        self.token = token.strip()
        self.phone_number_id = phone_number_id.strip()
        self.to = to.strip()
        self.template = template.strip() if template and template.strip() else None
        self.language_code = language_code.strip() or "pt_BR"
        self.api_version = api_version.strip() or "v21.0"
        self._client = client
        self._sleep_fn = sleep_fn

    def _build_payload(self, text: str) -> dict[str, Any]:
        if self.template:
            return {
                "messaging_product": "whatsapp",
                "to": self.to,
                "type": "template",
                "template": {
                    "name": self.template,
                    "language": {"code": self.language_code},
                    "components": [
                        {
                            "type": "body",
                            "parameters": [{"type": "text", "text": text}],
                        }
                    ],
                },
            }
        return {
            "messaging_product": "whatsapp",
            "to": self.to,
            "type": "text",
            "text": {"preview_url": True, "body": text},
        }

    def send(self, messages: list[str]) -> None:
        """Send pre-chunked messages via Meta WhatsApp Cloud API."""
        if not messages:
            return

        endpoint = (
            f"https://graph.facebook.com/{self.api_version}"
            f"/{self.phone_number_id}/messages"
        )
        headers = {"Authorization": f"Bearer {self.token}"}

        def _deliver(client: httpx.Client) -> None:
            def _send_one(text: str) -> None:
                request_with_retry(
                    client,
                    "POST",
                    endpoint,
                    headers=headers,
                    json=self._build_payload(text),
                    sleep_fn=self._sleep_fn,
                )

            deliver_chunks_with_isolation(self.name, messages, _send_one)

        if self._client is not None:
            _deliver(self._client)
        else:
            with httpx.Client(timeout=30.0) as client:
                _deliver(client)
