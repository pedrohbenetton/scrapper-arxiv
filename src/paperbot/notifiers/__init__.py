"""Notifier implementations, fault-isolated chunk delivery, and factory."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence

from paperbot.logging_utils import get_logger, log_event
from paperbot.models import NotifierConfig
from paperbot.notifiers.base import Notifier


def deliver_chunks_with_isolation(
    provider: str,
    messages: Sequence[str],
    send_one: Callable[[str], None],
) -> None:
    """Deliver message chunks with per-chunk fault isolation.

    Logs and skips individual chunk failures so remaining chunks can still be
    delivered. Raises ``RuntimeError`` only if every chunk fails.
    """
    if not messages:
        return

    logger = get_logger(f"paperbot.notifiers.{provider}")
    failures = 0
    last_exc: Exception | None = None
    total = len(messages)

    for idx, message in enumerate(messages):
        try:
            send_one(message)
        except Exception as exc:  # noqa: BLE001 - isolate per-chunk delivery errors
            failures += 1
            last_exc = exc
            log_event(
                logger,
                logging.ERROR,
                "notifier_chunk_failed",
                provider=provider,
                chunk_index=idx,
                total_chunks=total,
                error=str(exc),
            )

    if failures == total:
        log_event(
            logger,
            logging.ERROR,
            "notifier_all_chunks_failed",
            provider=provider,
            total_chunks=total,
        )
        raise RuntimeError(
            f"All {total} message(s) failed for notifier {provider!r}: {last_exc}"
        ) from last_exc


from paperbot.notifiers.callmebot import CallMeBotNotifier  # noqa: E402
from paperbot.notifiers.evolution import EvolutionAPINotifier  # noqa: E402
from paperbot.notifiers.telegram import TelegramNotifier  # noqa: E402
from paperbot.notifiers.whatsapp_cloud import WhatsAppCloudNotifier  # noqa: E402

__all__ = [
    "CallMeBotNotifier",
    "EvolutionAPINotifier",
    "Notifier",
    "TelegramNotifier",
    "WhatsAppCloudNotifier",
    "create_notifier",
    "deliver_chunks_with_isolation",
]


def _require_env(var_name: str) -> str:
    value = os.environ.get(var_name, "").strip()
    if not value:
        raise ValueError(f"Missing required environment variable: {var_name}")
    return value


def create_notifier(config: NotifierConfig) -> Notifier:
    """Instantiate a configured Notifier using environment credentials."""
    provider = config.provider.strip().lower()
    if provider == "callmebot":
        return CallMeBotNotifier(
            phone=_require_env("CALLMEBOT_PHONE"),
            apikey=_require_env("CALLMEBOT_APIKEY"),
        )
    if provider == "evolution_api":
        return EvolutionAPINotifier(
            base_url=_require_env("EVOLUTION_BASE_URL"),
            apikey=_require_env("EVOLUTION_APIKEY"),
            instance=_require_env("EVOLUTION_INSTANCE"),
            to=_require_env("EVOLUTION_TO"),
        )
    if provider == "whatsapp_cloud_api":
        template = os.environ.get("WHATSAPP_CLOUD_TEMPLATE", "").strip() or None
        return WhatsAppCloudNotifier(
            token=_require_env("WHATSAPP_CLOUD_TOKEN"),
            phone_number_id=_require_env("WHATSAPP_CLOUD_PHONE_NUMBER_ID"),
            to=_require_env("WHATSAPP_CLOUD_TO"),
            template=template,
        )
    if provider == "telegram":
        return TelegramNotifier(
            bot_token=_require_env("TELEGRAM_BOT_TOKEN"),
            chat_id=_require_env("TELEGRAM_CHAT_ID"),
        )
    raise ValueError(f"Unsupported notifier provider: {config.provider!r}")
