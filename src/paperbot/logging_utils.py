"""Structured JSON logging utilities for PaperBot."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


class _JsonFormatter(logging.Formatter):
    """Format log records as single-line UTC JSON objects."""

    _paperbot_json = True

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", None) or record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        if record.exc_info and not payload.get("exc_info"):
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def get_logger(name: str) -> logging.Logger:
    """Return a logger configured for single-line structured JSON output."""
    logger = logging.getLogger(name)
    if logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)
    logger.propagate = False

    has_json_handler = any(
        getattr(handler.formatter, "_paperbot_json", False)
        for handler in logger.handlers
    )
    if not has_json_handler:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_JsonFormatter())
        logger.addHandler(handler)

    return logger


def _resolve_level(level: int | str) -> int:
    if isinstance(level, int):
        return level
    mapping = logging.getLevelNamesMapping()
    resolved = mapping.get(level.upper())
    if resolved is None:
        raise ValueError(f"Invalid log level: {level!r}")
    return resolved


def log_event(
    logger: logging.Logger,
    level: int | str,
    event: str,
    **fields: Any,
) -> None:
    """Emit a structured JSON log event with arbitrary keyword fields."""
    numeric_level = _resolve_level(level)
    logger.log(
        numeric_level,
        event,
        extra={"event": event, "fields": fields},
    )
