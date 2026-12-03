"""Configuration loading and validation for PaperBot."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from dotenv import find_dotenv, load_dotenv

from paperbot.models import (
    AppConfig,
    ArxivSourceConfig,
    FilterConfig,
    LLMConfig,
    NotifierConfig,
    SourcesConfig,
    StorageConfig,
)

_VALID_NOTIFIER_MODES = {"digest", "per_paper"}
_VALID_NOTIFIER_PROVIDERS = {
    "callmebot",
    "evolution_api",
    "whatsapp_cloud_api",
    "telegram",
}
_VALID_LLM_PROVIDERS = {"gemini", "openai", "anthropic", "openai_compat"}


def _as_dict(value: Any, section: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section '{section}' must be a mapping.")
    return value


def _as_str_list(value: Any, field_name: str, default: list[str]) -> list[str]:
    if value is None:
        return list(default)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"Configuration field '{field_name}' must be a list of strings.")
    return list(value)


def _load_env_files() -> None:
    cwd_env = Path.cwd() / ".env"
    if cwd_env.is_file():
        load_dotenv(dotenv_path=cwd_env, override=False)
        return
    discovered = find_dotenv(usecwd=True)
    if discovered:
        load_dotenv(dotenv_path=discovered, override=False)
    else:
        load_dotenv(override=False)


def load_config(config_path: str | Path = "config.yaml") -> AppConfig:
    """Load `.env` and parse/validate `config.yaml` into an `AppConfig`."""
    _load_env_files()

    path = Path(config_path)
    raw_text = path.read_text(encoding="utf-8")
    loaded = yaml.safe_load(raw_text)
    if loaded is None:
        raw: dict[str, Any] = {}
    elif isinstance(loaded, dict):
        raw = loaded
    else:
        raise ValueError("Root of config.yaml must be a mapping.")

    sources_raw = _as_dict(raw.get("sources"), "sources")
    arxiv_raw = _as_dict(sources_raw.get("arxiv"), "sources.arxiv")
    arxiv_defaults = ArxivSourceConfig()
    arxiv_cfg = ArxivSourceConfig(
        enabled=bool(arxiv_raw.get("enabled", arxiv_defaults.enabled)),
        categories=_as_str_list(
            arxiv_raw.get("categories"),
            "sources.arxiv.categories",
            arxiv_defaults.categories,
        ),
        max_results_per_category=int(
            arxiv_raw.get(
                "max_results_per_category",
                arxiv_defaults.max_results_per_category,
            )
        ),
        request_interval_seconds=float(
            arxiv_raw.get(
                "request_interval_seconds",
                arxiv_defaults.request_interval_seconds,
            )
        ),
    )

    filter_raw = _as_dict(raw.get("filter"), "filter")
    filter_defaults = FilterConfig()
    filter_cfg = FilterConfig(
        include_keywords=_as_str_list(
            filter_raw.get("include_keywords"),
            "filter.include_keywords",
            filter_defaults.include_keywords,
        ),
        exclude_keywords=_as_str_list(
            filter_raw.get("exclude_keywords"),
            "filter.exclude_keywords",
            filter_defaults.exclude_keywords,
        ),
        min_score=float(filter_raw.get("min_score", filter_defaults.min_score)),
        max_per_day=int(filter_raw.get("max_per_day", filter_defaults.max_per_day)),
        batch_size=int(filter_raw.get("batch_size", filter_defaults.batch_size)),
    )

    llm_raw = _as_dict(raw.get("llm"), "llm")
    llm_defaults = LLMConfig()
    base_url_raw = llm_raw.get("base_url", llm_defaults.base_url)
    llm_cfg = LLMConfig(
        provider=str(llm_raw.get("provider", llm_defaults.provider)),
        model=str(llm_raw.get("model", llm_defaults.model)),
        temperature=float(llm_raw.get("temperature", llm_defaults.temperature)),
        base_url=str(base_url_raw) if base_url_raw is not None else None,
        request_interval_seconds=float(
            llm_raw.get(
                "request_interval_seconds",
                llm_defaults.request_interval_seconds,
            )
        ),
    )

    notifier_raw = _as_dict(raw.get("notifier"), "notifier")
    notifier_defaults = NotifierConfig()
    notifier_cfg = NotifierConfig(
        provider=str(notifier_raw.get("provider", notifier_defaults.provider)),
        mode=str(notifier_raw.get("mode", notifier_defaults.mode)),
    )

    storage_raw = _as_dict(raw.get("storage"), "storage")
    storage_defaults = StorageConfig()
    storage_cfg = StorageConfig(
        db_path=str(storage_raw.get("db_path", storage_defaults.db_path)),
    )

    interests_file = str(raw.get("interests_file", "interests.md"))

    config = AppConfig(
        sources=SourcesConfig(arxiv=arxiv_cfg),
        interests_file=interests_file,
        filter=filter_cfg,
        llm=llm_cfg,
        notifier=notifier_cfg,
        storage=storage_cfg,
    )
    _validate_config(config)
    return config


def _validate_config(config: AppConfig) -> None:
    if config.notifier.mode not in _VALID_NOTIFIER_MODES:
        raise ValueError(
            f"Invalid notifier.mode {config.notifier.mode!r}; "
            f"expected one of {sorted(_VALID_NOTIFIER_MODES)}."
        )
    if config.notifier.provider not in _VALID_NOTIFIER_PROVIDERS:
        raise ValueError(
            f"Invalid notifier.provider {config.notifier.provider!r}; "
            f"expected one of {sorted(_VALID_NOTIFIER_PROVIDERS)}."
        )
    if config.llm.provider not in _VALID_LLM_PROVIDERS:
        raise ValueError(
            f"Invalid llm.provider {config.llm.provider!r}; "
            f"expected one of {sorted(_VALID_LLM_PROVIDERS)}."
        )
    if not (0.0 <= config.llm.temperature <= 2.0):
        raise ValueError("llm.temperature must be between 0.0 and 2.0.")
    if config.llm.request_interval_seconds < 0:
        raise ValueError("llm.request_interval_seconds must be >= 0.")
    if not (0.0 <= config.filter.min_score <= 10.0):
        raise ValueError("filter.min_score must be between 0 and 10.")
    if config.filter.max_per_day <= 0:
        raise ValueError("filter.max_per_day must be > 0.")
    if config.filter.batch_size < 1:
        raise ValueError("filter.batch_size must be >= 1.")
    if config.sources.arxiv.max_results_per_category <= 0:
        raise ValueError("sources.arxiv.max_results_per_category must be > 0.")
    if config.sources.arxiv.request_interval_seconds < 0:
        raise ValueError("sources.arxiv.request_interval_seconds must be >= 0.")
    if not config.interests_file.strip():
        raise ValueError("interests_file must not be empty.")
    if not config.storage.db_path.strip():
        raise ValueError("storage.db_path must not be empty.")
