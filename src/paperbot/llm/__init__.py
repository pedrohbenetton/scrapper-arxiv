"""LLM client exports and provider factory."""

from __future__ import annotations

from paperbot.llm.anthropic_client import AnthropicLLMClient
from paperbot.llm.base import LLMClient
from paperbot.llm.gemini import GeminiLLMClient
from paperbot.llm.openai_client import OpenAILLMClient
from paperbot.models import LLMConfig

__all__ = [
    "AnthropicLLMClient",
    "GeminiLLMClient",
    "LLMClient",
    "OpenAILLMClient",
    "create_llm_client",
]

_DEFAULT_OPENAI_COMPAT_BASE_URL = "http://localhost:11434/v1"


def create_llm_client(config: LLMConfig) -> LLMClient:
    """Instantiate the configured LLMClient provider."""
    provider = config.provider.strip().lower()
    if provider == "gemini":
        return GeminiLLMClient(
            model=config.model,
            base_url=config.base_url,
            request_interval_seconds=config.request_interval_seconds,
        )
    if provider == "openai":
        return OpenAILLMClient(
            model=config.model,
            base_url=config.base_url,
            require_api_key=True,
        )
    if provider == "openai_compat":
        return OpenAILLMClient(
            model=config.model,
            base_url=config.base_url or _DEFAULT_OPENAI_COMPAT_BASE_URL,
            require_api_key=False,
        )
    if provider == "anthropic":
        return AnthropicLLMClient(model=config.model, base_url=config.base_url)
    raise ValueError(f"Unsupported LLM provider: {config.provider}")
