"""Application configuration loaded from environment variables.

All settings are sourced from the environment (or a local ``.env`` file) via
pydantic-settings. See ``.env.example`` for the full list of supported keys.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel


class Settings(BaseSettings):
    """Strongly-typed view over the project's environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM provider selection
    llm_provider: Literal["openai", "anthropic"] = "openai"

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"

    # Anthropic
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-6"

    # Langfuse observability
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    # Agent behavior
    hitl_enabled: bool = True
    max_reflection_loops: int = 2


@lru_cache
def get_settings() -> Settings:
    """Return a cached ``Settings`` instance."""

    return Settings()


def get_llm(temperature: float = 0.0, **kwargs) -> "BaseChatModel":
    """Instantiate a chat model based on the configured ``LLM_PROVIDER``.

    This is the LLM factory used by every node in the agent graph. It returns a
    ``ChatAnthropic`` instance when ``LLM_PROVIDER=anthropic`` and a
    ``ChatOpenAI`` instance otherwise (``LLM_PROVIDER=openai``). Both expose the
    same LangChain ``BaseChatModel`` interface, so callers can use
    ``.with_structured_output(...)`` regardless of provider.

    Args:
        temperature: Sampling temperature passed to the model.
        **kwargs: Additional keyword arguments forwarded to the model
            constructor (e.g. ``max_tokens``).

    Returns:
        A configured chat model.
    """

    settings = get_settings()

    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=settings.anthropic_model,
            api_key=settings.anthropic_api_key or None,
            temperature=temperature,
            **kwargs,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key or None,
        temperature=temperature,
        **kwargs,
    )
