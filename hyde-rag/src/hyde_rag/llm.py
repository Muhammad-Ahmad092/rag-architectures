"""Chat models: OpenAI (this folder's LLM, and the fair-mode eval generator)."""

from __future__ import annotations

from .config import ConfigError, Settings, require


def get_llm(
    settings: Settings, provider: str = "openai", model: str | None = None, temperature: float = 0
):
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        key = require(settings.openai_api_key, "OPENAI_API_KEY")
        return ChatOpenAI(model=model or settings.llm_model, api_key=key, temperature=temperature)
    raise ConfigError(f"Unknown LLM provider '{provider}'")


def model_name(llm) -> str:
    return str(getattr(llm, "model_name", None) or getattr(llm, "model", "?"))
