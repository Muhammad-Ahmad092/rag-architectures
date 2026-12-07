"""Async chat models: Groq (this folder) and OpenAI (fair-mode eval generator).

Both expose ``model`` and ``async acomplete(system, user, json_mode=False) -> str`` so the
pipeline can run several calls concurrently with ``asyncio.gather``.
"""

from __future__ import annotations

from typing import Protocol

from .config import Settings, import_extra, require


class AsyncLLM(Protocol):
    model: str

    async def acomplete(self, system: str, user: str, json_mode: bool = False) -> str: ...


class GroqLLM:
    def __init__(self, api_key: str, model: str, client=None):
        if client is None:
            from groq import AsyncGroq

            client = AsyncGroq(api_key=api_key)
        self.model, self._client = model, client

    async def acomplete(self, system: str, user: str, json_mode: bool = False) -> str:
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        resp = await self._client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **kwargs,
        )
        return resp.choices[0].message.content or ""


class OpenAILLM(GroqLLM):
    """Same request shape on OpenAI's async client."""

    def __init__(self, api_key: str, model: str, client=None):
        if client is None:
            client = import_extra("openai", "openai").AsyncOpenAI(api_key=api_key)
        super().__init__(api_key, model, client=client)


def get_llm(settings: Settings, model: str | None = None) -> GroqLLM:
    key = require(settings.groq_api_key, "GROQ_API_KEY")
    return GroqLLM(key, model or settings.llm_model)


def get_openai_llm(settings: Settings, model: str) -> OpenAILLM:
    return OpenAILLM(require(settings.openai_api_key, "OPENAI_API_KEY"), model)
