"""Chat models behind a two-method interface the graph uses.

``complete(system, user) -> str`` and ``judge(system, user, schema) -> schema``
(structured output). ``GeminiLLM`` is this folder's model; ``OpenAILLM`` is the common
fair-mode eval generator. Tests swap in a scripted fake.
"""

from __future__ import annotations

from typing import TypeVar

from pydantic import BaseModel

from .config import Settings, import_extra, require

T = TypeVar("T", bound=BaseModel)


class ChatLLM:
    def __init__(self, model: str, chat):
        self.model, self._chat = model, chat

    def complete(self, system: str, user: str) -> str:
        out = self._chat.invoke([("system", system), ("human", user)])
        return str(getattr(out, "text", None) or out.content).strip()

    def judge(self, system: str, user: str, schema: type[T]) -> T:
        return self._chat.with_structured_output(schema).invoke(
            [("system", system), ("human", user)]
        )


def get_llm(settings: Settings, model: str | None = None) -> ChatLLM:
    from langchain_google_genai import ChatGoogleGenerativeAI

    key = require(settings.gemini_api_key, "GEMINI_API_KEY")
    model = model or settings.llm_model
    # temperature 0: the default (0.7) would make branch selection noisy run to run
    return ChatLLM(model, ChatGoogleGenerativeAI(model=model, api_key=key, temperature=0))


def get_openai_llm(settings: Settings, model: str) -> ChatLLM:
    key = require(settings.openai_api_key, "OPENAI_API_KEY")
    mod = import_extra("langchain_openai", "eval")
    return ChatLLM(model, mod.ChatOpenAI(model=model, api_key=key, temperature=0))
