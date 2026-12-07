from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from branched_rag.config import ConfigError, get_settings
from branched_rag.llm import ChatLLM, get_llm


class Score(BaseModel):
    score: float
    reason: str


class FakeChat:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=" hello ", text=" hello ")

    def with_structured_output(self, schema):
        return SimpleNamespace(invoke=lambda m: schema(score=0.8, reason="r"))


def test_chat_llm_complete_and_judge():
    chat = FakeChat()
    llm = ChatLLM("m", chat)
    assert llm.complete("sys", "user") == "hello"
    assert chat.calls[0] == [("system", "sys"), ("human", "user")]
    assert llm.judge("s", "u", Score) == Score(score=0.8, reason="r")


def test_get_llm_builds_gemini_at_temperature_zero():
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        get_llm(get_settings(_env_file=None, gemini_api_key=None))
    llm = get_llm(get_settings(_env_file=None, gemini_api_key="k"))
    assert llm.model == "gemini-flash-latest"
    assert type(llm._chat).__name__ == "ChatGoogleGenerativeAI"
    assert llm._chat.temperature == 0
