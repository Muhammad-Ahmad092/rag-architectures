"""Offline fakes shared by the tests (no API keys, no model downloads)."""

import hashlib
import math
import os
from pathlib import Path
from typing import Any

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

FIXTURES = Path(__file__).parent / "fixtures"
DIM = 32


def bow(text: str, dim: int = DIM) -> list[float]:
    """Bag-of-words hashing vector: texts sharing words get similar vectors."""
    v = [0.0] * dim
    for word in text.lower().split():
        h = int(hashlib.md5(word.strip(".,:;!?()[]\"'").encode()).hexdigest(), 16)
        v[h % dim] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class BowEmbeddings(Embeddings):
    def __init__(self):
        self.calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [bow(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return bow(text)


def _is_hyde(messages) -> bool:
    return "hypothetical" in str(messages[0].content).lower()


class FakeChat(BaseChatModel):
    """Records every message list. HyDE prompts get the next ``hyde_replies`` item (cycling);
    answer prompts get ``answer``."""

    calls: list[list[BaseMessage]] = []
    hyde_replies: list[str] = ["a hypothetical passage"]
    answer: str = "answer [1]"
    model_name: str = "fake-chat"

    @property
    def _llm_type(self) -> str:
        return "fake-chat"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        self.calls.append(list(messages))
        if _is_hyde(messages):
            text = self.hyde_replies[(len(self.hyde_calls()) - 1) % len(self.hyde_replies)]
        else:
            text = self.answer
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def hyde_calls(self):
        return [c for c in self.calls if _is_hyde(c)]

    def answer_calls(self):
        return [c for c in self.calls if not _is_hyde(c)]


class EmbedSpecLike:
    def __init__(self):
        self.model = BowEmbeddings()
        self.name = "fake:bow-32"
        self.dim = DIM


@pytest.fixture
def embed_spec():
    return EmbedSpecLike()


@pytest.fixture
def fake_chat():
    return FakeChat(calls=[])


@pytest.fixture
def settings(tmp_path):
    from hyde_rag.config import get_settings

    return get_settings(
        _env_file=None,
        vector_store="faiss",
        index_dir=tmp_path / ".index",
        data_dir=FIXTURES,
        top_k=2,
    )
