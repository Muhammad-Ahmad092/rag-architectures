"""Offline fakes shared by the tests (no API keys, no model downloads)."""

import hashlib
import math
import os
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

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


class FakeLLM:
    """Scripted stand-in for the Gemini LLM.

    * ``Interpretations`` judge -> ``interpretations`` [(label, query)];
    * branch drafts (``complete``) -> ``"draft[<label>] [1]"`` (``barrier`` lets a test prove
      the branches run concurrently);
    * ``BranchScore`` judge -> ``scores[label]`` (default 0.8);
    * merge prompts (system mentions "merge") -> ``merged``.
    """

    def __init__(
        self, model="fake-llm", interpretations=None, scores=None, merged=None, barrier=None
    ):
        self.model = model
        self.interpretations = interpretations or [("as asked", "Orion rover top speed")]
        self.scores = scores or {}
        self.merged = merged or "merged answer [1] [2]"
        self.barrier = barrier
        self.calls: list[tuple[str, str, str]] = []

    @staticmethod
    def _label(user):
        for line in user.splitlines():
            if line.startswith("Interpretation: "):
                return line.removeprefix("Interpretation: ").split(" | ")[0]
        return "?"

    def complete(self, system, user):
        if "merge" in system.lower():
            self.calls.append(("merge", system, user))
            return self.merged
        self.calls.append(("draft", system, user))
        if self.barrier is not None:
            self.barrier.wait()
        return f"draft[{self._label(user)}] [1]"

    def judge(self, system, user, schema):
        self.calls.append((schema.__name__, system, user))
        if schema.__name__ == "Interpretations":
            items = [{"label": lbl, "query": q} for lbl, q in self.interpretations]
            return schema(interpretations=items)
        return schema(score=self.scores.get(self._label(user), 0.8), reason="fake reason")

    def kinds(self):
        return [k for k, _, _ in self.calls]


class EmbedSpecLike:
    def __init__(self):
        self.model = BowEmbeddings()
        self.name = "fake:bow-32"
        self.dim = DIM


@pytest.fixture
def embed_spec():
    return EmbedSpecLike()


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def settings(tmp_path):
    from branched_rag.config import get_settings

    return get_settings(
        _env_file=None,
        vector_store="faiss",
        index_dir=tmp_path / ".index",
        data_dir=FIXTURES,
        top_k=2,
    )
