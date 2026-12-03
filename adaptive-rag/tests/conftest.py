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
    """Scripted stand-in for the OpenAI LLM.

    * ``Route`` judge: if the router prompt carries past examples, follow the first (most
      similar) one; else ``default_route``.  This is how tests show feedback changing routing.
    * ``Plan`` judge -> ``plan`` sub-questions.
    * ``complete`` kinds by system prompt: direct / step / resolve / synthesize / generate.
    """

    def __init__(self, model="fake-llm", default_route="single_step", plan=None):
        self.model = model
        self.default_route = default_route
        self.plan = (
            plan
            if plan is not None
            else [
                "Which firmware fixed INC-2041?",
                "Who wrote the postmortem?",
            ]
        )
        self.calls: list[tuple[str, str, str]] = []

    def judge(self, system, user, schema):
        name = schema.__name__
        self.calls.append((name, system, user))
        if name == "Route":
            route = self.default_route
            for line in system.splitlines():
                if line.startswith("- Question: ") and " -> route: " in line:
                    route = line.rsplit(" -> route: ", 1)[1].strip()
                    break
            return schema(route=route, reason="fake reason")
        return schema(sub_questions=list(self.plan))

    def complete(self, system, user):
        s = system.lower()
        kind = (
            "direct"
            if "without documents" in s
            else "resolve"
            if "findings so far" in s
            else "step"
            if "one step" in s
            else "synthesize"
            if "synthesize" in s
            else "generate"
        )
        self.calls.append((kind, system, user))
        if kind == "resolve":
            return user.rsplit("Sub-question: ", 1)[-1].strip() + " (resolved)"
        return f"{kind} answer [1]"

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
    from adaptive_rag.config import get_settings

    return get_settings(
        _env_file=None,
        vector_store="faiss",
        index_dir=tmp_path / ".index",
        data_dir=FIXTURES,
        top_k=2,
        feedback_file=tmp_path / "fb.json",
    )
