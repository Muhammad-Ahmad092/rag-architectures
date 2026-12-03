"""Offline fakes shared by pipeline / ingest / app tests."""

import hashlib
import math
import os
from pathlib import Path

import pytest

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

FIXTURES = Path(__file__).parent / "fixtures"


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder: similar words -> similar vectors."""

    name = "fake:bow-32"
    dim = 32

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in text.lower().split():
            h = int(hashlib.md5(word.strip(".,:;!?").encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    """Async fake. Prediction prompts (system mentions "predict") return JSON follow-ups;
    others return an answer naming the question. Tracks peak concurrency."""

    model = "fake-llm"

    def __init__(self, followups=None, delay=0.0, fail_predict=False):
        self.followups = (
            followups
            if followups is not None
            else [
                "Who wrote the postmortem?",
                "What does the Orion weigh?",
                "When is Orion support open?",
            ]
        )
        self.delay, self.fail_predict = delay, fail_predict
        self.calls = []
        self._active = self.peak = 0

    async def acomplete(self, system, user, json_mode=False):
        import asyncio
        import json

        self._active += 1
        self.peak = max(self.peak, self._active)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if "predict" in system.lower():
                self.calls.append(("predict", user, json_mode))
                if self.fail_predict:
                    raise RuntimeError("predictor down")
                return json.dumps({"questions": self.followups})
            self.calls.append(("answer", user, json_mode))
            question = user.rsplit("Question: ", 1)[-1]
            return f"answer to: {question} [1]"
        finally:
            self._active -= 1

    def kinds(self):
        return [k for k, _, _ in self.calls]


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def settings(tmp_path):
    from speculative_rag.config import get_settings

    return get_settings(
        _env_file=None,
        vector_store="faiss",
        index_dir=tmp_path / ".index",
        data_dir=FIXTURES,
        top_k=2,
    )


@pytest.fixture
def faiss_store(settings, fake_embedder):
    from speculative_rag.vectorstore import get_vector_store

    return get_vector_store(settings, fake_embedder.name, fake_embedder.dim)
