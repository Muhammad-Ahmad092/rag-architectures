from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from speculative_rag import pipeline
from speculative_rag.cache import PrefetchCache
from speculative_rag.config import ConfigError
from speculative_rag.models import Chunk, RAGResult, ScoredChunk, Step

APP = str(Path(__file__).parent.parent / "app.py")
ASKED: list[str] = []


class FakeStore:
    def count(self):
        return 7


class FakeRAG:
    def __init__(self, settings, **kw):
        self.settings = settings
        self.embedder = type("E", (), {"name": "fake:emb", "dim": 3})()
        self.store = FakeStore()
        self.cache = PrefetchCache(8, 0.85)
        self.last_prefetch = {"ms": 12.0}

    def answer(self, question):
        ASKED.append(question)
        chunk = Chunk(id="a::0", text="ctx", source="a.txt", metadata={})
        hit = question == "Who wrote the postmortem?"
        cache = (
            {"hit": True, "matched": question, "similarity": 1.0, "saved": ["retrieval"]}
            if hit
            else {"hit": False}
        )
        return RAGResult(
            answer=f"echo: {question}",
            sources=[ScoredChunk(chunk=chunk, score=0.9)],
            steps=[Step("cache", cache)],
            cache=cache,
        )

    def prefetching(self):
        return False

    def suggestions(self):
        return ["Who wrote the postmortem?", "Which customer was affected?"]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    ASKED.clear()
    monkeypatch.setenv("VECTOR_STORE", "chroma")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "huggingface")
    monkeypatch.setattr(pipeline, "SpeculativeRAG", FakeRAG)


def test_app_shows_followups_and_cache_hit():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    text = " ".join(m.value for m in at.sidebar.markdown)
    assert "groq" in text and "3 follow-ups" in text and "Cache:" in text
    at.chat_input[0].set_value("Which firmware fixed INC-2041?").run()
    assert not at.exception
    assert any("Cache miss" in c.value for c in at.caption)
    labels = [b.label for b in at.button]
    assert "Who wrote the postmortem?" in labels
    next(b for b in at.button if b.label == "Who wrote the postmortem?").click().run()
    assert not at.exception
    assert ASKED[-1] == "Who wrote the postmortem?"
    assert any("Cache hit" in s.value for s in at.success)


def test_config_error_shown_not_raised(monkeypatch):
    def boom(settings, **kw):
        raise ConfigError("Set GROQ_API_KEY in .env")

    monkeypatch.setattr(pipeline, "SpeculativeRAG", boom)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("GROQ_API_KEY" in e.value for e in at.error)
