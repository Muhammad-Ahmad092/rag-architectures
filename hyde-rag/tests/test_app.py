from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from hyde_rag import pipeline
from hyde_rag.config import ConfigError
from hyde_rag.models import Chunk, RAGResult, ScoredChunk, Step

APP = str(Path(__file__).parent.parent / "app.py")
CALLS: list[dict] = []


class FakeStore:
    def count(self):
        return 7


class FakeRAG:
    def __init__(self, settings, **kw):
        self.settings = settings
        self.embed_spec = type("E", (), {"name": "fake:emb", "dim": 3})()
        self.store = FakeStore()

    def answer(self, question, use_hyde=True, compare_baseline=True):
        CALLS.append({"use_hyde": use_hyde, "compare_baseline": compare_baseline})
        chunk = Chunk(id="a.txt::0", text="ctx", source="a.txt", metadata={})
        return RAGResult(
            answer=f"echo: {question}",
            sources=[ScoredChunk(chunk=chunk, score=0.9)],
            steps=[Step("retrieve", [("a.txt", 0.9)]), Step("prompt", "Context: ...")],
            hypothetical=["Support is open 24/7."] if use_hyde else [],
        )


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    CALLS.clear()
    monkeypatch.setenv("VECTOR_STORE", "chroma")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "huggingface")


def _sidebar_text(at):
    return " ".join(m.value for m in at.sidebar.markdown) + " ".join(
        c.value for c in at.sidebar.caption
    )


def test_app_renders_answer_and_hypothetical(monkeypatch):
    monkeypatch.setattr(pipeline, "HydeRAG", FakeRAG)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    text = _sidebar_text(at)
    assert "chroma" in text and "7" in text and "openai" in text and "HyDE" in text
    at.chat_input[0].set_value("hi").run()
    assert not at.exception
    assert any("echo: hi" in m.value for m in at.markdown)
    labels = [e.label for e in at.expander]
    assert any("Hypothetical" in lbl for lbl in labels)
    assert any("Support is open 24/7." in m.value for m in at.markdown)
    assert "Under the hood" in labels and any(lbl.startswith("Sources") for lbl in labels)
    assert CALLS[-1] == {"use_hyde": True, "compare_baseline": True}


def test_hyde_toggle_off(monkeypatch):
    monkeypatch.setattr(pipeline, "HydeRAG", FakeRAG)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.toggle[0].set_value(False).run()
    at.chat_input[0].set_value("hi").run()
    assert not at.exception
    assert CALLS[-1]["use_hyde"] is False
    assert not any("Hypothetical" in e.label for e in at.expander)


def test_config_error_shown_not_raised(monkeypatch):
    def boom(settings, **kw):
        raise ConfigError("Set OPENAI_API_KEY in .env")

    monkeypatch.setattr(pipeline, "HydeRAG", boom)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("OPENAI_API_KEY" in e.value for e in at.error)
