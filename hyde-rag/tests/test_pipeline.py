import math

import pytest
from conftest import BowEmbeddings, FakeChat, bow

from hyde_rag.config import ConfigError, get_settings
from hyde_rag.ingest import build_documents, ingest
from hyde_rag.llm import get_llm
from hyde_rag.pipeline import EMPTY_INDEX_MSG, HydeRAG, hyde_vector
from hyde_rag.vectorstore import get_vector_store

SUPPORT = "HTML fixture: Orion support is open 24/7."


@pytest.fixture
def store(settings, embed_spec):
    return get_vector_store(settings, embed_spec)


@pytest.fixture
def rag(settings, embed_spec, store, fake_chat):
    ingest(settings, embed_spec=embed_spec, store=store)
    return HydeRAG(settings, embed_spec=embed_spec, store=store, llm=fake_chat)


def _step(result, name):
    return next(s.detail for s in result.steps if s.name == name)


def _sources(result, name="retrieve"):
    return [src for src, _ in _step(result, name)]


def test_hypothetical_document_drives_retrieval(rag, fake_chat, settings):
    # The question shares no words with the support page; the hypothetical answer does.
    s = settings.model_copy(update={"hyde_include_query": False})
    rag.settings = s
    fake_chat.hyde_replies = [SUPPORT]
    result = rag.answer("When can customers get help?")
    assert result.hypothetical == [SUPPORT]
    assert _sources(result)[0] == "g.html"
    assert len(fake_chat.hyde_calls()) == 1
    assert "When can customers get help?" in fake_chat.hyde_calls()[0][-1].content


def test_hypothetical_is_never_used_as_answer_context(rag, fake_chat):
    fake_chat.hyde_replies = ["The Orion rover was invented by Ada in 1850."]
    rag.answer("Who invented the Orion rover?")
    answer_prompt = "\n".join(m.content for m in fake_chat.answer_calls()[-1])
    assert "Ada in 1850" not in answer_prompt  # drafts are for search only, never evidence
    assert "Who invented the Orion rover?" in answer_prompt


def test_multiple_drafts_are_averaged_with_the_query(rag, fake_chat, settings):
    rag.settings = settings.model_copy(update={"hyde_num_docs": 3})
    fake_chat.hyde_replies = ["draft one", "draft two", "draft three"]
    result = rag.answer("battery life")
    assert result.hypothetical == ["draft one", "draft two", "draft three"]
    assert len(fake_chat.hyde_calls()) == 3
    assert _step(result, "embed") == {"vectors_averaged": 4, "include_query": True}


def test_hyde_vector_is_normalised_mean():
    v = hyde_vector([[1.0, 0.0], [0.0, 1.0]])
    assert v == pytest.approx([1 / math.sqrt(2), 1 / math.sqrt(2)])
    assert hyde_vector([[3.0, 4.0]]) == pytest.approx([0.6, 0.8])


def test_query_embedding_included_by_default(rag, fake_chat, store, monkeypatch):
    seen = {}
    real = store.search_by_vector

    def spy(vector, k):
        seen["v"] = vector
        return real(vector, k)

    monkeypatch.setattr(store, "search_by_vector", spy)
    fake_chat.hyde_replies = ["engine noise"]
    rag.answer("Orion speed")
    expected = hyde_vector([bow("engine noise"), bow("Orion speed")])
    assert seen["v"] == pytest.approx(expected)


def test_baseline_comparison_shows_what_hyde_changed(rag, fake_chat):
    fake_chat.hyde_replies = [SUPPORT]
    result = rag.answer("When can customers get help?")
    base = _step(result, "baseline")
    assert set(base) == {"query_only", "overlap", "new_from_hyde"}
    assert len(base["query_only"]) == 2
    assert "g.html" in base["new_from_hyde"] or "g.html" in [s for s, _ in base["query_only"]]


def test_hyde_off_retrieves_with_question_and_skips_llm_draft(rag, fake_chat):
    result = rag.answer("Orion rover top speed", use_hyde=False)
    assert fake_chat.hyde_calls() == []
    assert result.hypothetical == []
    assert _step(result, "hypothetical") == {"skipped": "HyDE off"}
    assert [s.name for s in result.steps] == ["hypothetical", "retrieve", "prompt", "generate"]


def test_steps_order(rag):
    names = [s.name for s in rag.answer("battery").steps]
    assert names == ["hypothetical", "embed", "retrieve", "baseline", "prompt", "generate"]


def test_baseline_can_be_disabled(rag):
    names = [s.name for s in rag.answer("battery", compare_baseline=False).steps]
    assert "baseline" not in names


def test_empty_draft_falls_back_to_question(rag, fake_chat, store, monkeypatch):
    seen = {}
    real = store.search_by_vector
    monkeypatch.setattr(
        store, "search_by_vector", lambda v, k: seen.setdefault("v", v) and real(v, k)
    )
    fake_chat.hyde_replies = ["   "]
    result = rag.answer("Orion speed")
    assert result.hypothetical == []  # nothing useful to embed
    assert seen["v"] == pytest.approx(hyde_vector([bow("Orion speed")]))


def test_top_k_respected(rag, settings):
    assert len(_sources(rag.answer("Orion"))) == settings.top_k


def test_answer_cites_numbered_context(rag, fake_chat):
    result = rag.answer("Orion rover top speed")
    system = fake_chat.answer_calls()[-1][0].content
    for i, src in enumerate(result.sources, start=1):
        assert f"[{i}] (source: {src.chunk.source})" in system
    assert result.answer == "answer [1]"


def test_empty_index_message_no_llm_call(settings, embed_spec, store, fake_chat):
    result = HydeRAG(settings, embed_spec=embed_spec, store=store, llm=fake_chat).answer("hi")
    assert result.answer == EMPTY_INDEX_MSG
    assert result.sources == [] and result.steps == []
    assert fake_chat.calls == []


def test_separate_hyde_llm_is_used(settings, embed_spec, store):
    ingest(settings, embed_spec=embed_spec, store=store)
    main, drafter = FakeChat(calls=[]), FakeChat(calls=[])
    rag = HydeRAG(settings, embed_spec=embed_spec, store=store, llm=main, hyde_llm=drafter)
    rag.answer("battery")
    assert len(drafter.hyde_calls()) == 1 and main.hyde_calls() == []
    assert len(main.answer_calls()) == 1


def test_chunks_have_source_and_ids():
    docs = build_documents([("long.txt", "word " * 600)], chunk_size=200, chunk_overlap=20)
    assert len(docs) > 1
    assert all(d.metadata["source"] == "long.txt" for d in docs)
    assert [d.metadata["chunk_id"] for d in docs[:2]] == ["long.txt::0", "long.txt::1"]


def test_ingest_failure_keeps_existing_index(settings, embed_spec, store):
    ingest(settings, embed_spec=embed_spec, store=store)
    n = store.count()

    class Failing(BowEmbeddings):
        def embed_documents(self, texts):
            raise RuntimeError("API down")

    embed_spec.model = Failing()
    with pytest.raises(RuntimeError):
        ingest(settings, embed_spec=embed_spec, store=store, reset=True)
    assert store.count() == n


def test_ingest_missing_data_dir_raises_config_error(settings, embed_spec, store, tmp_path):
    bad = settings.model_copy(update={"data_dir": tmp_path / "nope"})
    with pytest.raises(ConfigError, match="DATA_DIR"):
        ingest(bad, embed_spec=embed_spec, store=store)


def test_llm_missing_key_raises_config_error():
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        get_llm(get_settings(_env_file=None, openai_api_key=None))


def test_llm_builds_openai_with_temperature():
    s = get_settings(_env_file=None, openai_api_key="k")
    llm = get_llm(s, temperature=0.7)
    assert type(llm).__name__ == "ChatOpenAI" and llm.model_name == "gpt-4o-mini"
    assert llm.temperature == 0.7
