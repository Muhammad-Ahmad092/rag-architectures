import pytest
from conftest import FakeLLM

from graph_rag.config import ConfigError
from graph_rag.ingest import ExtractionError, ingest
from graph_rag.pipeline import EMPTY_INDEX_MSG, NO_ANSWER, GraphRAG
from graph_rag.vectorstore import get_vector_store
from graph_rag.viz import subgraph_dot


@pytest.fixture
def settings(settings, chain_dir):
    return settings.model_copy(update={"data_dir": chain_dir})


@pytest.fixture
def store(settings, embed_spec):
    return get_vector_store(settings, embed_spec)


@pytest.fixture
def indexed(settings, embed_spec, store, graph):
    ingest(settings, embed_spec=embed_spec, store=store, graph=graph, llm=FakeLLM())
    return store, graph


def _rag(settings, embed_spec, indexed, llm, **over):
    store, graph = indexed
    s = settings.model_copy(update=over) if over else settings
    return GraphRAG(s, embed_spec=embed_spec, store=store, graph=graph, llm=llm)


def _prompt(llm):
    return next(u for k, _, u in llm.calls if k == "answer")


# ----------------------------------------------------------------------------- ingest


def test_ingest_builds_vectors_and_graph(indexed):
    store, graph = indexed
    assert store.count() == 3
    assert graph.stats() == {"entities": 5, "relations": 4, "chunks": 3}


def test_relation_types_are_normalised(indexed):
    _, graph = indexed
    assert {r["type"] for r in graph.relations} == {
        "FIXES",
        "WROTE_POSTMORTEM_FOR",
        "AFFECTED",
        "REPORTS_TO",
    }


def test_graph_chunks_share_ids_with_vector_chunks(indexed):
    store, graph = indexed
    vector_ids = {d.metadata["chunk_id"] for d, _ in store.search("INC-2041", k=3)}
    assert set(graph.chunks) == vector_ids


def test_extraction_failure_keeps_both_old_indexes(settings, embed_spec, indexed):
    store, graph = indexed
    with pytest.raises(ExtractionError, match="LLM down"):
        ingest(
            settings,
            embed_spec=embed_spec,
            store=store,
            graph=graph,
            llm=FakeLLM(fail_extraction=True),
        )
    assert store.count() == 3 and graph.stats()["relations"] == 4


def test_missing_data_dir(settings, embed_spec, store, graph, tmp_path):
    with pytest.raises(ConfigError, match="DATA_DIR"):
        ingest(settings, embed_spec, store, graph, FakeLLM(), data_dir=tmp_path / "nope")


# ----------------------------------------------------------------------------- answer


def test_two_hops_link_the_release_to_the_postmortem_author(settings, embed_spec, indexed):
    llm = FakeLLM(question_entities=["Firmware 3.4.2"])
    result = _rag(settings, embed_spec, indexed, llm).answer(
        "Who wrote the postmortem for the incident fixed in Firmware 3.4.2?"
    )
    assert result.entities == ["firmware 3.4.2"]
    assert ("Priya Raman", "WROTE_POSTMORTEM_FOR", "INC-2041") in result.facts
    prompt = _prompt(llm)
    assert (
        "Knowledge-graph facts:" in prompt and "[G1] Firmware 3.4.2 -[FIXES]-> INC-2041" in prompt
    )
    assert "Priya Raman -[WROTE_POSTMORTEM_FOR]-> INC-2041" in prompt
    assert "REPORTS_TO" not in prompt  # three hops away
    assert result.answer == "graph answer [G1] [1]"


def test_three_hops_reach_the_manager(settings, embed_spec, indexed):
    llm = FakeLLM(question_entities=["Firmware 3.4.2"])
    result = _rag(settings, embed_spec, indexed, llm, graph_hops=3).answer("q")
    assert ("Priya Raman", "REPORTS_TO", "Lukas Brandt") in result.facts


def test_max_facts_caps_the_prompt(settings, embed_spec, indexed):
    llm = FakeLLM(question_entities=["INC-2041"])
    result = _rag(settings, embed_spec, indexed, llm, max_facts=2, graph_hops=3).answer("q")
    assert len(result.facts) == 2


def test_graph_linked_passages_join_vector_hits(settings, embed_spec, indexed):
    llm = FakeLLM(question_entities=["Lukas Brandt"])
    rag = _rag(settings, embed_spec, indexed, llm, top_k=1, graph_chunks=2)
    result = rag.answer("navigation firmware fixes")
    via = {s.chunk.source: s.chunk.metadata["via"] for s in result.sources}
    assert via["release.txt"] == "vector"
    assert via["org.txt"] == "graph"  # only reachable through the entity
    ids = [s.chunk.id for s in result.sources]
    assert len(ids) == len(set(ids))


def test_passage_found_both_ways_is_marked_once(settings, embed_spec, indexed):
    llm = FakeLLM(question_entities=["Firmware 3.4.2"])
    rag = _rag(settings, embed_spec, indexed, llm, top_k=1, graph_chunks=1)
    result = rag.answer("Firmware 3.4.2 fixes incident navigation")
    assert [(s.chunk.source, s.chunk.metadata["via"]) for s in result.sources] == [
        ("release.txt", "vector+graph")
    ]


def test_no_entity_match_falls_back_to_vector(settings, embed_spec, indexed):
    llm = FakeLLM(question_entities=["Atlantis"])
    result = _rag(settings, embed_spec, indexed, llm).answer("Priya Raman postmortem")
    assert result.entities == [] and result.facts == []
    assert result.sources and "Knowledge-graph facts" not in _prompt(llm)


def test_vector_mode_never_asks_for_entities(settings, embed_spec, indexed):
    llm = FakeLLM()
    result = _rag(settings, embed_spec, indexed, llm).answer("INC-2041", mode="vector")
    assert llm.kinds() == ["answer"]
    assert [s.name for s in result.steps] == ["retrieve", "generate"]
    assert result.mode == "vector" and result.facts == []


def test_graph_mode_skips_vector_search(settings, embed_spec, indexed):
    llm = FakeLLM(question_entities=["Priya Raman"])
    result = _rag(settings, embed_spec, indexed, llm).answer("q", mode="graph")
    assert [s.name for s in result.steps] == ["entities", "graph", "generate"]
    assert result.sources and {s.chunk.metadata["via"] for s in result.sources} == {"graph"}


def test_graph_mode_with_nothing_matched_skips_the_llm(settings, embed_spec, indexed):
    llm = FakeLLM(question_entities=["Atlantis"])
    result = _rag(settings, embed_spec, indexed, llm).answer("q", mode="graph")
    assert result.answer == NO_ANSWER and "answer" not in llm.kinds()


def test_hybrid_step_order(settings, embed_spec, indexed):
    result = _rag(settings, embed_spec, indexed, FakeLLM()).answer("q")
    assert [s.name for s in result.steps] == ["entities", "graph", "retrieve", "generate"]
    assert result.mode == "hybrid"


def test_unknown_mode(settings, embed_spec, indexed):
    with pytest.raises(ValueError):
        _rag(settings, embed_spec, indexed, FakeLLM()).answer("q", mode="magic")


def test_empty_index_message_no_llm_call(settings, embed_spec, store, graph):
    llm = FakeLLM()
    rag = GraphRAG(settings, embed_spec=embed_spec, store=store, graph=graph, llm=llm)
    assert rag.answer("anything").answer == EMPTY_INDEX_MSG
    assert llm.calls == []


# ----------------------------------------------------------------------------- viz


def test_subgraph_dot_highlights_seeds_and_escapes_quotes():
    dot = subgraph_dot(
        [("Firmware 3.4.2", "FIXES", "INC-2041"), ('The "X1"', "HAS", "INC-2041")],
        seeds=["firmware 3.4.2"],
    )
    assert dot.startswith("digraph G {") and dot.rstrip().endswith("}")
    assert '"Firmware 3.4.2" [label="Firmware 3.4.2", fillcolor="#ffd966"' in dot
    assert '"INC-2041" [label="INC-2041"];' in dot
    assert '"The \\"X1\\""' in dot
    assert '"Firmware 3.4.2" -> "INC-2041" [label="G1 FIXES"];' in dot
