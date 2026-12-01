"""Streamlit UI for Graph RAG.  Run: ``uv run streamlit run app.py``"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from graph_rag import pipeline
from graph_rag.config import ConfigError, get_settings
from graph_rag.ingest import ExtractionError, ingest
from graph_rag.models import RAGResult
from graph_rag.viz import subgraph_dot

st.set_page_config(page_title="Graph RAG", page_icon="🕸️", layout="wide")
settings = get_settings()
st.session_state.setdefault("messages", [])

MODE_HELP = {
    "hybrid": "graph facts + graph-linked passages + vector search",
    "graph": "graph facts + graph-linked passages only",
    "vector": "vector search only (baseline)",
}


def get_rag():
    if "rag" not in st.session_state:
        st.session_state.rag = pipeline.GraphRAG(settings)
    return st.session_state.rag


try:
    rag = get_rag()
except ConfigError as exc:
    st.error(str(exc))
    st.stop()


def run_ingest(**kw) -> None:
    try:
        with st.spinner("Embedding passages and extracting the graph (one LLM call per chunk)…"):
            report = ingest(settings, rag.embed_spec, rag.store, rag.graph, **kw)
    except (ConfigError, ExtractionError) as exc:
        st.error(str(exc))
        return
    g = rag.graph.stats()
    st.success(
        f"Indexed {len(report.loaded)} files → {rag.store.count()} chunks · "
        f"{g['entities']} entities · {g['relations']} relations"
    )
    for path, reason in report.skipped:
        st.warning(f"Skipped `{path}`: {reason}")


def render_result(result: RAGResult) -> None:
    if result.mode:
        matched = ", ".join(f"`{e}`" for e in result.entities) or "none"
        st.caption(f"Mode **{result.mode}** · entities matched in the graph: {matched}")
    st.markdown(result.answer)
    if result.facts:
        with st.expander(f"Knowledge graph ({len(result.facts)} facts)", expanded=True):
            st.graphviz_chart(subgraph_dot(result.facts, result.entities))
            st.markdown(
                "\n".join(
                    f"- **G{i}** {a} → `{rel}` → {b}"
                    for i, (a, rel, b) in enumerate(result.facts, 1)
                )
            )
    if result.sources:
        with st.expander(f"Passages ({len(result.sources)})"):
            for i, s in enumerate(result.sources, start=1):
                via = s.chunk.metadata.get("via", "vector")
                score = f" · relevance `{s.score:.3f}`" if "vector" in via else ""
                st.markdown(f"**[{i}]** · `{s.chunk.source}` · via **{via}**{score}")
                st.text(s.chunk.text[:600])
    if result.steps:
        with st.expander("Under the hood"):
            for step in result.steps:
                st.markdown(f"**{step.name}**")
                if isinstance(step.detail, str):
                    st.code(step.detail, language="text")
                else:
                    st.json(step.detail)


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Graph RAG")
    st.caption("LLM-extracted knowledge graph + vector search; multi-hop facts with citations.")
    modes = list(pipeline.MODES)
    mode = st.radio(
        "Retrieval mode",
        modes,
        index=modes.index(settings.retrieval_mode),
        format_func=lambda m: f"{m}: {MODE_HELP[m]}",
    )
    st.markdown(f"**LLM:** openai / `{settings.llm_model}`")
    try:
        g = rag.graph.stats()
        st.markdown(
            f"**Graph:** `{settings.graph_store}` · {g['entities']} entities · "
            f"{g['relations']} relations · {g['chunks']} passages"
        )
    except Exception as exc:  # e.g. Neo4j not running
        st.error(f"Graph store unavailable: {exc}")
    st.markdown(
        f"**Hops:** {settings.graph_hops} · **Max facts:** {settings.max_facts} · "
        f"**Linked passages:** {settings.graph_chunks}"
    )
    st.markdown(f"**Embeddings:** `{rag.embed_spec.name}`")
    st.markdown(f"**Vector store:** `{settings.vector_store}`")
    st.markdown(f"**Top-k:** {settings.top_k} · **Indexed chunks:** {rag.store.count()}")
    st.markdown(f"**DATA_DIR:** `{settings.data_dir}`")

    if st.button("Index DATA_DIR", type="primary"):
        run_ingest(reset=True)

    uploads = st.file_uploader("Add files", accept_multiple_files=True)
    if uploads and st.button("Index uploaded files"):
        target = Path(settings.index_dir) / "uploads"
        target.mkdir(parents=True, exist_ok=True)
        for f in uploads:
            (target / Path(f.name).name).write_bytes(f.getvalue())
        run_ingest(reset=False, data_dir=target)

    if st.button("Clear chat"):
        st.session_state.messages = []

# ----------------------------------------------------------------------------- chat
st.title("🕸️ Graph RAG")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_result(msg["content"])

if question := st.chat_input("Ask a question that connects people, incidents, releases…"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Walking the graph…"):
                result = rag.answer(question, mode=mode)
        except ConfigError as exc:
            st.error(str(exc))
        else:
            st.session_state.messages.append({"role": "assistant", "content": result})
            render_result(result)
