"""Streamlit UI for Adaptive RAG.  Run: ``uv run streamlit run app.py``"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from adaptive_rag import pipeline
from adaptive_rag.config import ConfigError, get_settings
from adaptive_rag.feedback import ROUTES
from adaptive_rag.ingest import ingest
from adaptive_rag.models import RAGResult

st.set_page_config(page_title="Adaptive RAG", page_icon="🧭", layout="wide")
settings = get_settings()
st.session_state.setdefault("messages", [])

BADGES = {
    "no_retrieval": "💬 **no_retrieval**: answered directly, no search",
    "single_step": "🔎 **single_step**: one retrieval",
    "multi_step": "🪜 **multi_step**: planned sub-questions, retrieved per step",
}


def get_rag():
    if "rag" not in st.session_state:
        st.session_state.rag = pipeline.AdaptiveRAG(settings)
    return st.session_state.rag


try:
    rag = get_rag()
except ConfigError as exc:
    st.error(str(exc))
    st.stop()


def show_report(report) -> None:
    st.success(f"Indexed {len(report.loaded)} files → {rag.store.count()} chunks")
    for path, reason in report.skipped:
        st.warning(f"Skipped `{path}`: {reason}")


def feedback_controls(result: RAGResult, key: str) -> None:
    done = st.session_state.setdefault("rated", set())
    if key in done:
        st.caption("✅ Feedback saved: similar questions will be routed with it in mind")
        return
    c1, c2, c3, c4 = st.columns([1, 1, 2, 1])
    if c1.button("👍", key=f"up-{key}"):
        rag.feedback(result.question, result.verdict, "up")
        done.add(key)
        st.rerun()
    if c2.button("👎", key=f"down-{key}"):
        rag.feedback(result.question, result.verdict, "down")
        done.add(key)
        st.rerun()
    others = [r for r in ROUTES if r != result.verdict]
    better = c3.selectbox("Better route", others, key=f"pick-{key}", label_visibility="collapsed")
    if c4.button("Wrong route", key=f"wrong-{key}"):
        rag.feedback(result.question, result.verdict, "wrong_route", correct_route=better)
        done.add(key)
        st.rerun()


def render_result(result: RAGResult, key: str) -> None:
    if result.verdict in BADGES:
        st.markdown(BADGES[result.verdict])
    if result.route_examples:
        with st.expander(f"Past feedback that steered the router ({len(result.route_examples)})"):
            for e in result.route_examples:
                st.markdown(
                    f"- “{e['question']}” → `{e['label']}` (similarity {e['similarity']:.2f})"
                )
    st.markdown(result.answer)
    findings = [s.detail for s in result.steps if s.name == "step"]
    if findings:
        with st.expander(f"Steps ({len(findings)})"):
            for i, f in enumerate(findings, 1):
                st.markdown(f"**{i}. {f['query']}**\n\n{f['answer']}")
    if result.sources:
        with st.expander(f"Sources ({len(result.sources)})"):
            for i, s in enumerate(result.sources, start=1):
                st.markdown(f"**[{i}]** · `{s.chunk.source}` · relevance `{s.score:.3f}`")
                st.text(s.chunk.text[:600])
    if result.steps:
        with st.expander("Under the hood"):
            for step in result.steps:
                st.markdown(f"**{step.name}**")
                if isinstance(step.detail, str):
                    st.code(step.detail, language="text")
                else:
                    st.json(step.detail)
        feedback_controls(result, key)


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Adaptive RAG")
    st.caption("Routes each question to no / single / multi-step retrieval; learns from feedback.")
    st.markdown(f"**LLM:** openai / `{settings.llm_model}`")
    fb = rag.feedback_store.stats()
    st.markdown(
        f"**Feedback:** {fb['total']} ratings · {fb['examples']} usable examples "
        f"(👍 {fb['up']} · 👎 {fb['down']} · wrong route {fb['wrong_route']})"
    )
    st.markdown(
        f"**Router:** up to {settings.router_examples} examples, "
        f"similarity ≥ {settings.example_min_similarity} · "
        f"**Multi-step:** ≤ {settings.max_steps} steps"
    )
    st.markdown(f"**Embeddings:** `{rag.embed_spec.name}`")
    st.markdown(f"**Vector store:** `{settings.vector_store}`")
    st.markdown(f"**Top-k:** {settings.top_k} · **Indexed chunks:** {rag.store.count()}")
    st.markdown(f"**DATA_DIR:** `{settings.data_dir}`")

    if st.button("Index DATA_DIR", type="primary"):
        try:
            with st.spinner("Indexing…"):
                show_report(ingest(settings, rag.embed_spec, rag.store, reset=True))
        except ConfigError as exc:
            st.error(str(exc))

    uploads = st.file_uploader("Add files", accept_multiple_files=True)
    if uploads and st.button("Index uploaded files"):
        target = Path(settings.index_dir) / "uploads"
        target.mkdir(parents=True, exist_ok=True)
        for f in uploads:
            (target / Path(f.name).name).write_bytes(f.getvalue())
        try:
            show_report(ingest(settings, rag.embed_spec, rag.store, reset=False, data_dir=target))
        except ConfigError as exc:
            st.error(str(exc))

    if st.button("Clear chat"):
        st.session_state.messages = []

# ----------------------------------------------------------------------------- chat
st.title("🧭 Adaptive RAG")

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_result(msg["content"], key=str(i))

if question := st.chat_input("Ask anything: a greeting, a lookup, or a multi-hop question…"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Routing…"):
                result = rag.answer(question)
        except ConfigError as exc:
            st.error(str(exc))
        else:
            st.session_state.messages.append({"role": "assistant", "content": result})
            render_result(result, key=str(len(st.session_state.messages) - 1))
