"""Streamlit UI for Branched RAG.  Run: ``uv run streamlit run app.py``"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from branched_rag import pipeline
from branched_rag.config import ConfigError, get_settings
from branched_rag.ingest import ingest
from branched_rag.models import RAGResult

st.set_page_config(page_title="Branched RAG", page_icon="🌿", layout="wide")
settings = get_settings()
st.session_state.setdefault("messages", [])

DECISIONS = {
    "select": ("success", "🎯 Selected one interpretation: it clearly beat the others"),
    "merge": ("info", "🔀 Merged several interpretations: none clearly won"),
    "none": ("warning", "No interpretation found supporting evidence"),
}


def get_rag():
    if "rag" not in st.session_state:
        st.session_state.rag = pipeline.BranchedRAG(settings)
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


def render_result(result: RAGResult) -> None:
    if result.verdict in DECISIONS:
        kind, text = DECISIONS[result.verdict]
        getattr(st, kind)(text)
    if result.branches:
        cols = st.columns(len(result.branches))
        for col, b in zip(cols, result.branches, strict=True):
            with col:
                mark = "✅" if b["chosen"] else "▫️"
                st.markdown(f"{mark} **{b['label']}** · score `{b['score']:.2f}`")
                st.caption(f"🔎 {b['query']}")
    st.markdown(result.answer)
    if result.sources:
        with st.expander(f"Sources ({len(result.sources)})"):
            for i, s in enumerate(result.sources, start=1):
                st.markdown(f"**[{i}]** · `{s.chunk.source}` · relevance `{s.score:.3f}`")
                st.text(s.chunk.text[:600])
    if result.branches:
        with st.expander("Branch drafts"):
            for b in result.branches:
                st.markdown(f"**{b['label']}** ({b['score']:.2f}): {b['reason']}")
                st.markdown(f"> {b['draft']}")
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
    st.header("Branched RAG")
    st.caption("Parallel branches over query interpretations, then select or merge.")
    st.markdown(f"**LLM:** gemini / `{settings.llm_model}`")
    st.markdown(f"**Branches:** up to {settings.branches} · {settings.branch_top_k} passages each")
    st.markdown(
        f"**Select if best leads by** ≥ {settings.select_margin} · "
        f"**drop below** {settings.min_branch_score}"
    )
    st.markdown(f"**Embeddings:** `{rag.embed_spec.name}`")
    st.markdown(f"**Vector store:** `{settings.vector_store}`")
    st.markdown(f"**Indexed chunks:** {rag.store.count()}")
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
st.title("🌿 Branched RAG")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_result(msg["content"])

if question := st.chat_input("Ask something broad or ambiguous (e.g. “Tell me about the X1”)…"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Exploring interpretations in parallel…"):
                result = rag.answer(question)
        except ConfigError as exc:
            st.error(str(exc))
        else:
            render_result(result)
            st.session_state.messages.append({"role": "assistant", "content": result})
