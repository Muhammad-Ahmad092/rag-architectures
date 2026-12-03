"""Streamlit UI for Speculative RAG.  Run: ``uv run streamlit run app.py``"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from speculative_rag import pipeline
from speculative_rag.config import ConfigError, get_settings
from speculative_rag.ingest import ingest
from speculative_rag.models import RAGResult

st.set_page_config(page_title="Speculative RAG", page_icon="🔮", layout="wide")
settings = get_settings()
st.session_state.setdefault("messages", [])


def get_rag():
    if "rag" not in st.session_state:
        st.session_state.rag = pipeline.SpeculativeRAG(settings)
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
    c = result.cache
    if c.get("hit"):
        saved = " + ".join(c["saved"])
        st.success(
            f"⚡ Cache hit: matched the predicted follow-up “{c['matched']}” "
            f"(similarity {c['similarity']:.2f}); skipped {saved}"
        )
    elif result.steps:
        st.caption("Cache miss: retrieved live")
    st.markdown(result.answer)
    if result.sources:
        with st.expander(f"Sources ({len(result.sources)})"):
            for i, s in enumerate(result.sources, start=1):
                st.markdown(f"**[{i}]** · `{s.chunk.source}` · score `{s.score:.3f}`")
                st.text(s.chunk.text[:600])
    if result.steps:
        with st.expander("Under the hood"):
            for step in result.steps:
                st.markdown(f"**{step.name}**")
                if isinstance(step.detail, str):
                    st.code(step.detail, language="text")
                else:
                    st.json(step.detail)


@st.fragment(run_every=2)
def followups_panel() -> None:
    """Polls the background speculation; predicted questions become one-click buttons."""
    if not settings.speculate or not st.session_state.messages:
        return
    if rag.prefetching():
        st.caption("🔮 Predicting follow-ups and prefetching their retrieval…")
        return
    if "error" in rag.last_prefetch:
        st.caption(f"Speculation failed (answers unaffected): {rag.last_prefetch['error']}")
        return
    suggestions = rag.suggestions()
    if suggestions:
        st.caption(
            f"🔮 Prefetched follow-ups ({rag.last_prefetch.get('ms', 0):.0f} ms in background):"
        )
        for i, q in enumerate(suggestions):
            if st.button(q, key=f"followup-{len(st.session_state.messages)}-{i}"):
                st.session_state.queued = q
                st.rerun(scope="app")


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Speculative RAG")
    st.caption("Predicts your next questions and prefetches them while you read.")
    st.markdown(f"**LLM:** groq / `{settings.llm_model}`")
    predictor = settings.predict_model or settings.llm_model
    if settings.speculate:
        st.markdown(
            f"**Speculation:** {settings.num_followups} follow-ups · "
            f"mode `{settings.prefetch_mode}` · predictor `{predictor}`"
        )
    else:
        st.markdown("**Speculation:** off")
    stats = rag.cache.stats()
    st.markdown(
        f"**Cache:** {stats['entries']}/{settings.cache_size} entries · "
        f"{stats['hits']} hits / {stats['misses']} misses · threshold {settings.cache_threshold}"
    )
    st.markdown(f"**Embeddings:** `{rag.embedder.name}`")
    st.markdown(f"**Vector store:** `{settings.vector_store}`")
    st.markdown(f"**Top-k:** {settings.top_k} · **Indexed chunks:** {rag.store.count()}")
    st.markdown(f"**DATA_DIR:** `{settings.data_dir}`")

    if st.button("Index DATA_DIR", type="primary"):
        try:
            with st.spinner("Indexing…"):
                show_report(ingest(settings, rag.embedder, rag.store, reset=True))
            rag.cache.clear()  # cached hits point at the old index
        except ConfigError as exc:
            st.error(str(exc))

    uploads = st.file_uploader("Add files", accept_multiple_files=True)
    if uploads and st.button("Index uploaded files"):
        target = Path(settings.index_dir) / "uploads"
        target.mkdir(parents=True, exist_ok=True)
        for f in uploads:
            (target / Path(f.name).name).write_bytes(f.getvalue())
        try:
            show_report(ingest(settings, rag.embedder, rag.store, reset=False, data_dir=target))
            rag.cache.clear()
        except ConfigError as exc:
            st.error(str(exc))

    if st.button("Clear chat and cache"):
        st.session_state.messages = []
        rag.cache.clear()

# ----------------------------------------------------------------------------- chat
st.title("🔮 Speculative RAG")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_result(msg["content"])

typed = st.chat_input("Ask, then try one of the predicted follow-ups…")
question = typed or st.session_state.pop("queued", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Answering…"):
                result = rag.answer(question)
        except ConfigError as exc:
            st.error(str(exc))
        else:
            render_result(result)
            st.session_state.messages.append({"role": "assistant", "content": result})

followups_panel()
