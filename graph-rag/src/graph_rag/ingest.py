"""Index DATA_DIR into the vector store AND the knowledge graph.

CLI: ``uv run python -m graph_rag.ingest [--no-reset]``

Every chunk is embedded for the vector store and sent to the LLM once to extract entities
and relations. Both happen **before** either store is reset, so a failed embedding or LLM
call leaves the previous vector index and graph intact.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import ConfigError, Settings, get_settings
from .embeddings import EmbedSpec, get_embeddings
from .extraction import extract
from .graphstore import get_graph_store
from .llm import get_llm
from .loaders import LoadReport, load_documents
from .vectorstore import StoreHandle, get_vector_store


class ExtractionError(Exception):
    """The LLM failed while extracting the graph; nothing was overwritten."""


def build_documents(
    docs: list[tuple[str, str]], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """Split on paragraphs, then lines, then words: chunks rarely cut a sentence mid-way."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    out: list[Document] = []
    for source, text in docs:
        for i, piece in enumerate(splitter.split_text(text)):
            out.append(
                Document(
                    page_content=piece, metadata={"source": source, "chunk_id": f"{source}::{i}"}
                )
            )
    return out


def extract_all(llm, chunks: list[Document], workers: int) -> list[tuple[list, list]]:
    """One extraction call per chunk, in parallel; results keep chunk order."""

    def one(doc: Document):
        try:
            return extract(llm, doc.page_content)
        except Exception as exc:  # any provider error: abort before touching the stores
            raise ExtractionError(
                f"Graph extraction failed on {doc.metadata['chunk_id']}: {exc}"
            ) from exc

    if not chunks:
        return []
    with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as pool:
        return list(pool.map(one, chunks))


def ingest(
    settings: Settings,
    embed_spec: EmbedSpec | None = None,
    store: StoreHandle | None = None,
    graph=None,
    llm=None,
    reset: bool = True,
    data_dir: Path | None = None,
) -> LoadReport:
    data_dir = Path(data_dir or settings.data_dir)
    if not data_dir.is_dir():
        raise ConfigError(f"DATA_DIR '{data_dir}' does not exist. Set DATA_DIR in .env.")
    embed_spec = embed_spec or get_embeddings(settings)
    store = store or get_vector_store(settings, embed_spec)
    graph = graph or get_graph_store(settings)
    llm = llm or get_llm(settings)
    docs, report = load_documents(data_dir)
    chunks = build_documents(docs, settings.chunk_size, settings.chunk_overlap)
    vectors = embed_spec.model.embed_documents([c.page_content for c in chunks]) if chunks else []
    extracted = extract_all(llm, chunks, settings.extract_workers)
    if reset:
        store.reset()
        graph.reset()
    store.add(chunks, vectors)
    for doc, (entities, relations) in zip(chunks, extracted, strict=True):
        graph.upsert(
            doc.metadata["chunk_id"],
            doc.metadata["source"],
            entities,
            relations,
            text=doc.page_content,
        )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Index DATA_DIR into the vector store + graph.")
    parser.add_argument("--no-reset", action="store_true", help="append instead of rebuilding")
    args = parser.parse_args(argv)
    settings = get_settings()
    try:
        spec = get_embeddings(settings)
        store = get_vector_store(settings, spec)
        graph = get_graph_store(settings)
        report = ingest(settings, spec, store, graph, reset=not args.no_reset)
    except (ConfigError, ExtractionError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
    g = graph.stats()
    print(
        f"Indexed {len(report.loaded)} files into {settings.vector_store} "
        f"({store.count()} chunks, embedder {spec.name}) and the {settings.graph_store} graph "
        f"({g['entities']} entities, {g['relations']} relations)."
    )
    for path, reason in report.skipped:
        print(f"  skipped {path}: {reason}")
    store.close()
    graph.close()


if __name__ == "__main__":
    main()
