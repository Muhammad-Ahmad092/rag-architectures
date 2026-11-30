# Graph RAG

**Turn the documents into a knowledge graph, then answer by walking it.** At ingest an LLM reads every passage and extracts entities (people, customers, releases, incidents …) and the relations stated between them, stored in **Neo4j**. At question time the question's entities are matched in the graph. Their neighbourhood, up to `GRAPH_HOPS` away, becomes a list of facts, which are combined with vector search and the passages that mention those entities. Built with **LangChain** (loaders, splitter, embeddings, vector stores, structured output), **Neo4j** and **OpenAI**.

```mermaid
flowchart LR
    subgraph Ingest
      D[(sample_data)] --> C[chunks] --> E[embed] --> VS[(vector store)]
      C --> X[LLM extraction<br/>entities + RELATIONS] --> KG[(Neo4j graph)]
    end
    Q([question]) --> QE[LLM: question entities] --> M[match nodes]
    M --> N[neighbourhood ≤ GRAPH_HOPS<br/>facts G1, G2 …] --> P
    M --> L[passages mentioning<br/>those entities] --> P
    Q --> V[vector search] --> P[prompt:<br/>facts + passages]
    P --> A([answer citing n and Gn])
```

**Why a graph?** Vector search finds passages that *look like* the question. It struggles when the facts sit in different documents and connect only through a shared entity. For example: *"Who wrote the postmortem for the incident fixed in firmware 3.4.2?"* The release notes say 3.4.2 fixes INC-2041, and the postmortem says who wrote INC-2041's postmortem. In the graph that's a two-hop walk:

```
Firmware 3.4.2 -[FIXES]-> INC-2041 <-[WROTE_POSTMORTEM_FOR]- Priya Raman
```

The graph-backed facts reach the prompt even when neither passage is in the vector top-k.

| Stage | What happens |
|---|---|
| **Extract** (ingest) | One structured-output call per chunk (`Extraction` schema): entities with types, and relations as `UPPER_SNAKE_CASE` verbs. Names are cleaned, duplicates and self-loops dropped. Calls run in parallel (`EXTRACT_WORKERS`). |
| **Store** | `(:Entity {key, name, type})-[:REL {type}]->(:Entity)` and `(:Entity)-[:MENTIONED_IN]->(:Chunk {id, source, text})`. `key` is the normalised name, so `INC-2041` and `inc-2041` are one node. Chunk ids match the vector store's. |
| **Match** | The LLM lists the question's entities. Each is matched exactly, or by containment for names of 4+ characters ("Priya" → "priya raman"). |
| **Walk** | Relations within `GRAPH_HOPS` (1–3) of the matched nodes, nearest first, capped at `MAX_FACTS`. |
| **Link** | Up to `GRAPH_CHUNKS` passages that mention the most matched entities. They are added to the vector hits, and duplicates are tagged `vector+graph`. |
| **Answer** | Facts are numbered `[G1] …` and passages `[1] …`. The model is told to chain facts across hops and cite both. |

`RETRIEVAL_MODE` (or the radio in the UI) switches between `hybrid` (the default), `graph` only and `vector` only, so you can ask the same question three ways and compare.

## Design notes

- **Both backends, one model.** Neo4j is the default. `GRAPH_STORE=memory` uses a JSON-backed graph with the same schema and the same queries (exact or containment match, BFS neighbourhood). Tests, CI and the fair-mode eval use it, and it works without Docker.
- **Extraction happens before any reset.** Every chunk is embedded *and* extracted first. Only then are the vector index and the graph rebuilt, so an API failure halfway through leaves both old indexes intact (`ExtractionError` names the chunk).
- **Cypher safety.** All values are parameters. The hop count is the one thing Cypher can't parameterise (`[:REL*1..n]`), so it is validated as an integer 1–3 before being interpolated. Relation types are a *property*, not a relationship type, because extracted types are free text.
- **Write query.** It uses `FOREACH`, so a passage whose entity list comes back empty still gets its relations written.
- **No guessing.** If graph-only mode matches nothing, the LLM isn't called and the answer is "I don't know …".

## Stack

| Part | Choice |
|---|---|
| Framework | **LangChain** 1.x: loaders, `RecursiveCharacterTextSplitter`, embeddings and vector-store integrations, `with_structured_output` |
| Graph | **Neo4j** 5 via the official `neo4j` driver (`execute_query`); `docker-compose.yml` included. Or the in-memory graph. |
| LLM | **OpenAI** `gpt-4o-mini` (extraction, question entities, answers) |
| Embeddings | `openai`, `gemini` (768-d), `cohere`, `voyage`, `huggingface` (default `BAAI/bge-small-en-v1.5`, local) |
| Vector store | `chroma` (default), `faiss`, `qdrant-local`, `lancedb`, `pinecone`, `qdrant-cloud`, `weaviate-cloud` |
| UI | Streamlit: a mode switch, the subgraph behind each answer drawn with Graphviz (matched entities highlighted), numbered facts, passages tagged `vector` / `graph` / `vector+graph`, and every step under the hood |

## Run

```bash
uv sync                               # default stack: HF embeddings + Chroma
cp .env.example .env                  # set OPENAI_API_KEY and NEO4J_PASSWORD (8+ chars)
docker compose up -d                  # Neo4j at bolt://localhost:7687, Browser at :7474
uv run python -m graph_rag.ingest     # index ../sample_data: vectors + graph (1 LLM call per chunk)
uv run streamlit run app.py
```

No Docker? Set `GRAPH_STORE=memory` in `.env` and skip `docker compose`. To explore the graph in Neo4j Browser, try `MATCH p=(:Entity)-[:REL]->(:Entity) RETURN p LIMIT 100`.

Optional extras: `uv sync --extra faiss`, `qdrant`, `lancedb`, `pinecone`, `weaviate`, `openai`, `gemini`, `cohere`, `voyage`, or `--extra all`. With pip: `pip install -r requirements.txt` and `pip install -e .`.

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `OPENAI_API_KEY` | – | Required (extraction, answers; also fair-mode eval) |
| `LLM_MODEL` | `gpt-4o-mini` | |
| `EXTRACT_WORKERS` | `4` | Parallel extraction calls at ingest |
| `GRAPH_STORE` | `neo4j` | `neo4j \| memory` |
| `NEO4J_URI` / `NEO4J_USERNAME` / `NEO4J_PASSWORD` / `NEO4J_DATABASE` | `bolt://localhost:7687` / `neo4j` / – / `neo4j` | The password must match `docker-compose.yml` (it reads the same `.env`) |
| `GRAPH_HOPS` | `2` | 1–3 |
| `MAX_FACTS` | `25` | Facts in the prompt |
| `GRAPH_CHUNKS` | `2` | Extra passages linked through matched entities (0 = off) |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid \| graph \| vector` |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `huggingface` / provider default | `openai \| gemini \| cohere \| voyage \| huggingface` |
| `GEMINI_API_KEY` / `COHERE_API_KEY` / `VOYAGE_API_KEY` | – | That embedding provider |
| `VECTOR_STORE` | `chroma` | Local: `chroma \| faiss \| qdrant-local \| lancedb`; cloud: `pinecone \| qdrant-cloud \| weaviate-cloud` |
| `INDEX_DIR`, `DATA_DIR`, `TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP` | `.index`, `../sample_data`, `4`, `1000`, `150` | Characters |
| `EVAL_LLM`, `ANTHROPIC_API_KEY`, `EVAL_JUDGE_MODEL` | `gpt-4o-mini`, –, `claude-sonnet-5-5` | Evaluation only |

## Tests

```bash
uv sync --extra all --extra dev
uv run pytest -q          # offline: bag-of-words embeddings, scripted extraction LLM, in-memory graph
uv run ruff check . && uv run ruff format --check .
```

`tests/test_pipeline.py` uses a three-document chain (release → incident → postmortem author → manager). It covers:
- Ingest building both stores with shared chunk ids, and relation types being normalised.
- A failed extraction keeping both old indexes.
- 2 hops linking the release to the postmortem author, while 3 hops reach the manager.
- `MAX_FACTS` capping the prompt.
- Graph-linked passages joining the vector hits, with no duplicates.
- Each of the three modes, and the fallback when no entity matches.
- The LLM being skipped when graph-only finds nothing, and the empty-index message.

`tests/test_graphstore.py` covers the memory graph (matching, BFS, ranking, persistence) and the exact Cypher sent to Neo4j: MERGE with normalised keys, `FOREACH` writes, nearest-first ordering and hop validation. `tests/test_extraction.py` covers the cleaning rules.

## Evaluation

```bash
uv sync --extra all --extra eval
uv run python eval/run_eval.py     # fair mode; needs OPENAI_API_KEY + ANTHROPIC_API_KEY
python ../scripts/compare.py       # refresh the root README table
```

Fair mode uses the common `gpt-4o-mini` for extraction and answers, with `bge-small`, `chroma` and the **in-memory** graph, rebuilt in `.index-eval`, so no Docker is needed. Graph facts are passed to RAGAS as an extra context block, since they were in the prompt. Each question's mode, matched entities and facts are saved in `results.json`. `--as-shipped` keeps your `.env`, including Neo4j.

<!-- EVAL_RESULTS -->
_Not run yet. Run `eval/run_eval.py` with your keys._
<!-- /EVAL_RESULTS -->

## Limitations

- **Ingest costs one LLM call per chunk.** `sample_data` is 11 files → 11 chunks → 11 extraction calls (measured), which is fine, but it adds up for large corpora. Use a cheap model and keep `--no-reset` for incremental adds.
- **Extraction quality bounds the graph.** Missed or mis-named entities mean missing edges. There is no entity resolution beyond normalised names ("Halvorsen" vs "Halvorsen Logistics AS" are two nodes, though containment matching helps at query time).
- **No community summaries.** Microsoft's GraphRAG also clusters the graph and summarises communities for global questions ("what are the main themes?"). This folder does local, entity-centred retrieval only.
- **Hub entities flood the neighbourhood.** A node linked to everything (the company name) can fill `MAX_FACTS`. Lower `GRAPH_HOPS` or cap facts.
