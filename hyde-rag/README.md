# HyDE RAG

**Hypothetical Document Embeddings** ([Gao et al., 2022](https://arxiv.org/abs/2212.10496)). Questions and the documents that answer them look different. "Who should I talk to about the S2?" has little in common, word for word or in embedding space, with an org chart line like "Mei Tanaka, S2 product lead".

HyDE asks the LLM to **write a plausible answer passage first** and searches with *its* embedding. The draft's facts can be wrong. It only has to *look like* the documents that hold the real answer. Built with **LangChain 1.x** and **OpenAI** (`gpt-4o-mini`).

```mermaid
flowchart LR
    Q[Question] --> H["LLM drafts N hypothetical<br/>passages (T=0.7)"]
    H --> E["Embed drafts (+ question)<br/>→ mean → L2-normalise"]
    Q -.->|HYDE_INCLUDE_QUERY| E
    E --> R[Retrieve top-k by vector]
    V[(Vector store)] --> R
    Q --> B["Baseline: question-only<br/>retrieval (no LLM)"]
    V --> B
    R --> G["LLM answers from retrieved<br/>chunks only, with [n] citations"]
    B -.->|shown under the hood| G
```

The drafts are **search-only**. The answer step sees only the retrieved chunks, never the hypothetical text, so invented facts can't leak into the answer. A test checks this.

## What it adds over [simple-rag](../simple-rag/) and [simple-rag-memory](../simple-rag-memory/)

| | simple-rag | simple-rag-memory | hyde-rag |
|---|---|---|---|
| What gets embedded for search | The question | The LLM-rewritten standalone question | The LLM-written **hypothetical answer** (mean with the question) |
| LLM calls per question | 1 | 1–2 | `HYDE_NUM_DOCS` + 1 |
| Helps most when | The question uses the documents' wording | Follow-ups use pronouns | The question's wording differs from the documents' (vague, conceptual, or a "who/what handles X" question) |

On the sample data (local `bge-small`), with **hand-written** drafts standing in for the LLM to show the mechanism:

| Question | Query-only top 3 | HyDE top 3 |
|---|---|---|
| *Who should I talk to about the S2?* | support_tickets 0.549 · faq 0.544 · **org_chart 0.516** | **org_chart 0.652** · support_tickets 0.612 · faq 0.589 |
| *Which customer was hit hardest by the navigation bug?* | support_tickets 0.697 · postmortem 0.641 · release_notes 0.602 | support_tickets 0.755 · postmortem 0.748 · release_notes 0.676 |

In the first case, the document that names the S2 lead moves from third to first. In the second, the right files were already on top, and HyDE gives them higher, closer scores. With your key, the **Compare with query-only retrieval** toggle shows the same comparison live for every question: overlap, and which chunks only HyDE found.

## Design notes

- **Averaged vector, as in the paper.** Drafts are embedded as *documents*, the question as a *query*. Their mean is L2-normalised, since cosine search expects unit vectors. `HYDE_INCLUDE_QUERY=false` searches with the drafts alone.
- **Several drafts** (`HYDE_NUM_DOCS`, 1–5) are sampled at `HYDE_TEMPERATURE` with one batched LangChain call, so they differ and average out each other's invented details. If every draft comes back empty, the pipeline falls back to the plain question vector.
- **One search path for all 7 stores.** LangChain's by-vector search APIs differ per store: different method names, raw distances vs similarities, and Weaviate has no scored variant. The handle injects the HyDE vector as the next query embedding (`PrecomputedEmbeddings.query_override`, cleared in a `finally`). That reuses the same normalised 0–1 relevance path as text search, including the FAISS and LanceDB score fixes.
- **The answering model stays at temperature 0.** Only the drafting is sampled warm.

## Stack

| Part | Choice |
|---|---|
| Framework | **LangChain 1.x** (`langchain-core` LCEL, `.batch` for drafts) |
| LLM | **OpenAI** `gpt-4o-mini`: drafts at T=0.7, answer at T=0 |
| Chunking | `RecursiveCharacterTextSplitter`, 1000 / 150 characters |
| Embeddings | LangChain integrations: `openai`, `gemini` (768-d), `cohere`, `voyage`, `huggingface` (default `BAAI/bge-small-en-v1.5`, local) |
| Vector store | LangChain integrations: `chroma` (default), `faiss`, `qdrant-local`, `lancedb`, `pinecone`, `qdrant-cloud`, `weaviate-cloud` |
| Loaders | Same as the other folders (`.txt .md .pdf .docx .csv .xlsx .html`, plus image captions) |
| UI | Streamlit: HyDE toggle, baseline-compare toggle, a "🧪 Hypothetical document" panel, Under the hood |

## Run

```bash
uv sync                           # default stack: HF embeddings + Chroma
cp .env.example .env              # set OPENAI_API_KEY
uv run python -m hyde_rag.ingest  # index ../sample_data
uv run streamlit run app.py
```

Try "Who should I talk to about the S2?" or "When can customers get help?", then open **Under the hood → baseline** to see what HyDE changed.

Optional extras: `uv sync --extra faiss`, `qdrant`, `lancedb`, `pinecone`, `weaviate`, `gemini`, `cohere`, `voyage`, or `--extra all`. OpenAI embeddings need no extra here. With pip: `pip install -r requirements.txt` and `pip install -e .`.

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `OPENAI_API_KEY` | – | Required: LLM (and `openai` embeddings, fair-mode eval) |
| `LLM_MODEL` | `gpt-4o-mini` | Drafts and answers |
| `HYDE_NUM_DOCS` | `1` | Hypothetical passages per question (1–5) |
| `HYDE_INCLUDE_QUERY` | `true` | Average the question's embedding into the search vector |
| `HYDE_TEMPERATURE` | `0.7` | Draft sampling temperature |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `huggingface` / provider default | `openai \| gemini \| cohere \| voyage \| huggingface` |
| `GEMINI_API_KEY` / `COHERE_API_KEY` / `VOYAGE_API_KEY` | – | Only for that embedding provider |
| `VECTOR_STORE` | `chroma` | Local: `chroma \| faiss \| qdrant-local \| lancedb`; cloud: `pinecone \| qdrant-cloud \| weaviate-cloud` |
| `INDEX_DIR` | `.index` | Persistence for local stores |
| `PINECONE_*`, `QDRANT_*`, `WEAVIATE_*` | – | Cloud stores |
| `DATA_DIR` | `../sample_data` | |
| `TOP_K` | `4` | Chunks retrieved |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Characters |
| `EVAL_LLM`, `ANTHROPIC_API_KEY`, `EVAL_JUDGE_MODEL` | `gpt-4o-mini`, –, `claude-sonnet-5-5` | Evaluation only |

## Tests

```bash
uv sync --extra all --extra dev
uv run pytest -q          # offline: bag-of-words fake embedding + recording fake chat model
uv run ruff check . && uv run ruff format --check .
```

The pipeline tests check that:
- A draft sharing no words with the question still retrieves the right page.
- Drafts never reach the answer prompt.
- `HYDE_NUM_DOCS` drafts are averaged with the query vector.
- An empty draft falls back to the question.
- The baseline comparison and the HyDE toggle work.

Out-of-range relevance scores fail the suite (`filterwarnings`).

## Evaluation

```bash
uv sync --extra all --extra eval
uv run python eval/run_eval.py     # fair mode; needs OPENAI_API_KEY + ANTHROPIC_API_KEY
python ../scripts/compare.py       # refresh the root README table
```

Fair mode uses the common generator (`gpt-4o-mini`) for both drafting and answering, with `bge-small` and `chroma`. `results.json` stores each question's drafts next to its answer.

<!-- EVAL_RESULTS -->
_Not run yet. Run `eval/run_eval.py` with your keys._
<!-- /EVAL_RESULTS -->

## Limitations

- **Extra latency and cost.** Every question pays for `HYDE_NUM_DOCS` draft calls before retrieval can start.
- **A confident wrong draft can mislead retrieval**, for example toward a similar but different product or incident. Averaging in the query vector and using several drafts dampens this, and the baseline panel makes it visible.
- **Little gain when the question already uses the documents' terms.** "Which firmware fixed INC-2041?" is already close to the release notes, and a draft adds cost for little benefit.
- **Domain knowledge matters.** If the LLM has no idea what such a document looks like (internal jargon, codes), the draft is no better than the question.
- **Still one retrieval.** There is no reranking and no answer checking (see [advanced-rag](../advanced-rag/) and [corrective-rag](../corrective-rag/)).
