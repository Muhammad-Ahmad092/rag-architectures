# Branched RAG

**Explore several readings of the question in parallel, then pick the best or merge them.** A broad or ambiguous question, such as "Tell me about the X1" or "What changed in 3.4?", has several reasonable interpretations, and a single embedding query serves at most one of them. Branched RAG asks the LLM for the distinct interpretations. It runs one retrieve-and-draft **branch per interpretation, concurrently**, scores each branch, then either **selects** a clear winner or **merges** the branches that hold up. Built with **LangGraph** (`Send` fan-out) and **Google Gemini**.

```mermaid
flowchart LR
    Q([question]) --> I[interpret:<br/>≤ BRANCHES readings + queries]
    I -->|Send| A[branch A:<br/>retrieve → draft → score]
    I -->|Send| B[branch B:<br/>retrieve → draft → score]
    I -->|Send| C[branch C:<br/>retrieve → draft → score]
    A --> D{decide}
    B --> D
    C --> D
    D -->|best leads by ≥ SELECT_MARGIN| S([select: reuse winner's draft])
    D -->|close scores| M[merge viable branches<br/>over union of passages] --> MA([merged answer])
    D -->|all < MIN_BRANCH_SCORE| N([I don't know])
```

The UI shows one card per branch: its label, its own search query, its score, and ✅ on the branches that made it into the answer. Each branch's draft and the grader's reason are in **Branch drafts**, and the full fan-out is in **Under the hood**.

## What it adds over the earlier folders

| | simple-rag … corrective-rag | branched-rag |
|---|---|---|
| Queries per question | One (possibly rewritten) | **One per interpretation**, run concurrently |
| Ambiguity | Resolved implicitly by whichever chunks embed closest | Made explicit: each reading is named, searched and scored |
| Combining | n/a | **Select** a clear winner, or **merge** close contenders, citing the union of passages |
| Graph shape | Line or loop | **Map-reduce**: dynamic fan-out with `Send`, a reducer collects the branches |

## Design notes

- **Real parallelism.** `Send` launches one `branch` node per interpretation, and LangGraph runs them concurrently. A test proves it with a thread barrier that only clears if all three branches are in flight at once. LLM calls overlap. Vector-store reads are serialised behind a lock, because not every local store client is thread-safe, and they take milliseconds anyway.
- **Deterministic combining.** `decide(scores, margin, minimum)` is a pure function with a parametrized test. The LLM supplies the scores, and code makes the call.
- **Merge hygiene.** Branch drafts cite their *own* passages as [1..k], so those markers are stripped before merging. The merged answer cites the deduplicated union of the chosen branches' passages.
- **Interpretations are capped at `BRANCHES` and deduplicated** case- and whitespace-insensitively. If the model returns none, the question itself becomes the only branch.
- **Temperature 0.** Gemini's chat default (0.7) would make which branch wins vary from run to run.

## Stack

| Part | Choice |
|---|---|
| Orchestration | **LangGraph** 1.x: `Send` fan-out, `Annotated[list, operator.add]` reducer, conditional edges |
| LLM | **Google Gemini** `gemini-flash-latest` via `langchain-google-genai` (interpretations and scores via structured output) |
| Retrieval | LangChain vector-store integrations: `chroma` (default), `faiss`, `qdrant-local`, `lancedb`, `pinecone`, `qdrant-cloud`, `weaviate-cloud` |
| Embeddings | LangChain integrations: `openai`, `gemini` (768-d), `cohere`, `voyage`, `huggingface` (default `BAAI/bge-small-en-v1.5`, local) |
| UI | Streamlit: branch cards, decision badge, branch drafts, full trace |

## Run

```bash
uv sync                               # default stack: HF embeddings + Chroma
cp .env.example .env                  # set GEMINI_API_KEY
uv run python -m branched_rag.ingest  # index ../sample_data
uv run streamlit run app.py
```

Try these:
- "Tell me about the X1": price, specs or incidents?
- "What happened in Rotterdam?"
- "Who leads the S2?": a narrow question, so expect one branch and **select**.

Optional extras: `uv sync --extra faiss`, `qdrant`, `lancedb`, `pinecone`, `weaviate`, `openai`, `cohere`, `voyage`, or `--extra all`. With pip: `pip install -r requirements.txt` and `pip install -e .`.

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `GEMINI_API_KEY` | – | Required (LLM; also `gemini` embeddings) |
| `LLM_MODEL` | `gemini-flash-latest` | Rolling alias; pin a specific id if you prefer |
| `BRANCHES` | `3` | Max interpretations (1–5) |
| `BRANCH_TOP_K` | `3` | Passages per branch |
| `SELECT_MARGIN` | `0.2` | Best must beat the runner-up by this to be selected alone |
| `MIN_BRANCH_SCORE` | `0.3` | Branches below are dropped |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `huggingface` / provider default | `openai \| gemini \| cohere \| voyage \| huggingface` |
| `OPENAI_API_KEY` / `COHERE_API_KEY` / `VOYAGE_API_KEY` | – | That embedding provider; OpenAI also for fair-mode eval |
| `VECTOR_STORE` | `chroma` | Local: `chroma \| faiss \| qdrant-local \| lancedb`; cloud: `pinecone \| qdrant-cloud \| weaviate-cloud` |
| `INDEX_DIR`, `DATA_DIR`, `CHUNK_SIZE`, `CHUNK_OVERLAP` | `.index`, `../sample_data`, `1000`, `150` | |
| `EVAL_LLM`, `ANTHROPIC_API_KEY`, `EVAL_JUDGE_MODEL` | `gpt-4o-mini`, –, `claude-sonnet-5-5` | Evaluation only |

## Tests

```bash
uv sync --extra all --extra dev
uv run pytest -q          # offline: bag-of-words embedding + scripted fake LLM
uv run ruff check . && uv run ruff format --check .
```

`tests/test_pipeline.py` covers:
- The decision function (select, merge, none, a single branch, ordering).
- Each branch retrieving with its own query.
- A clear winner being selected with no merge call.
- Close branches being merged with branch-local citations stripped and passages deduplicated.
- "I don't know" when no branch is viable.
- The barrier-based parallelism check.
- Interpretation capping and deduplication, and the fallback to the question.

## Evaluation

```bash
uv sync --extra all --extra eval
uv run python eval/run_eval.py     # fair mode; needs OPENAI_API_KEY + ANTHROPIC_API_KEY
python ../scripts/compare.py       # refresh the root README table
```

Fair mode runs interpretation, drafting, scoring and merging on the common `gpt-4o-mini`, with `bge-small` and `chroma`. `results.json` records each question's decision and graph path. `--as-shipped` uses Gemini.

<!-- EVAL_RESULTS -->
_Not run yet. Run `eval/run_eval.py` with your keys._
<!-- /EVAL_RESULTS -->

## Limitations

- **Cost scales with `BRANCHES`.** One interpretation call, then a draft and a score per branch, plus a merge when scores are close. Narrow questions still pay for the interpretation call.
- **Merged answers can sprawl** when the readings are unrelated. A higher `SELECT_MARGIN` merges less often.
- **Scores come from the same LLM that drafted.** Self-scoring is lenient; a separate grader model would be stricter.
- **No cross-branch reasoning.** Branches don't see each other, so a two-hop question needs one branch to retrieve both hops (see [adaptive-rag](../adaptive-rag/) and [agentic-rag](../agentic-rag/) for multi-step retrieval).
