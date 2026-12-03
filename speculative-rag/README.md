# Speculative RAG

**Guess the next question and do its work before it's asked.** Conversations about documents are predictable. After "Which firmware fixed INC-2041?", people ask who wrote the postmortem, which customer was hit, and when the fix shipped.

After every answer, this pipeline returns immediately. Then, **in the background**, it asks the LLM for the most likely follow-ups, embeds them, and **retrieves for all of them concurrently** with `asyncio.gather`. In `answer` mode it also pre-generates their answers. The results go into an LRU cache. If the next question matches a prediction, it's a **⚡ cache hit**: retrieval is skipped, and so is the LLM call in `answer` mode. Built in **plain Python + asyncio** on **Groq**.

```mermaid
sequenceDiagram
    participant U as User
    participant P as Pipeline (main path)
    participant B as Background task (own event loop)
    participant C as Prefetch cache
    U->>P: question 1
    P->>C: lookup → miss
    P->>P: retrieve + generate
    P-->>U: answer 1 (returned now)
    P->>B: schedule speculation
    B->>B: predict N follow-ups (JSON)
    par concurrently
        B->>B: retrieve follow-up 1
        B->>B: retrieve follow-up 2
        B->>B: retrieve follow-up N
    end
    B->>C: put predictions (+ answers in answer mode)
    Note over U: user reads, then clicks a 🔮 suggestion or types
    U->>P: question 2 ≈ prediction
    P->>C: lookup → ⚡ hit (exact or cosine ≥ threshold)
    P-->>U: answer 2 without retrieval (or without generation)
```

**On naming:** this folder uses the prefetching definition of speculative RAG: predict the likely follow-ups and fetch their evidence ahead of time. A separate paper, *Speculative RAG* ([Wang et al., 2024](https://arxiv.org/abs/2407.08223)), uses a small "drafter" model to write several answer drafts from document subsets, and a large "verifier" to pick one. Same name, different idea; that one is closer to [branched-rag](../branched-rag/).

## What it adds over the earlier folders

| | Everything so far | speculative-rag |
|---|---|---|
| Work per question | All of it on the user's critical path | Likely next questions are **pre-retrieved (or pre-answered) while the user reads** |
| Concurrency | Sequential calls (branched-rag fans out *within* one question) | Background **asyncio** task *across* questions; N retrievals or answers via `gather` |
| UX | Type the next question | **🔮 Predicted follow-ups as buttons**, which are guaranteed cache hits |
| What a hit saves | n/a | `retrieve` mode: embedding search and store round-trip. `answer` mode: also the LLM call, the big one |

## Design notes

- **Own event loop thread.** `SpeculativeRAG` starts a private asyncio loop on a daemon thread. `answer()` stays a plain sync call (Streamlit, CLI, eval) via `run_coroutine_threadsafe`, while the speculation task keeps running after it returns. `close()` lets in-flight speculation finish, or cancels it, before stopping the loop.
- **Blocking I/O off the loop.** Embedding models and vector-store clients are sync, so they run through `asyncio.to_thread` behind one lock, because not all of them are thread-safe. LLM calls use Groq's native `AsyncGroq`, and N of them run concurrently in `answer` mode. A test proves the overlap by checking peak concurrency.
- **Cache matching.** It first tries an exact match after normalising case and punctuation, which is what the follow-up buttons produce. It then tries the best cosine similarity ≥ `CACHE_THRESHOLD` (0.85) between the question's embedding and a prediction's. The cache is LRU-bounded (`CACHE_SIZE`), tracks hits and misses, and is cleared on re-index, because its passages would point at the old index.
- **Two thresholds, set from measurement.** With local `bge-small`, against the prediction "Who wrote the postmortem for INC-2041?":

  | Incoming question | Cosine |
  |---|---|
  | who wrote the postmortem for INC-2041 | 0.983 |
  | Who authored the INC-2041 postmortem? | 0.979 |
  | Who **reviewed** the postmortem for INC-2041? | **0.942** |
  | How much does the S2 cost? | 0.360 |

  A *different* question can clear 0.85. Reusing its **passages** is fine, because the same documents are relevant. Reusing an answer **pre-generated for the predicted wording** is not. So `CACHE_THRESHOLD` (0.85) gates passage reuse, and a stricter `ANSWER_REUSE_THRESHOLD` (0.97) gates answer reuse. In between, the hit skips retrieval but regenerates the answer for your exact wording. A tested path covers this.
- **Speculation never breaks the main path.** Predictor errors, malformed JSON (parsed leniently: JSON object, bare list, or bulleted lines) and empty predictions are recorded in `last_prefetch`, and the answer is unaffected.
- **Predictions exclude the question just asked** and are deduplicated and capped at `NUM_FOLLOWUPS`. `PREDICT_MODEL` can point at a smaller, cheaper Groq model.

## Stack

| Part | Choice |
|---|---|
| Framework | **None**: plain Python, `asyncio`, `threading` |
| LLM | **Groq** `llama-3.3-70b-versatile` via the `groq` SDK (`AsyncGroq`, JSON mode for predictions) |
| Embeddings | Raw SDKs (as in [naive-rag](../naive-rag/)): `openai`, `gemini`, `cohere`, `voyage`, `huggingface` (default `BAAI/bge-small-en-v1.5`, local) |
| Vector store | Hand-written thin clients: `chroma` (default), `faiss`, `qdrant-local`, `lancedb`, `pinecone`, `qdrant-cloud`, `weaviate-cloud` |
| UI | Streamlit: ⚡ hit / miss badge, a 🔮 follow-up panel (an `st.fragment` polling the background task), cache stats in the sidebar |

## Run

```bash
uv sync                                  # default stack: HF embeddings + Chroma
cp .env.example .env                     # set GROQ_API_KEY
uv run python -m speculative_rag.ingest  # index ../sample_data
uv run streamlit run app.py
```

Ask "Which firmware fixed INC-2041?". While you read the answer, the 🔮 panel fills with predicted follow-ups. Click one: it's a ⚡ hit, and **Under the hood** shows no `retrieve` step. Set `PREFETCH_MODE=answer` to make hits skip generation too.

Optional extras: `uv sync --extra faiss`, `qdrant`, `lancedb`, `pinecone`, `weaviate`, `openai`, `gemini`, `cohere`, `voyage`, or `--extra all`. With pip: `pip install -r requirements.txt` and `pip install -e .`.

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `GROQ_API_KEY` | – | Required |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Answers (and pre-generated answers) |
| `PREDICT_MODEL` | empty (= `LLM_MODEL`) | e.g. `llama-3.1-8b-instant` |
| `SPECULATE` | `true` | Off = a plain single-step RAG |
| `NUM_FOLLOWUPS` | `3` | Predictions per answer (1–8) |
| `PREFETCH_MODE` | `retrieve` | `answer` also pre-generates (N more LLM calls per turn) |
| `CACHE_THRESHOLD` / `CACHE_SIZE` | `0.85` / `32` | Cosine to reuse prefetched passages; LRU entries |
| `ANSWER_REUSE_THRESHOLD` | `0.97` | Cosine to reuse a *pre-generated answer* (answer mode) |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `huggingface` / provider default | `openai \| gemini \| cohere \| voyage \| huggingface` |
| `OPENAI_API_KEY` / `GEMINI_API_KEY` / `COHERE_API_KEY` / `VOYAGE_API_KEY` | – | That embedding provider; OpenAI also for fair-mode eval |
| `VECTOR_STORE` | `chroma` | Local: `chroma \| faiss \| qdrant-local \| lancedb`; cloud: `pinecone \| qdrant-cloud \| weaviate-cloud` |
| `INDEX_DIR`, `DATA_DIR`, `TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP` | `.index`, `../sample_data`, `4`, `800`, `100` | |
| `EVAL_LLM`, `ANTHROPIC_API_KEY`, `EVAL_JUDGE_MODEL` | `gpt-4o-mini`, –, `claude-sonnet-5-5` | Evaluation only |

## Tests

```bash
uv sync --extra all --extra dev
uv run pytest -q          # offline: bag-of-words embedder + async fake LLM
uv run ruff check . && uv run ruff format --check .
```

`tests/test_pipeline.py` covers:
- A miss schedules a prefetch, and the predicted follow-up is then served **without calling `store.search`** (spy).
- Unrelated questions miss.
- `answer` mode skips the LLM on a hit.
- Prefetched answers run concurrently (peak concurrency 3), and `answer()` returns while speculation is still running.
- A predictor failure leaves answers intact.
- Predictions are capped, deduplicated, and exclude the question.
- `parse_followups` handles JSON, fenced JSON, bare lists and bulleted lines.
- The step traces for a hit and for a miss.

`tests/test_cache.py` covers exact and semantic matching, best-match selection, LRU eviction and refresh, and stats.

## Evaluation

```bash
uv sync --extra all --extra eval
uv run python eval/run_eval.py     # fair mode; needs OPENAI_API_KEY + ANTHROPIC_API_KEY
python ../scripts/compare.py       # refresh the root README table
```

The shared questions are independent, not one conversation, so **speculation is off during eval** and the scores measure the base pipeline (top-k, stuffed prompt). That's deliberate. Speculation changes **latency**, not answer quality: a hit reuses retrieval for a near-identical question. Measure the benefit in the app with **Under the hood**, where a hit has no `retrieve` step (and `ms: 0` for generation in `answer` mode).

<!-- EVAL_RESULTS -->
_Not run yet. Run `eval/run_eval.py` with your keys._
<!-- /EVAL_RESULTS -->

## Limitations

- **Spends tokens on guesses.** Every answer triggers a prediction call, plus N answer calls in `answer` mode, whether or not a prediction is used. Cheap with Groq and a small `PREDICT_MODEL`, but not free.
- **Hit rate depends on the conversation.** Exploratory chats hit often, and one-shot lookups never do.
- **A semantic hit can be close but not identical** (see the table above). Passage reuse tolerates that, and answer reuse needs `ANSWER_REUSE_THRESHOLD`. Tune both for your embedder, because cosine scales differ between models.
- **Local savings are small, remote savings are large.** A local Chroma search here takes about 6 ms, so in `retrieve` mode a hit mostly saves cloud-store and remote-embedding round-trips. `answer` mode is where hits save seconds.
- **Single process, in memory.** The cache is per session and lost on restart. A shared deployment would need a shared cache (Redis) and per-user keys.
