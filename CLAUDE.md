# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Code style (applies to every change)

Write the least code that does the job, then stop.

- **Reuse before you write.** Check for an existing helper in the same module (`_rrf_fuse`, `_chunk_to_preview`, `_context_blocks`, `_read_jsonl`) before adding one. Stdlib beats a new dependency; a new dependency is a last resort.
- **No speculative structure.** No interface with one implementation, no factory for one product, no config knob for a value that never changes, no scaffolding "for later". The three-backend split (`mock`/`openai`/`vertex`) is the exception — it already exists and pays for itself.
- **One source of truth per contract.** The citation shape, the context-block shape, and the storage-URI scheme each live in exactly one place. When a producer changes, change every consumer in the same commit — the `mock` backend counts as a consumer.
- **Fix causes, not symptoms.** Before editing a function, grep its callers; one guard in the shared function beats a guard in each caller.
- **Deletion over addition.** Dead defensive branches (`.get(k, fallback)` for a key the only caller always sets) are noise — delete them.
- **Prefer boring.** Someone debugs this at 3am. Comments explain *why*, not *what*.
- **Leave one runnable check** for non-trivial logic (a parser, a regex, a scoring branch): a `_selfcheck()` or an `if __name__ == "__main__"` assert block in the same file. No test framework — there is no suite. Trivial one-liners need no check.
- **Mark deliberate corners** with a `# ponytail:` comment naming the ceiling and the upgrade path (see the bounded `asyncio.gather` in `scripts/eval.py`).

Never simplify away: input validation at trust boundaries, error handling that prevents data loss, or anything explicitly requested.

## Overview

Legal Research RAG for Indian law: a FastAPI backend (pgvector) that ingests PDFs into page-aware, section-tagged chunks and answers questions with citations, plus a Vite + React frontend. Retrieval is hybrid (dense + sparse) with multi-query beam search; an optional agentic ReAct mode with tool-calling and a citation critic can replace the fixed pipeline.

## Commands

All backend commands run from `backend/` with the venv active (`source .venv/bin/activate`).

```bash
# Infra: Postgres with pgvector (required for anything real)
docker compose up -d db

# Backend dev server (auto-creates tables + vector extension + HNSW index on startup)
cd backend && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Frontend dev server (proxies/points at :8000; open http://localhost:5173)
cd frontend && npm install && npm run dev
cd frontend && npm run build     # tsc -b && vite build

# Bulk-ingest PDFs from data/documents/ (run as a module from backend/)
python -m scripts.ingest_local            # ingest new PDFs
python -m scripts.ingest_local --reset    # wipe DB + uploads, re-ingest from scratch
python -m scripts.ingest_local --list     # show DB state only

# Exercise the agentic loop end-to-end (needs LLM_BACKEND=openai + OPENAI_API_KEY)
AGENTIC_MODE=true python -m scripts.agent_smoke
AGENTIC_MODE=true python -m scripts.agent_smoke --stream --question "Section 138 NI Act"
```

There is no test suite. `scripts/agent_smoke.py` is the closest thing to an integration test for the agent path; `scripts/ingest_local.py` is the way to reproduce ingestion locally.

## Configuration & backends

Config is centralized in `app/config.py` (pydantic-settings, loaded from the repo-root `.env` regardless of CWD). Three pluggable backends switch via env vars, each with a `mock` default so the app runs with zero external credentials:

- `EMBEDDING_BACKEND` = `mock` | `openai` | `vertex` (`app/services/embeddings.py`)
- `LLM_BACKEND` = `mock` | `openai` | `vertex` (`app/services/llm.py`)
- `STORAGE_BACKEND` = `local` | `gcs` (`app/services/storage.py`)

With both `mock` backends, embeddings are deterministic hash vectors and the LLM returns a template — retrieval and the UI work, but answers are fake. Set OpenAI or Vertex values in `.env` for real answers.

### Critical gotchas

- **Embedding dimension is fixed at import time.** `app/models.py` reads `EMBEDDING_DIMENSIONS` once (`_EMBED_DIM = get_settings().embedding_dimensions`) to size the `Vector` column. The mock backend produces 768-dim vectors; OpenAI/Vertex may differ. Changing `EMBEDDING_DIMENSIONS` or `EMBEDDING_BACKEND` requires re-ingesting everything — use `ingest_local.py --reset`. Vectors from different backends are not comparable.
- **Agentic mode requires OpenAI.** `AGENTIC_MODE=true` routes `/query` through `app/services/agent.py`. If `LLM_BACKEND != openai`, the agent silently falls back to the classic RAG pipeline (so the flag is safe to leave on, but does nothing without an OpenAI key).
- **Schema is created via `Base.metadata.create_all` on startup, not migrations.** There is no Alembic. Model changes to existing tables won't be applied to an existing DB — recreate the volume (`docker compose down -v`) or the DB.

## Architecture

### Request flow
`app/main.py` wires CORS + two routers under the FastAPI app; `lifespan` calls `init_models()` (`app/db.py`) which creates the `vector` extension, all tables, and the HNSW cosine index.

- **`routers/documents.py`** — PDF upload saves the blob, creates a `Document(status=pending)`, and dispatches ingestion as a **FastAPI BackgroundTask using its own `SessionLocal` session** (not the request session). Also serves document status and the original PDF (`FileResponse` for local, signed-URL redirect for GCS).
- **`routers/query.py`** — `POST /query` (JSON) and `POST /query/stream` (SSE). Both parse an optional `document_ids` filter and delegate to `rag.py`.

### Ingestion pipeline (`app/services/ingest.py`)
`extract_pages` (pypdf, page-aware) → `chunk_pages` (token-target windows with overlap, `chunking.py`) → **statute metadata** (`section_parser.py`: regex-infer `act_name`, locate section headers by char-offset, map each chunk to its `section_number`/`section_title`) → `embed_texts` → persist `Chunk` rows. Metadata is best-effort and nullable so non-statute PDFs still ingest. Ingestion sets `Document.status` through `pending → processing → ready`/`failed`.

### Retrieval (`app/services/rag.py`)
The fixed pipeline, in order:
1. **Beam expansion** — LLM generates `beam_queries-1` query reformulations.
2. **Batch embed** all variants in one call.
3. **Per-beam hybrid** — dense (`Chunk.embedding.cosine_distance`, pgvector) + sparse (raw SQL `to_tsvector`/`ts_rank_cd` FTS). Sparse failures degrade to dense-only.
4. **RRF fusion** (`_rrf_fuse`, `score = Σ 1/(rrf_k + rank)`) merges all ranked lists.
5. **Context filter** — drop chunks whose best cosine distance exceeds `max_cosine_distance` (keeps top-1 if all filtered), then pass to the LLM. The model returns JSON `{answer_markdown, citations}`; citations are validated against the chunk IDs actually in the context window, and out-of-context citations produce warnings.

Retrieval logging is deliberately verbose (per-beam dense/sparse tops, fused ranking) — this is the primary debugging surface.

### Agentic mode (`app/services/agent.py`)
A ReAct loop over four tools (`app/services/tools/`, registered in `tools/registry.py`): `list_acts`, `lookup_section` (deterministic act+section lookup, bypasses vectors), `statute_search` (semantic+keyword), `read_chunk` (expand one chunk). The loop drives OpenAI chat with `tool_choice=auto`, executes tool calls, and treats a tool-free response as the draft answer. A **critic pass** (`_critique`) audits citations against the chunks the agent actually observed and, if it flags issues, grants one revision round. `document_ids` is injected by the runner, never chosen by the LLM. Both `run_agent` (non-streaming) and `stream_agent` (SSE, emits `tool_call`/`tool_result`/`delta`/`done` events) exist; the streaming final answer is currently word-streamed from the already-complete draft, not true token streaming.

### Data model (`app/models.py`)
`Document` (status enum, page_count, storage_uri) 1—N `Chunk`. `Chunk` carries the `Vector` embedding plus page range, `chunk_index`, and nullable statute metadata (`act_name`, `section_number`, `section_title`) indexed by `(act_name, section_number)`.

### Frontend (`frontend/src/`)
`api.ts` is the whole backend contract (types + fetch wrappers + SSE parser for `/query/stream`). `App.tsx` is the single-page UI (upload, poll status, ask, render markdown answer with citations linking to `pdfUrl(docId, page)`). Backend base URL comes from `VITE_API_BASE` (empty = same origin).

## Observability (`app/services/tracing.py`)

Every query, eval row, and ingested PDF writes one **MLflow trace** to the same store the
eval runs use (`data/eval/mlflow.db` by default, `TRACING_ENABLED=false` to switch off).
A trace carries the span tree, per-span latency, token counts, USD cost, the final answer,
and the chunks retrieved:

```
run_query (CHAIN)  tags: mode=rag|agent|eval|ingest, streaming, outcome
├─ retrieve_chunks (RETRIEVER)   outputs = the chunks, with pages/act/section/rrf
├─ query_variants  (CHAT_MODEL)  beam expansion — not free, so it gets its own span
├─ embed_texts     (EMBEDDING)
└─ generate_answer (CHAT_MODEL)  outputs = answer_markdown + citations
```

```bash
mlflow ui --backend-store-uri sqlite:///data/eval/mlflow.db   # from the repo root
python -m scripts.obs                    # aggregates: success rate, p50/p95, tokens, spend
python -m scripts.obs --trace <id>       # one query: answer + chunks it read
```

Rules when touching this:

- **A new LLM/embedding call site must call `set_llm_usage`** or its tokens and cost
  vanish from every total with no error. It is the one place the MLflow attribute keys
  live (`mlflow.llm.model` + provider + `mlflow.chat.tokenUsage`); MLflow prices the call
  itself from those, which is why there is no price table in this repo.
- **Never let MLflow auto-capture a function taking `Settings`** — its repr contains
  `openai_api_key`. Instrumented entry points name their inputs explicitly, which is why
  `run_query`/`retrieve_chunks`/`ingest_document` are thin traced wrappers around private
  `_run_query`/`_retrieve`/`_ingest` bodies.
- **Success is a tag, not an HTTP status.** `rag._outcome` derives `ok` / `no_context` /
  `no_citations` / `bad_citations` from the response in one place; exceptions become
  `state=ERROR` for free.
- Streaming needs `stream_options={"include_usage": true}` on the OpenAI payload, and the
  usage arrives in a final chunk whose `choices` list is empty.
- Traces export on a background queue, so **scripts must call
  `mlflow.flush_trace_async_logging()`** before exiting or the last traces are lost.

## Storage URIs
Blobs are addressed by scheme-prefixed URIs stored on `Document.storage_uri`: `local://<abs-path>` and `gcs://<bucket>/<path>`. `routers/documents.py` and `storage.py` both branch on this prefix — keep them in sync when adding a backend.
