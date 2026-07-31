# Legal Research RAG

FastAPI backend with pgvector, PDF ingestion with page-aware chunks, and a Vite + React UI with citations.

## Quick start (local)

1. Copy environment file:

   ```bash
   cp .env.example .env
   ```

2. Start Postgres (and optional MinIO):

   ```bash
   docker compose up -d db
   ```

3. Backend (Python 3.11+):

   ```bash
   cd backend
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```

4. Frontend:

   ```bash
   cd frontend
   npm install
   npm run dev
   ```

5. Open `http://localhost:5173`, upload a PDF, wait for status **ready**, then ask a question.

With `EMBEDDING_BACKEND=mock` and `LLM_BACKEND=mock`, retrieval uses deterministic fake vectors and the LLM returns a template answer—use **OpenAI** or **Vertex** values in `.env` for real answers.

## Observability (MLflow)

Every query, eval row, and ingested PDF writes one **MLflow trace**: end-to-end latency,
per-step latency, token counts, USD cost, the final answer, and the exact chunks the model
read. It's on by default and needs no setup — traces go to `data/eval/mlflow.db`, the same
store the eval runs use.

### Open the UI

```bash
./backend/.venv/bin/mlflow ui --backend-store-uri sqlite:///data/eval/mlflow.db --port 5001
```

Then open `http://localhost:5001`. Port 5000 is usually taken by AirPlay Receiver on macOS,
hence `--port 5001`.

In the UI: pick an experiment on the left — **`legal-rag`** for live queries, **`legal-rag-eval`**
for eval rows — then the **Traces** tab. Two gotchas the first time: the tab defaults to a
**Last hour** filter (widen it), and traces flush on a background queue so a new one takes a
second or two to appear.

Click any trace to get the span tree, with each span's inputs and outputs:

```
run_query (CHAIN)                     11.3s   tags: mode, streaming, outcome
├─ retrieve_chunks (RETRIEVER)         0.9s   outputs: the chunks, with pages/act/section/rrf
│  ├─ query_variants  (CHAT_MODEL)     0.4s   beam expansion — 125 tok
│  └─ embed_texts     (EMBEDDING)      0.2s   45 tok
└─ generate_answer    (CHAT_MODEL)     9.8s   outputs: answer + citations — 6,188 tok
```

Useful filters in the trace search box:

```
tags.mode = 'agent'                # agentic-mode queries only
tags.outcome = 'no_citations'      # answered, but grounded nothing
tags.outcome = 'no_context'        # retrieval came back empty
tags.eval_label = 'fix-citations'  # one eval sweep
```

### Totals from the terminal

The UI is good at one trace and weak at aggregates, so:

```bash
cd backend
python -m scripts.obs                  # last 7 days: success rate, p50/p95, tokens, spend
python -m scripts.obs --days 30
python -m scripts.obs --experiment legal-rag-eval
python -m scripts.obs --trace <id>     # one query: question, answer, chunks it retrieved
```

```
=== last 7 day(s) ===
  traces      142      success 96.5%   error 1  no_citations 3  no_context 1
  latency     p50 3.1s   p95 8.4s   max 14.2s
  tokens      1,240,113 in / 84,002 out
  cost        $0.2314 total   $0.00163 / trace
  by mode     rag 118   agent 24
```

### What counts as a success

`outcome` is tagged from the response, because HTTP 200 doesn't mean the answer was any
good: `ok`, `no_context` (nothing retrieved), `no_citations` (answered but cited nothing),
`bad_citations` (cited something outside the context window). Exceptions show as `ERROR`.

### Cost

MLflow prices each call from the model name and token usage using its own pricing catalog —
there is no price table in this repo, and `mock` backends report no usage, so they cost $0.

> **Known issue:** per-span cost is correct, but MLflow's *rolled-up* trace cost has been
> observed under-reporting on real queries (missing the largest LLM span). Trust the
> per-span numbers; `scripts/obs.py` totals are subject to the same upstream bug. Not yet
> root-caused.

### Turning it off

```bash
TRACING_ENABLED=false          # no tracing at all
MLFLOW_TRACKING_URI=...        # point at a real MLflow server instead of local sqlite
MLFLOW_EXPERIMENT=legal-rag    # experiment name for live queries
```

## GCP deployment

See [infra/README.md](infra/README.md) for Cloud Run, GCS, Cloud SQL, and Secret Manager notes.

## API

- `POST /documents` — multipart PDF upload
- `GET /documents/{id}` — document status
- `GET /documents/{id}/pdf` — download original PDF
- `POST /query` — RAG question with citations
