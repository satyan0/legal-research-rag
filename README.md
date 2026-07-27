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

## GCP deployment

See [infra/README.md](infra/README.md) for Cloud Run, GCS, Cloud SQL, and Secret Manager notes.

## API

- `POST /documents` — multipart PDF upload
- `GET /documents/{id}` — document status
- `GET /documents/{id}/pdf` — download original PDF
- `POST /query` — RAG question with citations
