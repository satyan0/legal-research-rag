from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve .env relative to this file so it's found regardless of the CWD
# (e.g. running uvicorn from backend/ vs. the project root).
_ENV_FILE = Path(__file__).parent.parent.parent / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(_ENV_FILE), extra="ignore")

    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/legal_rag"
    database_url_sync: str = "postgresql://postgres:postgres@localhost:5432/legal_rag"

    storage_backend: str = "local"  # local | gcs
    local_storage_dir: str = "./data/uploads"
    gcs_bucket: str | None = None

    embedding_backend: str = "mock"  # mock | openai | vertex
    embedding_dimensions: int = 768
    openai_api_key: str | None = None
    openai_embedding_model: str = "text-embedding-3-small"

    google_cloud_project: str | None = None
    google_cloud_region: str = "us-central1"
    vertex_embedding_model: str = "text-embedding-004"
    vertex_llm_model: str = "gemini-2.0-flash-001"

    llm_backend: str = "mock"  # mock | openai | vertex
    openai_chat_model: str = "gpt-4o-mini"

    rag_top_k: int = 12
    rag_context_chunks: int = 8

    # Hybrid retrieval (dense + sparse BM25/FTS merged with RRF)
    hybrid_retrieval: bool = True
    # Beam search: number of query variants to run (1 = disabled, >1 generates LLM reformulations)
    beam_queries: int = 3
    # Reciprocal Rank Fusion constant (higher = smoother, 60 is standard)
    rrf_k: int = 60
    # Drop chunks whose best cosine distance exceeds this from the LLM context.
    # 0.0 = identical, 0.4 = closely related, 0.7 = loosely related, 1.0 = orthogonal.
    # Set to 2.0 to disable filtering.
    max_cosine_distance: float = 0.7

    # ── Agentic mode (ReAct tool-calling + self-critique) ────────────────────
    # Off by default — flip to true to route /query through the agent loop in
    # app.services.agent.run_agent. Requires LLM_BACKEND=openai.
    agentic_mode: bool = False
    # Hard cap on tool-use iterations per turn. Each iteration is one LLM call
    # that may include multiple tool_calls. Typical answers settle in 2-4.
    agent_max_iterations: int = 6
    # Run a critic pass on the draft answer and (if it flags issues) give the
    # agent one revision round. Adds ~1 extra LLM call per turn.
    agent_enable_critic: bool = True

    # ── Observability (MLflow tracing) ───────────────────────────────────────
    # One trace per query/eval row/ingested doc: latency, tokens, USD cost, the
    # answer, and the chunks retrieved. Empty URI = local sqlite at
    # data/eval/mlflow.db, the same store the eval runs use.
    tracing_enabled: bool = True
    mlflow_tracking_uri: str = ""
    mlflow_experiment: str = "legal-rag"

    cors_origins: str = "http://localhost:5173"

    chunk_target_tokens: int = 600
    chunk_overlap_tokens: int = 80


@lru_cache
def get_settings() -> Settings:
    return Settings()
