from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.config import get_settings
from app.models import Base, Chunk  # noqa: F401 - register Chunk for create_all
from app.services.embeddings import embedding_provenance

settings = get_settings()

engine = create_async_engine(
    settings.database_url,
    poolclass=NullPool,
)

SessionLocal = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


async def ensure_vector_extension() -> None:
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))


async def init_models() -> None:
    await ensure_vector_extension()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        try:
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
                    "ON chunks USING hnsw (embedding vector_cosine_ops)"
                )
            )
        except Exception:
            # Older pgvector or permission limits — dense scans still work for dev.
            pass

        # There is no migration tool here, so create_all won't touch an existing
        # `documents` table. This one is additive and idempotent.
        await conn.execute(
            text("ALTER TABLE documents ADD COLUMN IF NOT EXISTS embed_model VARCHAR(128)")
        )
        await _assert_one_vector_space(conn)


async def _assert_one_vector_space(conn) -> None:
    """Refuse to serve a DB holding vectors from more than one embedding model.

    Swapping EMBEDDING_BACKEND without re-ingesting is otherwise silent: the
    dimensions can match, so inserts succeed, the HNSW index accepts the rows,
    and cosine distance is computed across two unrelated vector spaces forever.
    Retrieval quality just drops, with nothing in the logs to blame.
    """
    current = embedding_provenance(settings)
    rows = await conn.execute(
        text("SELECT DISTINCT embed_model FROM documents WHERE embed_model IS NOT NULL")
    )
    stale = {r[0] for r in rows} - {current}
    if stale:
        raise RuntimeError(
            f"embedding mismatch: documents were embedded with {sorted(stale)}, "
            f"but the current config produces '{current}'. Vectors from different "
            "models are not comparable. Re-ingest with:\n"
            "    python -m scripts.ingest_local --reset"
        )


@asynccontextmanager
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with SessionLocal() as session:
        yield session
