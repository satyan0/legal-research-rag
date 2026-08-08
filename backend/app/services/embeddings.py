import hashlib
import logging
import math
import time
from typing import Any

import httpx
import mlflow
from mlflow.entities import SpanType

from app.config import Settings
from app.services.tracing import set_llm_usage

logger = logging.getLogger(__name__)


def _mock_embedding(text: str, dim: int) -> list[float]:
    h = hashlib.sha256(text.encode("utf-8")).digest()
    out: list[float] = []
    for i in range(dim):
        b = h[i % len(h)]
        out.append((b / 255.0) * 2 - 1)
    # L2 normalize
    norm = math.sqrt(sum(x * x for x in out)) or 1.0
    return [x / norm for x in out]


def embedding_provenance(settings: Settings) -> str:
    """Identity of the vector space `embed_texts` currently produces.

    Vectors made under two different values are not comparable — cosine distance
    between them is noise. Nothing downstream can detect this on its own: the
    dimensions can match exactly (mock and text-embedding-3-small both honour
    EMBEDDING_DIMENSIONS=768), so inserts succeed and retrieval just quietly
    gets worse. Stored per document; checked at startup in db.init_models.
    """
    model = {
        "mock": "hash",
        "openai": settings.openai_embedding_model,
        "vertex": settings.vertex_embedding_model,
    }.get(settings.embedding_backend, "unknown")
    return f"{settings.embedding_backend}:{model}:{settings.embedding_dimensions}"


async def embed_texts(texts: list[str], settings: Settings) -> list[list[float]]:
    if settings.embedding_backend == "mock":
        logger.debug("embed_texts: mock backend, %d text(s), dim=%d", len(texts), settings.embedding_dimensions)
        return [_mock_embedding(t, settings.embedding_dimensions) for t in texts]

    if settings.embedding_backend == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for openai embeddings")
        logger.info("embed_texts: openai backend, %d text(s), model=%s", len(texts), settings.openai_embedding_model)
        t0 = time.perf_counter()
        url = "https://api.openai.com/v1/embeddings"
        headers = {"Authorization": f"Bearer {settings.openai_api_key}", "Content-Type": "application/json"}
        body: dict[str, Any] = {"model": settings.openai_embedding_model, "input": texts}
        if settings.openai_embedding_model.startswith("text-embedding-3"):
            body["dimensions"] = settings.embedding_dimensions
        with mlflow.start_span("embed_texts", span_type=SpanType.EMBEDDING) as span:
            span.set_inputs({"n_texts": len(texts), "model": settings.openai_embedding_model})
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(url, headers=headers, json=body)
                resp.raise_for_status()
                data = resp.json()
            set_llm_usage(span, settings.openai_embedding_model, data.get("usage"))
        items = sorted(data["data"], key=lambda x: x["index"])
        out = [item["embedding"] for item in items]
        logger.info("embed_texts: openai returned %d vector(s) in %.2fs", len(out), time.perf_counter() - t0)
        for i, vec in enumerate(out):
            if len(vec) != settings.embedding_dimensions:
                raise ValueError(
                    f"Embedding dimension mismatch: got {len(vec)}, expected {settings.embedding_dimensions}. "
                    "Adjust EMBEDDING_DIMENSIONS or model settings."
                )
        return out

    if settings.embedding_backend == "vertex":
        return await _vertex_embed(texts, settings)

    raise ValueError(f"Unknown embedding backend: {settings.embedding_backend}")


async def _vertex_embed(texts: list[str], settings: Settings) -> list[list[float]]:
    try:
        import vertexai  # type: ignore
        from vertexai.language_models import TextEmbeddingModel  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("vertexai SDK not installed") from e

    if not settings.google_cloud_project:
        raise ValueError("GOOGLE_CLOUD_PROJECT is required for vertex embeddings")

    logger.info("embed_texts: vertex backend, %d text(s), model=%s", len(texts), settings.vertex_embedding_model)
    t0 = time.perf_counter()
    vertexai.init(project=settings.google_cloud_project, location=settings.google_cloud_region)
    model = TextEmbeddingModel.from_pretrained(settings.vertex_embedding_model)
    batch_size = 16
    all_vecs: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        res = model.get_embeddings(batch)
        all_vecs.extend([list(e.values) for e in res])
        logger.debug("embed_texts: vertex batch %d-%d done", i, i + len(batch))
    logger.info("embed_texts: vertex returned %d vector(s) in %.2fs", len(all_vecs), time.perf_counter() - t0)
    return all_vecs


# ── Self-check ────────────────────────────────────────────────────────────────
# Run with: python -m app.services.embeddings

if __name__ == "__main__":
    _mock = Settings(embedding_backend="mock", embedding_dimensions=768)
    _oai = Settings(embedding_backend="openai", openai_embedding_model="text-embedding-3-small",
                    embedding_dimensions=768)

    # The whole point: same dimension, different vector space, must not collide.
    assert embedding_provenance(_mock) != embedding_provenance(_oai)
    # Model swap within one backend is also a new vector space.
    assert embedding_provenance(_oai) != embedding_provenance(
        Settings(embedding_backend="openai", openai_embedding_model="text-embedding-3-large",
                 embedding_dimensions=768)
    )
    assert embedding_provenance(_mock) == embedding_provenance(_mock)

    assert len(_mock_embedding("x", 768)) == 768
    assert abs(sum(v * v for v in _mock_embedding("x", 768)) - 1.0) < 1e-9, "must be L2-normalized"
    print("embeddings self-check OK")
