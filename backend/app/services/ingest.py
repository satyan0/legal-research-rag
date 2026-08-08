import logging
import time
import uuid

import mlflow
from mlflow.entities import SpanType
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.config import Settings
from app.models import Chunk, Document, DocumentStatus
from app.services.chunking import chunk_pages
from app.services.embeddings import embed_texts, embedding_provenance
from app.services.pdf_extract import extract_pages
from app.services.section_parser import (
    assign_sections_to_chunks,
    extract_sections,
    infer_act_name,
)
from app.services.storage import BlobStorage

logger = logging.getLogger(__name__)


async def ingest_document(session: AsyncSession, storage: BlobStorage, document_id: uuid.UUID, settings: Settings) -> None:
    """Traced wrapper — one trace per PDF, so embedding spend on ingestion shows up
    alongside query spend. Failures re-raise, which marks the trace ERROR."""
    with mlflow.start_span("ingest_document", span_type=SpanType.CHAIN) as span:
        span.set_inputs({"document_id": str(document_id)})
        mlflow.update_current_trace(tags={"mode": "ingest"})
        await _ingest(session, storage, document_id, settings)
        if doc := await session.get(Document, document_id):
            span.set_outputs({"filename": doc.filename, "status": doc.status, "pages": doc.page_count})


async def _ingest(session: AsyncSession, storage: BlobStorage, document_id: uuid.UUID, settings: Settings) -> None:
    doc = await session.get(Document, document_id)
    if not doc:
        logger.warning("ingest_document called for unknown document_id=%s", document_id)
        return

    logger.info("[doc=%s] starting ingestion of '%s'", document_id, doc.filename)
    doc.status = DocumentStatus.processing.value
    doc.error_message = None
    await session.commit()

    try:
        t0 = time.perf_counter()
        pdf_bytes = await storage.read_pdf(doc.storage_uri)
        logger.info("[doc=%s] read PDF %.1f KB (%.2fs)", document_id, len(pdf_bytes) / 1024, time.perf_counter() - t0)

        pages = extract_pages(pdf_bytes)
        doc.page_count = len(pages)
        logger.info("[doc=%s] extracted %d page(s)", document_id, len(pages))

        raw_chunks = chunk_pages(pages, settings)
        if not raw_chunks:
            raise ValueError("No text could be extracted from PDF (empty or image-only).")
        logger.info("[doc=%s] produced %d chunk(s) (target=%d tokens, overlap=%d)", document_id, len(raw_chunks), settings.chunk_target_tokens, settings.chunk_overlap_tokens)

        # ── Statute metadata extraction ────────────────────────────────────────
        # Rebuild the concatenated full-text the chunker saw, so section
        # markers can be located by character offset and mapped onto chunks.
        full_text = "\n\n".join((p.strip() for _, p in pages if p and p.strip()))
        act_name = infer_act_name(doc.title or doc.filename, full_text)
        markers = extract_sections(full_text)
        assign_sections_to_chunks(raw_chunks, full_text, markers)
        logger.info(
            "[doc=%s] statute metadata: act_name=%s, %d section marker(s)",
            document_id, act_name, len(markers),
        )

        await session.execute(delete(Chunk).where(Chunk.document_id == document_id))

        texts = [c["text"] for c in raw_chunks]
        t1 = time.perf_counter()
        vectors = await embed_texts(texts, settings)
        logger.info("[doc=%s] embedded %d chunk(s) via '%s' (%.2fs)", document_id, len(vectors), settings.embedding_backend, time.perf_counter() - t1)

        if len(vectors) != len(raw_chunks):
            raise RuntimeError("Embedding count mismatch")

        for vec, meta in zip(vectors, raw_chunks, strict=True):
            session.add(
                Chunk(
                    document_id=document_id,
                    chunk_index=meta["chunk_index"],
                    page_start=meta["page_start"],
                    page_end=meta["page_end"],
                    text=meta["text"],
                    embedding=vec,
                    act_name=act_name,
                    section_number=meta.get("section_number"),
                    section_title=meta.get("section_title"),
                )
            )

        doc.embed_model = embedding_provenance(settings)
        doc.status = DocumentStatus.ready.value
        await session.commit()
        logger.info("[doc=%s] ingestion complete — status=ready, total=%.2fs", document_id, time.perf_counter() - t0)

    except Exception as e:  # noqa: BLE001
        logger.error("[doc=%s] ingestion failed: %s", document_id, e, exc_info=True)
        doc.status = DocumentStatus.failed.value
        doc.error_message = str(e)
        await session.commit()
        raise


async def load_document_for_response(session: AsyncSession, document_id: uuid.UUID) -> Document | None:
    return await session.get(Document, document_id)
