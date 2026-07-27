import json
import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.deps import get_db
from app.schemas import QueryRequest, QueryResponse
from app.services.rag import run_query, stream_query

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/query", tags=["query"])


@router.post("", response_model=QueryResponse)
async def query_rag(body: QueryRequest, session: AsyncSession = Depends(get_db)) -> QueryResponse:
    settings = get_settings()
    doc_filter = None
    if body.document_ids:
        try:
            doc_filter = [uuid.UUID(x) for x in body.document_ids]
        except ValueError as e:
            raise HTTPException(status_code=400, detail="Invalid document_ids") from e
    filter_note = f" [{len(doc_filter)} doc filter(s)]" if doc_filter else ""
    logger.info("POST /query: '%s'%s", body.question.strip()[:80], filter_note)
    return await run_query(session, body.question.strip(), settings, doc_filter)


@router.post("/stream")
async def query_rag_stream(
    body: QueryRequest,
    session: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """Server-Sent Events endpoint. Emits:
      data: {"type":"status","message":"..."}
      data: {"type":"delta","content":"<token>"}
      data: {"type":"done","retrieved_chunks":[...],"citations":[],"citation_warnings":[]}
      data: {"type":"error","message":"..."}
    """
    settings = get_settings()
    doc_filter = None
    if body.document_ids:
        try:
            doc_filter = [uuid.UUID(x) for x in body.document_ids]
        except ValueError as e:
            raise HTTPException(status_code=400, detail="Invalid document_ids") from e

    filter_note = f" [{len(doc_filter)} doc filter(s)]" if doc_filter else ""
    logger.info("POST /query/stream: '%s'%s", body.question.strip()[:80], filter_note)

    async def generate():
        try:
            async for event in stream_query(session, body.question.strip(), settings, doc_filter):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            logger.error("stream_query error: %s", exc, exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
