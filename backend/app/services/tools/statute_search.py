"""Vector + sparse search across all ingested statutes.

Thin agent-facing wrapper over `app.services.rag.retrieve_chunks`. Returns
compact previews (not full chunk text) to keep the agent's context window
small — the agent calls `read_chunk` for full text on the hits it cares about.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings

logger = logging.getLogger(__name__)


NAME = "statute_search"

SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": NAME,
        "description": (
            "Semantic + keyword search across all indexed Indian statutes and case law. "
            "Use for open-ended legal questions where you don't already know the exact "
            "act and section. Returns chunk previews (snippets, not full text); "
            "call `read_chunk` to expand any specific hit."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Natural-language search query. Phrase it like you would phrase "
                        "the legal concept itself (e.g. 'contract without consideration')."
                    ),
                },
                "act_name": {
                    "type": "string",
                    "description": (
                        "Optional: restrict search to a specific act by name "
                        "(matched case-insensitively, partial match allowed). "
                        "Call `list_acts` first if unsure of canonical names."
                    ),
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results to return (default 6, max 12).",
                    "default": 6,
                    "minimum": 1,
                    "maximum": 12,
                },
            },
            "required": ["query"],
        },
    },
}


async def run(
    session: AsyncSession,
    settings: Settings,
    *,
    query: str,
    act_name: str | None = None,
    top_k: int = 6,
    document_ids: list[uuid.UUID] | None = None,
) -> dict[str, Any]:
    """Execute a hybrid retrieval search and return compact previews.

    The `document_ids` filter is passed by the agent runner, not by the LLM —
    it carries the user's per-conversation document scoping.
    """
    from app.services.rag import retrieve_chunks  # local import to avoid cycle

    top_k = max(1, min(int(top_k or 6), 12))

    # Honour act_name filter by narrowing document_ids to docs that match,
    # since chunks' act_name is denormalised from their parent document.
    doc_filter = document_ids
    if act_name:
        from sqlalchemy import select
        from app.models import Chunk

        like = f"%{act_name.strip()}%"
        stmt = select(Chunk.document_id).where(Chunk.act_name.ilike(like)).distinct()
        if document_ids:
            stmt = stmt.where(Chunk.document_id.in_(document_ids))
        matching = (await session.execute(stmt)).scalars().all()
        if not matching:
            logger.info("statute_search: act_name='%s' matched 0 documents", act_name)
            return {"results": [], "note": f"No documents matched act_name '{act_name}'."}
        doc_filter = list(matching)
        logger.info(
            "statute_search: act_name='%s' narrowed to %d document(s)",
            act_name, len(doc_filter),
        )

    # Temporarily override top_k for this retrieval. We don't mutate the global
    # settings — we just pass a shallow override via a copy.
    local_settings = settings.model_copy(update={"rag_top_k": top_k, "rag_context_chunks": top_k})

    retrieved = await retrieve_chunks(session, query, local_settings, doc_filter)
    results = []
    for chunk, score, cos in retrieved[:top_k]:
        snippet = chunk.text.replace("\n", " ").strip()
        if len(snippet) > 280:
            snippet = snippet[:277] + "..."
        results.append({
            "chunk_id": str(chunk.id),
            "document_id": str(chunk.document_id),
            "act_name": chunk.act_name,
            "section_number": chunk.section_number,
            "section_title": chunk.section_title,
            "pages": f"{chunk.page_start}-{chunk.page_end}",
            "snippet": snippet,
            "rrf_score": round(score, 4),
            "cosine_distance": round(cos, 4) if cos is not None else None,
        })
    logger.info("statute_search: query='%s', %d result(s)", query[:80], len(results))
    return {"results": results}
