"""Fetch the full text of a chunk by id.

Agents see only short snippets from `statute_search`. When they decide they
want full text for a specific hit, they call this. Also useful for following
cross-references the agent spots in a snippet ("see Section 24") — the agent
can call `lookup_section` to get neighbouring chunk ids, then `read_chunk`
each one.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.models import Chunk

logger = logging.getLogger(__name__)


NAME = "read_chunk"

SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": NAME,
        "description": (
            "Fetch the full text of a chunk by its chunk_id. Use after "
            "`statute_search` returns a promising snippet and you need the "
            "complete provision text to ground a claim."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "chunk_id": {
                    "type": "string",
                    "description": "The chunk_id returned by an earlier tool call.",
                },
            },
            "required": ["chunk_id"],
        },
    },
}


async def run(
    session: AsyncSession,
    settings: Settings,
    *,
    chunk_id: str,
    document_ids: list[uuid.UUID] | None = None,
) -> dict[str, Any]:
    try:
        cid = uuid.UUID(chunk_id)
    except ValueError:
        return {"found": False, "message": f"Invalid chunk_id format: {chunk_id!r}."}

    chunk = await session.get(Chunk, cid)
    if not chunk:
        logger.info("read_chunk: chunk_id=%s not found", chunk_id)
        return {"found": False, "message": f"Chunk {chunk_id} does not exist."}

    if document_ids and chunk.document_id not in document_ids:
        return {
            "found": False,
            "message": (
                f"Chunk {chunk_id} exists but is outside the current document filter."
            ),
        }

    logger.info("read_chunk: chunk_id=%s, %d chars", chunk_id, len(chunk.text))
    return {
        "found": True,
        "chunk_id": str(chunk.id),
        "document_id": str(chunk.document_id),
        "act_name": chunk.act_name,
        "section_number": chunk.section_number,
        "section_title": chunk.section_title,
        "pages": f"{chunk.page_start}-{chunk.page_end}",
        "text": chunk.text,
    }
