"""Enumerate which acts are currently indexed.

Lets the agent see what's actually available before guessing an act name,
which avoids the LLM hallucinating "X Act, Year" that we don't have.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any

from sqlalchemy import distinct, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.models import Chunk

logger = logging.getLogger(__name__)


NAME = "list_acts"

SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": NAME,
        "description": (
            "List the acts / statutes currently indexed, with chunk counts. "
            "Call this first if you're unsure whether a given act is available, "
            "or to discover the canonical act name to pass to other tools."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}


async def run(
    session: AsyncSession,
    settings: Settings,
    *,
    document_ids: list[uuid.UUID] | None = None,
) -> dict[str, Any]:
    """Return distinct act names with chunk counts, sorted by count desc."""
    stmt = (
        select(Chunk.act_name, func.count(Chunk.id).label("n"))
        .group_by(Chunk.act_name)
        .order_by(func.count(Chunk.id).desc())
    )
    if document_ids:
        stmt = stmt.where(Chunk.document_id.in_(document_ids))

    rows = (await session.execute(stmt)).all()
    acts = []
    unlabeled = 0
    for name, n in rows:
        if name is None:
            unlabeled = int(n)
        else:
            acts.append({"act_name": name, "chunk_count": int(n)})

    # Also count distinct documents that DO have an act_name.
    doc_stmt = select(func.count(distinct(Chunk.document_id))).where(Chunk.act_name.isnot(None))
    if document_ids:
        doc_stmt = doc_stmt.where(Chunk.document_id.in_(document_ids))
    doc_count = (await session.execute(doc_stmt)).scalar_one()

    logger.info("list_acts: %d act(s), %d unlabeled chunk(s)", len(acts), unlabeled)
    return {
        "acts": acts,
        "labeled_documents": int(doc_count),
        "unlabeled_chunks": unlabeled,
        "note": (
            "Unlabeled chunks come from documents where the parser couldn't infer "
            "an act name (e.g. case-law PDFs, contracts). They're still searchable "
            "via `statute_search`, just not via `lookup_section`."
        ) if unlabeled else None,
    }
