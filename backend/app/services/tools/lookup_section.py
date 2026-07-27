"""Deterministic section lookup by act name + section number.

This is the single biggest accuracy win over plain RAG for bare-act questions.
When the user (or agent) says "Section 138 of the NI Act", we don't need fuzzy
vector search — we just SELECT WHERE act_name ILIKE ... AND section_number = ...
and return the matching chunks concatenated.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.models import Chunk

logger = logging.getLogger(__name__)


NAME = "lookup_section"

SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": NAME,
        "description": (
            "Exact section lookup. Use whenever the user names a specific section "
            "(e.g. 'Section 138 of the NI Act', 'IPC 420'). Bypasses vector search "
            "entirely — returns the actual indexed text of that section. Prefer this "
            "over `statute_search` whenever you have an act + section pair."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "act_name": {
                    "type": "string",
                    "description": (
                        "Act name. Partial / case-insensitive match (e.g. 'Negotiable "
                        "Instruments' will match 'Negotiable Instruments Act, 1881'). "
                        "Call `list_acts` if unsure of available acts."
                    ),
                },
                "section_number": {
                    "type": "string",
                    "description": (
                        "Section number as text — handles letter suffixes. "
                        "Examples: '138', '138A', '376AB', '73'."
                    ),
                },
            },
            "required": ["act_name", "section_number"],
        },
    },
}


async def run(
    session: AsyncSession,
    settings: Settings,
    *,
    act_name: str,
    section_number: str,
    document_ids: list[uuid.UUID] | None = None,
) -> dict[str, Any]:
    """Return all chunks for a given (act_name, section_number)."""
    section_number = section_number.strip().upper()
    like = f"%{act_name.strip()}%"

    stmt = (
        select(Chunk)
        .where(Chunk.act_name.ilike(like))
        .where(Chunk.section_number == section_number)
        .order_by(Chunk.chunk_index)
    )
    if document_ids:
        stmt = stmt.where(Chunk.document_id.in_(document_ids))

    chunks = (await session.execute(stmt)).scalars().all()

    if not chunks:
        logger.info(
            "lookup_section: no chunks for act='%s' section='%s'",
            act_name, section_number,
        )
        return {
            "found": False,
            "message": (
                f"No chunk indexed for {act_name!r}, section {section_number!r}. "
                "Try `list_acts` to see what's available, or use `statute_search`."
            ),
        }

    # Combine consecutive chunks (one logical section may span several).
    combined_text = "\n\n".join(c.text for c in chunks)
    pages = f"{min(c.page_start for c in chunks)}-{max(c.page_end for c in chunks)}"
    canonical_act = chunks[0].act_name or act_name
    section_title = next((c.section_title for c in chunks if c.section_title), None)

    logger.info(
        "lookup_section: act='%s' section='%s' → %d chunk(s), pages %s",
        canonical_act, section_number, len(chunks), pages,
    )

    return {
        "found": True,
        "act_name": canonical_act,
        "section_number": section_number,
        "section_title": section_title,
        "pages": pages,
        "chunk_ids": [str(c.id) for c in chunks],
        "text": combined_text,
    }
