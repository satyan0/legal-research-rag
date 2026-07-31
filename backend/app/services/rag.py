"""RAG retrieval with hybrid dense+sparse search and multi-query beam search.

Pipeline:
  1. Beam expansion  — generate N query reformulations via LLM (beam_queries setting)
  2. Batch embed     — embed all query variants in one API call
  3. Per-beam hybrid — for each variant run dense (cosine) + sparse (FTS ts_rank_cd)
  4. RRF fusion      — merge all ranked lists with Reciprocal Rank Fusion
  5. LLM answer      — pass top-K fused chunks to the chat model
"""
from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncGenerator
from typing import Any

import mlflow
from mlflow.entities import SpanType
from sqlalchemy import Select, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.models import Chunk
from app.schemas import ChunkPreview, CitationItem, QueryResponse
from app.services.embeddings import embed_texts
from app.services.llm import generate_answer_json, generate_query_variants, stream_answer
from app.services.tracing import chunk_documents

logger = logging.getLogger(__name__)


# ── Dense retrieval ───────────────────────────────────────────────────────────

async def _dense_retrieve(
    session: AsyncSession,
    query_vec: list[float],
    document_ids: list[uuid.UUID] | None,
    limit: int,
) -> list[tuple[Chunk, int, float]]:
    """Return (chunk, 1-based rank, cosine_distance) ordered by similarity.

    cosine_distance: 0 = identical, 1 = orthogonal, 2 = opposite.
    Anything > ~0.7 on real embeddings is usually noise.
    """
    distance = Chunk.embedding.cosine_distance(query_vec).label("cdist")
    stmt = (
        select(Chunk, distance)
        .order_by(distance)
        .limit(limit)
    )
    if document_ids:
        stmt = stmt.where(Chunk.document_id.in_(document_ids))
    result = await session.execute(stmt)
    rows = result.all()
    return [(chunk, i + 1, float(d)) for i, (chunk, d) in enumerate(rows)]


# ── Sparse retrieval (PostgreSQL full-text search) ────────────────────────────

async def _sparse_retrieve(
    session: AsyncSession,
    query_text: str,
    document_ids: list[uuid.UUID] | None,
    limit: int,
) -> list[tuple[Chunk, int, float]]:
    """Return (chunk, 1-based rank, fts_score) ordered by ts_rank_cd (BM25-like)."""
    doc_filter = ""
    params: dict[str, Any] = {"q": query_text, "lim": limit}

    if document_ids:
        doc_filter = "AND document_id = ANY(:doc_ids)"
        params["doc_ids"] = document_ids

    sql = text(f"""
        SELECT id,
               ts_rank_cd(
                   to_tsvector('english', text),
                   plainto_tsquery('english', :q)
               ) AS score
        FROM   chunks
        WHERE  to_tsvector('english', text) @@ plainto_tsquery('english', :q)
        {doc_filter}
        ORDER  BY score DESC
        LIMIT  :lim
    """)

    result = await session.execute(sql, params)
    id_score: list[tuple[uuid.UUID, float]] = [(row[0], float(row[1])) for row in result]
    if not id_score:
        return []

    ids = [cid for cid, _ in id_score]
    score_map = {cid: s for cid, s in id_score}
    chunks_result = await session.execute(select(Chunk).where(Chunk.id.in_(ids)))
    chunks_by_id = {c.id: c for c in chunks_result.scalars().all()}
    ordered = [chunks_by_id[cid] for cid in ids if cid in chunks_by_id]
    return [(c, i + 1, score_map[c.id]) for i, c in enumerate(ordered)]


# ── Reciprocal Rank Fusion ────────────────────────────────────────────────────

def _rrf_fuse(
    ranked_lists: list[list[tuple[Chunk, int, float]]],
    k: int = 60,
) -> list[tuple[Chunk, float]]:
    """Merge ranked lists with RRF: score = Σ 1 / (k + rank).

    Returns (chunk, fused_score) ordered by descending score.
    """
    scores: dict[uuid.UUID, float] = {}
    chunks: dict[uuid.UUID, Chunk] = {}

    for ranked_list in ranked_lists:
        for chunk, rank, _raw_score in ranked_list:
            cid = chunk.id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            chunks[cid] = chunk

    sorted_ids = sorted(scores, key=scores.__getitem__, reverse=True)
    return [(chunks[cid], scores[cid]) for cid in sorted_ids]


def _fmt_preview(chunk: Chunk, max_len: int = 70) -> str:
    """First-line preview of a chunk for log readability."""
    snippet = chunk.text.replace("\n", " ").strip()
    if len(snippet) > max_len:
        snippet = snippet[: max_len - 1] + "…"
    return snippet


# ── Main retrieval entry-point ────────────────────────────────────────────────

async def retrieve_chunks(
    session: AsyncSession,
    question: str,
    settings: Settings,
    document_ids: list[uuid.UUID] | None,
) -> list[tuple[Chunk, float, float | None]]:
    """Return list of (chunk, rrf_score, best_cosine_distance).

    best_cosine_distance is the lowest cosine distance the chunk achieved across
    any beam (None if it only came from sparse retrieval).

    Thin traced wrapper: every caller (including scripts/eval.py) gets the retriever
    span, and `_retrieve` stays free of instrumentation. Inputs are named explicitly
    because MLflow's automatic capture would serialize `settings` — API key included.
    """
    with mlflow.start_span("retrieve_chunks", span_type=SpanType.RETRIEVER) as span:
        span.set_inputs({
            "question": question,
            "hybrid": settings.hybrid_retrieval,
            "beam_queries": settings.beam_queries,
            "top_k": settings.rag_top_k,
            "document_ids": [str(d) for d in document_ids] if document_ids else None,
        })
        retrieved = await _retrieve(session, question, settings, document_ids)
        span.set_outputs(chunk_documents(retrieved))
        return retrieved


async def _retrieve(
    session: AsyncSession,
    question: str,
    settings: Settings,
    document_ids: list[uuid.UUID] | None,
) -> list[tuple[Chunk, float, float | None]]:
    t0 = time.perf_counter()

    n_extra = settings.beam_queries - 1
    variants: list[str] = []
    if n_extra > 0:
        variants = await generate_query_variants(question, n_extra, settings)

    seen: set[str] = {question}
    queries = [question]
    for v in variants:
        if v not in seen:
            seen.add(v)
            queries.append(v)

    logger.info(
        "retrieve: %d beam(s) — hybrid=%s, rrf_k=%d, top_k=%d",
        len(queries), settings.hybrid_retrieval, settings.rrf_k, settings.rag_top_k,
    )
    for i, q in enumerate(queries):
        logger.info("  beam[%d] query: %s", i, q[:120])

    all_vecs = await embed_texts(queries, settings)

    per_beam_limit = settings.rag_top_k * 2
    all_ranked_lists: list[list[tuple[Chunk, int, float]]] = []
    best_cos_by_chunk: dict[uuid.UUID, float] = {}

    for i, (q_text, q_vec) in enumerate(zip(queries, all_vecs)):
        dense = await _dense_retrieve(session, q_vec, document_ids, per_beam_limit)

        if dense:
            top = dense[:5]
            logger.info(
                "  beam[%d] DENSE   top%d cosine distances: %s",
                i, len(top), ", ".join(f"{d:.3f}" for _, _, d in top),
            )
            for chunk, rank, dist in top:
                logger.info(
                    "    #%d  d=%.3f  p.%d-%d  %s",
                    rank, dist, chunk.page_start, chunk.page_end, _fmt_preview(chunk),
                )
            for chunk, _rank, dist in dense:
                prev = best_cos_by_chunk.get(chunk.id)
                if prev is None or dist < prev:
                    best_cos_by_chunk[chunk.id] = dist
        else:
            logger.info("  beam[%d] DENSE   no results", i)

        all_ranked_lists.append(dense)

        if settings.hybrid_retrieval:
            try:
                sparse = await _sparse_retrieve(session, q_text, document_ids, per_beam_limit)
                if sparse:
                    top = sparse[:5]
                    logger.info(
                        "  beam[%d] SPARSE  top%d ts_rank scores: %s",
                        i, len(top), ", ".join(f"{s:.4f}" for _, _, s in top),
                    )
                    for chunk, rank, score in top:
                        logger.info(
                            "    #%d  s=%.4f  p.%d-%d  %s",
                            rank, score, chunk.page_start, chunk.page_end, _fmt_preview(chunk),
                        )
                    all_ranked_lists.append(sparse)
                else:
                    logger.info("  beam[%d] SPARSE  no results (query had no FTS-indexable terms)", i)
            except Exception as exc:
                logger.warning("beam[%d] sparse retrieval failed, dense only: %s", i, exc)

    fused = _rrf_fuse(all_ranked_lists, k=settings.rrf_k)
    final_pairs = fused[: settings.rag_top_k]

    logger.info("retrieve: ── FUSED RANKING (top %d of %d unique) ──", len(final_pairs), len(fused))
    for rank, (chunk, score) in enumerate(final_pairs, 1):
        cos = best_cos_by_chunk.get(chunk.id)
        cos_str = f"cos={cos:.3f}" if cos is not None else "cos=  N/A (sparse-only)"
        logger.info(
            "  #%2d  rrf=%.4f  %s  p.%d-%d  %s",
            rank, score, cos_str, chunk.page_start, chunk.page_end, _fmt_preview(chunk),
        )

    logger.info(
        "retrieve: fused %d list(s) → %d unique chunks → returning top %d  (%.2fs)",
        len(all_ranked_lists), len(fused), len(final_pairs), time.perf_counter() - t0,
    )

    return [(chunk, score, best_cos_by_chunk.get(chunk.id)) for chunk, score in final_pairs]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _chunk_to_preview(c: Chunk, max_len: int = 900) -> ChunkPreview:
    text = c.text if len(c.text) <= max_len else c.text[: max_len - 3] + "..."
    return ChunkPreview(
        id=str(c.id),
        document_id=str(c.document_id),
        chunk_index=c.chunk_index,
        page_start=c.page_start,
        page_end=c.page_end,
        text=text,
    )


# ── Query runner ──────────────────────────────────────────────────────────────

def _filter_for_context(
    retrieved: list[tuple[Chunk, float, float | None]],
    settings: Settings,
) -> list[tuple[Chunk, float, float | None]]:
    """Filter context to chunks meeting the cosine-distance threshold.

    Falls back to top-1 chunk if everything is filtered out (so the LLM
    always has SOME context to ground on).
    """
    max_dist = settings.max_cosine_distance
    kept = []
    for chunk, score, cos in retrieved[: settings.rag_context_chunks]:
        if cos is None:
            kept.append((chunk, score, cos))
            continue
        if cos <= max_dist:
            kept.append((chunk, score, cos))
        else:
            logger.info(
                "context filter: dropping chunk %s (cos=%.3f > %.3f) p.%d-%d",
                chunk.id, cos, max_dist, chunk.page_start, chunk.page_end,
            )
    if not kept and retrieved:
        logger.warning(
            "context filter: ALL chunks above threshold %.3f — keeping top-1 to avoid empty context",
            max_dist,
        )
        kept = [retrieved[0]]
    return kept


def _norm(s: str) -> str:
    """Lowercase + collapse whitespace, so PDF line-wraps don't defeat matching."""
    return " ".join(s.lower().split())


def _quote_supported(quote: str, source_text: str, min_len: int = 12) -> bool:
    """True if `quote` is a substantive verbatim span of `source_text`.

    Short quotes are accepted (too little signal to reject); longer quotes must
    appear as a normalized substring of the cited excerpt.
    """
    q = _norm(quote)
    if len(q) < min_len:
        return True
    return q in _norm(source_text)


# ── Context blocks & citations ────────────────────────────────────────────────

def _context_blocks(context: list[tuple[Chunk, float, float | None]]) -> list[dict[str, Any]]:
    """Serialize the context window for the LLM.

    Each excerpt gets a short tag (S1, S2, …) the model cites instead of a UUID —
    LLMs echo tags reliably but transcribe UUIDs badly. We resolve the tag back to
    the real chunk in code, so the model never sees or types an id.
    """
    return [
        {
            "tag": f"S{i + 1}",
            "id": str(c.id),
            "document_id": str(c.document_id),
            "page_start": c.page_start,
            "page_end": c.page_end,
            "text": c.text,
        }
        for i, (c, _, _) in enumerate(context)
    ]


def _parse_citations(
    citations_raw: Any,
    context_blocks: list[dict[str, Any]],
) -> tuple[list[CitationItem], list[str]]:
    """Resolve model-emitted {source, quote} pairs against the context window.

    Returns (citations, warnings). A warning means the *reference* was broken —
    an unknown tag — and the citation is dropped. Quote mismatches are kept as a
    separate `quote_verified` signal: the reference is still valid (right chunk
    and page) even when the quote is loose.
    """
    tag_map = {b["tag"]: b for b in context_blocks}
    citations: list[CitationItem] = []
    warnings: list[str] = []

    for item in citations_raw or []:
        if not isinstance(item, dict):
            continue
        tag = str(item.get("source", "")).strip()
        blk = tag_map.get(tag)
        if not blk:
            warnings.append(f"Citation source {tag!r} is not a valid excerpt tag.")
            continue
        quote = item.get("quote")
        citations.append(
            CitationItem(
                chunk_id=blk["id"],
                document_id=blk["document_id"],
                pages=f"{blk['page_start']}-{blk['page_end']}",
                quote=quote,
                # Deterministic — catches paraphrase/fabrication regardless of model.
                quote_verified=_quote_supported(str(quote), blk["text"]) if quote else None,
            )
        )
    return citations, warnings


def _outcome(resp: QueryResponse) -> str:
    """Coarse success signal for the traces — an HTTP 200 is not the same as a good answer.

    Derived from the response in one place rather than tagged at each branch, so the
    agentic path is classified by the same rule as the fixed pipeline.
    """
    if not resp.retrieved_chunks:
        return "no_context"
    if resp.citation_warnings:
        return "bad_citations"
    if not resp.citations:
        return "no_citations"
    return "ok"


async def run_query(
    session: AsyncSession,
    question: str,
    settings: Settings,
    document_ids: list[uuid.UUID] | None,
) -> QueryResponse:
    """Traced entry point for POST /query — one MLflow trace per call."""
    with mlflow.start_span("run_query", span_type=SpanType.CHAIN) as span:
        span.set_inputs({"question": question, "document_ids": [str(d) for d in document_ids] if document_ids else None})
        mlflow.update_current_trace(
            tags={"mode": "agent" if settings.agentic_mode else "rag", "streaming": "false"}
        )
        resp = await _run_query(session, question, settings, document_ids)
        span.set_outputs({
            "answer_markdown": resp.answer_markdown,
            "citations": [c.model_dump() for c in resp.citations],
            "citation_warnings": resp.citation_warnings,
        })
        mlflow.update_current_trace(tags={"outcome": _outcome(resp)})
        return resp


async def _run_query(
    session: AsyncSession,
    question: str,
    settings: Settings,
    document_ids: list[uuid.UUID] | None,
) -> QueryResponse:
    preview = question[:80] + ("…" if len(question) > 80 else "")
    logger.info("run_query: '%s'", preview)

    # Agentic mode: route through the ReAct tool-calling agent instead of
    # the fixed retrieval-then-answer pipeline. Falls back to RAG inside
    # run_agent if the LLM backend isn't OpenAI.
    if settings.agentic_mode:
        logger.info("run_query: agentic_mode=True, delegating to run_agent")
        from app.services.agent import run_agent
        return await run_agent(session, question, settings, document_ids)

    retrieved = await retrieve_chunks(session, question, settings, document_ids)
    if not retrieved:
        logger.warning("run_query: no chunks retrieved, returning empty response")
        return QueryResponse(
            answer_markdown="No indexed content matched this question. Upload a PDF and wait until status is **ready**.",
            citations=[],
            retrieved_chunks=[],
            citation_warnings=[],
        )

    context = _filter_for_context(retrieved, settings)
    logger.info(
        "run_query: %d/%d chunks pass relevance threshold (max_cos=%.2f)",
        len(context), len(retrieved[: settings.rag_context_chunks]), settings.max_cosine_distance,
    )

    context_blocks = _context_blocks(context)

    logger.info(
        "run_query: calling LLM backend='%s' with %d context chunk(s)",
        settings.llm_backend, len(context_blocks),
    )
    t_llm = time.perf_counter()
    raw = await generate_answer_json(context_blocks, question, settings)
    logger.info("run_query: LLM responded in %.2fs", time.perf_counter() - t_llm)

    answer = str(raw.get("answer_markdown", "")).strip() or "Empty model response."
    citations, warnings = _parse_citations(raw.get("citations"), context_blocks)
    for w in warnings:
        logger.warning("run_query: citation warning — %s", w)

    logger.info(
        "run_query: done — %d citation(s), %d warning(s)",
        len(citations), len(warnings),
    )
    return QueryResponse(
        answer_markdown=answer,
        citations=citations,
        retrieved_chunks=[_chunk_to_preview(c) for c, _, _ in retrieved],
        citation_warnings=warnings,
    )


# ── Streaming query ───────────────────────────────────────────────────────────

async def stream_query(
    session: AsyncSession,
    question: str,
    settings: Settings,
    document_ids: list[uuid.UUID] | None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Traced entry point for POST /query/stream.

    Reassembles the streamed deltas into the final answer so the trace records what the
    user actually saw — the deltas themselves are not worth storing individually.
    """
    with mlflow.start_span("stream_query", span_type=SpanType.CHAIN) as span:
        span.set_inputs({"question": question, "document_ids": [str(d) for d in document_ids] if document_ids else None})
        mlflow.update_current_trace(
            tags={"mode": "agent" if settings.agentic_mode else "rag", "streaming": "true"}
        )
        parts: list[str] = []
        outcome = "no_context"
        async for event in _stream_query(session, question, settings, document_ids):
            if event["type"] == "delta":
                parts.append(event["content"])
            elif event["type"] == "done":
                outcome = "ok" if event.get("retrieved_chunks") else "no_context"
            yield event
        span.set_outputs({"answer_markdown": "".join(parts)})
        mlflow.update_current_trace(tags={"outcome": outcome})


async def _stream_query(
    session: AsyncSession,
    question: str,
    settings: Settings,
    document_ids: list[uuid.UUID] | None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Async generator emitting SSE-ready dicts.

    Event shapes:
      {"type": "status",  "message": str}
      {"type": "delta",   "content": str}
      {"type": "done",    "retrieved_chunks": [...], "citations": [], "citation_warnings": []}
      {"type": "error",   "message": str}
    """
    # Agentic mode: route through the streaming agent, which additionally
    # emits {"type": "tool_call", ...} and {"type": "tool_result", ...} events.
    if settings.agentic_mode:
        logger.info("stream_query: agentic_mode=True, delegating to stream_agent")
        from app.services.agent import stream_agent
        async for ev in stream_agent(session, question, settings, document_ids):
            yield ev
        return

    yield {"type": "status", "message": "Retrieving relevant passages…"}

    retrieved = await retrieve_chunks(session, question, settings, document_ids)

    if not retrieved:
        logger.warning("stream_query: no chunks retrieved")
        yield {"type": "delta", "content": "No indexed content matched this question. Upload a PDF and wait until status is **ready**."}
        yield {"type": "done", "retrieved_chunks": [], "citations": [], "citation_warnings": []}
        return

    context = _filter_for_context(retrieved, settings)
    logger.info(
        "stream_query: %d/%d chunks pass relevance threshold (max_cos=%.2f)",
        len(context), len(retrieved[: settings.rag_context_chunks]), settings.max_cosine_distance,
    )

    context_blocks = _context_blocks(context)

    chunk_previews = [_chunk_to_preview(c).model_dump() for c, _, _ in retrieved]

    yield {"type": "status", "message": f"Found {len(retrieved)} passage(s). Generating answer…"}
    logger.info("stream_query: streaming LLM answer, backend='%s', %d context chunks", settings.llm_backend, len(context_blocks))

    t0 = time.perf_counter()
    token_count = 0
    async for token in stream_answer(context_blocks, question, settings):
        yield {"type": "delta", "content": token}
        token_count += 1

    logger.info("stream_query: streamed %d token(s) in %.2fs", token_count, time.perf_counter() - t0)
    yield {"type": "done", "retrieved_chunks": chunk_previews, "citations": [], "citation_warnings": []}


# ── Self-check ────────────────────────────────────────────────────────────────
# Run with: python -m app.services.rag

if __name__ == "__main__":
    _body = "100. Whoever CAUSES death by doing an act…"
    assert _quote_supported("causes death by\ndoing an act", _body)
    assert not _quote_supported("imprisonment for life for treason", _body)

    _blocks = _context_blocks([])
    assert _blocks == []

    class _FakeChunk:
        id, document_id, page_start, page_end, text = "c1", "d1", 3, 4, _body

    _blocks = _context_blocks([(_FakeChunk(), 0.5, 0.2)])
    assert _blocks[0]["tag"] == "S1"

    _cits, _warns = _parse_citations(
        [
            {"source": "S1", "quote": "whoever causes death"},
            {"source": "S1", "quote": "a quote that is nowhere in the excerpt"},
            {"source": "S9", "quote": "unknown tag"},
            "not a dict",
        ],
        _blocks,
    )
    assert [c.quote_verified for c in _cits] == [True, False]
    assert _cits[0].chunk_id == "c1" and _cits[0].pages == "3-4"
    assert len(_warns) == 1
    print("rag self-check OK")
