"""Agentic loop: ReAct-style tool calling with self-critique.

Flow:
  1. Send (system, user, plus accumulated history) to the LLM with tools=[...].
  2. If the LLM returns tool_calls, execute each, append `tool` messages, loop.
  3. If the LLM returns content (no tool_calls), that's the draft answer.
  4. (Optional) critic pass — if it flags issues and iterations remain, feed
     them back as a user message and loop once more.
  5. Return the final answer + citations validated against the chunks the
     agent actually observed during its tool calls.

The non-streaming entry point is `run_agent`; the streaming variant
`stream_agent` is a thin generator that emits SSE-style events for tool
calls, tool results, and final-answer deltas.

Mock / non-OpenAI backends fall through to the classic RAG pipeline so
the agentic flag is safe to enable without an OpenAI key.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import mlflow
from mlflow.entities import SpanType
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.models import Chunk
from app.schemas import ChunkPreview, CitationItem, QueryResponse
from app.services.llm import SYSTEM_PROMPT, _parse_json
from app.services.tools import ALL_TOOLS, TOOL_SCHEMAS, get_tool
from app.services.tracing import set_llm_usage

logger = logging.getLogger(__name__)


# ── Prompts ───────────────────────────────────────────────────────────────────

_AGENT_TOOL_GUIDANCE = """\

## How to use your tools

You have access to four tools. Use them deliberately:

1. `list_acts` — Call when you don't know what statutes are indexed.
   It is cheap and grounds the rest of your work.

2. `lookup_section(act_name, section_number)` — Use whenever the user
   names a specific section. Bypasses fuzzy search and returns the actual
   indexed text. Prefer this over `statute_search` when you have a
   concrete section.

3. `statute_search(query, act_name?, top_k?)` — Semantic + keyword search
   for open-ended legal questions. Returns short snippets only.

4. `read_chunk(chunk_id)` — Expand a single chunk to its full text after
   a search snippet looks promising or you need to follow a cross-reference.

Rules of engagement:
- Make as many tool calls as you need. Multi-step is fine — searches
  often reveal cross-references that warrant a second lookup.
- Never invent section numbers, act names, case names, or quotes. Only
  cite things that appear in tool results you have observed in this turn.
- If you cannot ground a claim in a retrieved chunk, say so explicitly
  rather than guessing.
- When finished, respond WITHOUT calling more tools — that is the signal
  that you're ready to give the final answer. Use the answer format
  described in the system prompt above.
"""


AGENT_SYSTEM_PROMPT = SYSTEM_PROMPT + _AGENT_TOOL_GUIDANCE


_CRITIC_PROMPT = """\
You are a strict citation auditor for an Indian-law research assistant.

You will receive:
- The user's question.
- The draft answer the assistant wants to give.
- A list of evidence the assistant actually saw (act_name, section, snippet)
  from its tool calls in this turn.

Check the draft against these criteria:

1. Every substantive legal claim has an inline citation like
   [Act Name, Section X] or [Case Name, (Year) Citation].
2. Every cited act + section appears somewhere in the evidence list.
   If a citation has no matching evidence, flag it as fabricated.
3. The draft uses the MOST SPECIFIC section that the evidence supports
   (not just an umbrella provision when a sub-section exists).
4. If the question touches criminal law and the date of the alleged act
   could matter, the draft acknowledges the IPC→BNS transition (1 Jul 2024).
5. The draft does not invent case names, years, or citation numbers.

Respond ONLY with a JSON object:
{
  "ok": <bool>,             // true if no issues
  "issues": [<string>],     // empty if ok
  "suggestions": [<string>] // concrete fixes / additional tool calls to try
}
"""


# ── OpenAI helpers ────────────────────────────────────────────────────────────


async def _openai_chat(
    messages: list[dict[str, Any]],
    settings: Settings,
    *,
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.2,
    response_format: dict[str, Any] | None = None,
    timeout: float = 120.0,
    span_name: str = "agent_llm",
) -> dict[str, Any]:
    """The single OpenAI chokepoint for the agent — ReAct loop, critic, and both
    streaming continuations all route through here, so tracing it covers every call."""
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required for agentic mode")

    payload: dict[str, Any] = {
        "model": settings.openai_chat_model,
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if response_format:
        payload["response_format"] = response_format

    with mlflow.start_span(span_name, span_type=SpanType.CHAT_MODEL) as span:
        span.set_inputs({"messages": messages, "n_tools": len(tools or [])})
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.openai_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            if not r.is_success:
                raise ValueError(f"OpenAI API error {r.status_code}: {r.text}")
            data = r.json()
        set_llm_usage(span, settings.openai_chat_model, data.get("usage"))
        span.set_outputs(data["choices"][0]["message"])
        return data


# ── Tool execution ────────────────────────────────────────────────────────────


async def _execute_tool_call(
    session: AsyncSession,
    settings: Settings,
    tool_name: str,
    raw_arguments: str,
    document_ids: list[uuid.UUID] | None,
) -> dict[str, Any]:
    """Run a single tool call and return its result dict (or an error payload).

    Traced wrapper — the span is what makes the ReAct trajectory readable in MLflow.
    """
    with mlflow.start_span(f"tool:{tool_name}", span_type=SpanType.TOOL) as span:
        span.set_inputs({"arguments": raw_arguments})
        result = await _run_tool(session, settings, tool_name, raw_arguments, document_ids)
        span.set_outputs(result)
        return result


async def _run_tool(
    session: AsyncSession,
    settings: Settings,
    tool_name: str,
    raw_arguments: str,
    document_ids: list[uuid.UUID] | None,
) -> dict[str, Any]:
    tool = get_tool(tool_name)
    if not tool:
        return {"error": f"Unknown tool '{tool_name}'. Available: {[t.name for t in ALL_TOOLS]}"}

    try:
        args = json.loads(raw_arguments) if raw_arguments else {}
    except json.JSONDecodeError as exc:
        return {"error": f"Could not parse tool arguments as JSON: {exc}"}

    # All tools take an optional document_ids kwarg, supplied by the runner
    # (NOT by the LLM — it's the user's per-query doc filter).
    args["document_ids"] = document_ids

    try:
        return await tool.run(session, settings, **args)
    except TypeError as exc:
        return {"error": f"Bad arguments for {tool_name}: {exc}"}
    except Exception as exc:  # noqa: BLE001
        logger.exception("tool %s raised", tool_name)
        return {"error": f"Tool {tool_name} crashed: {exc}"}


def _summarise_tool_result(name: str, result: dict[str, Any]) -> str:
    """One-line human summary of a tool result for UI streaming."""
    if "error" in result:
        return f"error: {result['error']}"
    if name == "list_acts":
        n = len(result.get("acts", []))
        return f"{n} act(s) indexed"
    if name == "lookup_section":
        if not result.get("found"):
            return "not found"
        return f"{result.get('act_name')} §{result.get('section_number')} ({result.get('pages')})"
    if name == "statute_search":
        n = len(result.get("results", []))
        return f"{n} hit(s)"
    if name == "read_chunk":
        if not result.get("found"):
            return "not found"
        return f"{len(result.get('text', ''))} chars (pages {result.get('pages')})"
    return "ok"


def _collect_chunk_ids_from_result(name: str, result: dict[str, Any]) -> list[str]:
    """Extract any chunk_ids the tool result references, so we can validate citations."""
    ids: list[str] = []
    if name == "statute_search":
        for hit in result.get("results", []):
            cid = hit.get("chunk_id")
            if cid:
                ids.append(cid)
    elif name == "lookup_section":
        ids.extend(result.get("chunk_ids", []))
    elif name == "read_chunk":
        cid = result.get("chunk_id")
        if cid:
            ids.append(cid)
    return ids


# ── Core ReAct loop ───────────────────────────────────────────────────────────


class _Event:
    """Internal event types yielded by the loop. Strings, not enums, to keep
    SSE serialisation trivial."""

    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    STATUS = "status"
    DELTA = "delta"
    DONE = "done"
    ERROR = "error"


async def _react_loop(
    session: AsyncSession,
    question: str,
    settings: Settings,
    document_ids: list[uuid.UUID] | None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Inner async generator implementing the ReAct loop.

    Yields one event per LLM step:
      - {"type": "tool_call", "name": ..., "args": ..., "call_id": ...}
      - {"type": "tool_result", "name": ..., "summary": ..., "call_id": ...}
      - {"type": "draft", "content": ..., "messages": ..., "observed_chunk_ids": ...}
      - {"type": "error", "message": ...}

    Caller decides what to do with the draft (e.g. run critic, then either
    re-enter the loop or emit it as the final answer).
    """
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    observed_chunk_ids: list[str] = []
    seen_ids: set[str] = set()

    for step in range(settings.agent_max_iterations):
        logger.info("react_loop: step %d/%d", step + 1, settings.agent_max_iterations)
        try:
            resp = await _openai_chat(messages, settings, tools=TOOL_SCHEMAS)
        except Exception as exc:  # noqa: BLE001
            logger.exception("react_loop: LLM call failed at step %d", step + 1)
            yield {"type": _Event.ERROR, "message": f"LLM call failed: {exc}"}
            return

        choice = resp["choices"][0]["message"]
        tool_calls = choice.get("tool_calls") or []

        if not tool_calls:
            # Final draft from the model.
            content = (choice.get("content") or "").strip()
            yield {
                "type": "draft",
                "content": content,
                "messages": messages + [choice],
                "observed_chunk_ids": observed_chunk_ids,
            }
            return

        # Append the assistant message (with tool_calls) to history.
        messages.append({
            "role": "assistant",
            "content": choice.get("content"),
            "tool_calls": tool_calls,
        })

        # Execute each tool call sequentially, append a `tool` message per result.
        for tc in tool_calls:
            call_id = tc.get("id", "")
            fn = tc.get("function", {})
            name = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
            try:
                parsed_args = json.loads(raw_args) if raw_args else {}
            except json.JSONDecodeError:
                parsed_args = {"_raw": raw_args}

            yield {
                "type": _Event.TOOL_CALL,
                "name": name,
                "args": parsed_args,
                "call_id": call_id,
            }

            result = await _execute_tool_call(session, settings, name, raw_args, document_ids)

            for cid in _collect_chunk_ids_from_result(name, result):
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    observed_chunk_ids.append(cid)

            yield {
                "type": _Event.TOOL_RESULT,
                "name": name,
                "summary": _summarise_tool_result(name, result),
                "call_id": call_id,
            }

            messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": json.dumps(result)[:8000],  # cap per-tool payload
            })

    # Hit iteration cap without a final draft.
    yield {
        "type": "draft",
        "content": (
            "I reached my maximum tool-use iterations without finishing. "
            "Based on what I've gathered so far, please consider re-asking "
            "with a narrower question."
        ),
        "messages": messages,
        "observed_chunk_ids": observed_chunk_ids,
        "exhausted": True,
    }


# ── Critic ────────────────────────────────────────────────────────────────────


async def _critique(
    question: str,
    draft: str,
    observed_chunks: list[Chunk],
    settings: Settings,
) -> dict[str, Any]:
    """Run a single critic pass over the draft answer. Returns dict with
    keys ok / issues / suggestions. Failures degrade to ok=True (don't block)."""
    if not draft.strip():
        return {"ok": False, "issues": ["Draft is empty."], "suggestions": []}

    evidence_lines = []
    for c in observed_chunks[:20]:
        snippet = c.text.replace("\n", " ").strip()
        if len(snippet) > 240:
            snippet = snippet[:237] + "..."
        tag = f"[{c.act_name or '?'} §{c.section_number or '?'}]"
        evidence_lines.append(f"- {tag} (pages {c.page_start}-{c.page_end}): {snippet}")
    evidence_block = "\n".join(evidence_lines) if evidence_lines else "(no evidence observed)"

    messages = [
        {"role": "system", "content": _CRITIC_PROMPT},
        {
            "role": "user",
            "content": (
                f"QUESTION:\n{question}\n\n"
                f"DRAFT ANSWER:\n{draft}\n\n"
                f"EVIDENCE OBSERVED:\n{evidence_block}\n\n"
                "Respond with a JSON object: ok, issues, suggestions."
            ),
        },
    ]

    try:
        resp = await _openai_chat(
            messages,
            settings,
            temperature=0.0,
            response_format={"type": "json_object"},
            timeout=60.0,
            span_name="critic",
        )
        content = resp["choices"][0]["message"].get("content", "{}")
        parsed = _parse_json(content)
        return {
            "ok": bool(parsed.get("ok", False)),
            "issues": list(parsed.get("issues", []) or []),
            "suggestions": list(parsed.get("suggestions", []) or []),
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("critic pass failed, treating as ok=true: %s", exc)
        return {"ok": True, "issues": [], "suggestions": [], "_error": str(exc)}


# ── Citation extraction ───────────────────────────────────────────────────────


async def _resolve_observed_chunks(
    session: AsyncSession,
    observed_chunk_ids: list[str],
) -> list[Chunk]:
    """Load Chunk rows for the ids the agent's tools touched, in observation order."""
    if not observed_chunk_ids:
        return []
    from sqlalchemy import select

    uuids: list[uuid.UUID] = []
    for cid in observed_chunk_ids:
        try:
            uuids.append(uuid.UUID(cid))
        except ValueError:
            continue
    if not uuids:
        return []
    rows = (await session.execute(select(Chunk).where(Chunk.id.in_(uuids)))).scalars().all()
    by_id = {c.id: c for c in rows}
    ordered: list[Chunk] = []
    for cid in uuids:
        c = by_id.get(cid)
        if c is not None:
            ordered.append(c)
    return ordered


def _build_citations(
    draft: str,
    observed_chunks: list[Chunk],
) -> tuple[list[CitationItem], list[str]]:
    """Produce a CitationItem list keyed off the chunks the agent observed.

    The agent is asked to cite inline as [Act, Section X], not by chunk_id, so
    we surface every observed chunk as a candidate citation and let the UI
    cross-reference. Warnings list anomalies (e.g. no evidence).
    """
    citations: list[CitationItem] = []
    warnings: list[str] = []

    for c in observed_chunks:
        quote = c.text.replace("\n", " ").strip()
        if len(quote) > 280:
            quote = quote[:277] + "..."
        citations.append(
            CitationItem(
                chunk_id=str(c.id),
                document_id=str(c.document_id),
                pages=f"{c.page_start}-{c.page_end}",
                quote=quote,
            )
        )

    if not observed_chunks and draft:
        warnings.append(
            "Agent produced an answer without calling any tools — the response "
            "is not grounded in indexed evidence."
        )

    return citations, warnings


# ── Public entry points ───────────────────────────────────────────────────────


async def run_agent(
    session: AsyncSession,
    question: str,
    settings: Settings,
    document_ids: list[uuid.UUID] | None,
) -> QueryResponse:
    """Non-streaming agentic query. Runs ReAct loop, then critic, then
    returns a QueryResponse compatible with the classic RAG endpoint."""
    if settings.llm_backend != "openai":
        logger.info(
            "run_agent: llm_backend=%s does not support agentic mode, falling back to RAG",
            settings.llm_backend,
        )
        from app.services.rag import run_query
        classic = settings.model_copy(update={"agentic_mode": False})
        return await run_query(session, question, classic, document_ids)

    t0 = time.perf_counter()
    logger.info("run_agent: '%s' (max_iters=%d, critic=%s)",
                question[:80], settings.agent_max_iterations, settings.agent_enable_critic)

    draft = ""
    observed_chunk_ids: list[str] = []
    critic_warnings: list[str] = []
    error_message: str | None = None
    last_messages: list[dict[str, Any]] = []

    # First pass through the loop.
    async for event in _react_loop(session, question, settings, document_ids):
        if event["type"] == _Event.ERROR:
            error_message = event["message"]
            break
        if event["type"] == "draft":
            draft = event["content"]
            observed_chunk_ids = event["observed_chunk_ids"]
            last_messages = event["messages"]
            break

    if error_message:
        return QueryResponse(
            answer_markdown=f"Agent error: {error_message}",
            citations=[],
            retrieved_chunks=[],
            citation_warnings=[error_message],
        )

    observed = await _resolve_observed_chunks(session, observed_chunk_ids)

    # Optional critic + at most one feedback iteration.
    if settings.agent_enable_critic and draft:
        verdict = await _critique(question, draft, observed, settings)
        logger.info("run_agent: critic ok=%s issues=%d", verdict["ok"], len(verdict["issues"]))
        if not verdict["ok"] and verdict["issues"]:
            feedback = (
                "The reviewer flagged the following issues with your draft:\n- "
                + "\n- ".join(verdict["issues"])
                + "\n\nSuggestions:\n- "
                + "\n- ".join(verdict["suggestions"] or ["Make additional tool calls if needed."])
                + "\n\nPlease revise. Make additional tool calls if you need more evidence, "
                "then produce a corrected final answer."
            )
            last_messages.append({"role": "user", "content": feedback})

            # Second pass — manually invoke the loop again using updated message
            # history. We can't easily re-enter _react_loop with a primed history,
            # so we replay the loop logic inline for one more shot.
            draft2, observed2_ids, err = await _continue_react_loop(
                session, settings, document_ids, last_messages,
            )
            if err:
                critic_warnings.append(f"Revision attempt failed: {err}")
            elif draft2:
                draft = draft2
                # merge observed ids
                for cid in observed2_ids:
                    if cid not in observed_chunk_ids:
                        observed_chunk_ids.append(cid)
                observed = await _resolve_observed_chunks(session, observed_chunk_ids)
                verdict2 = await _critique(question, draft, observed, settings)
                if not verdict2["ok"]:
                    critic_warnings.extend(verdict2["issues"])
        elif not verdict["ok"]:
            critic_warnings.extend(verdict["issues"])

    citations, warnings = _build_citations(draft, observed)
    warnings.extend(critic_warnings)

    previews = [
        ChunkPreview(
            id=str(c.id),
            document_id=str(c.document_id),
            chunk_index=c.chunk_index,
            page_start=c.page_start,
            page_end=c.page_end,
            text=(c.text if len(c.text) <= 900 else c.text[:897] + "..."),
        )
        for c in observed
    ]

    logger.info(
        "run_agent: done — %d chunk(s) observed, %d citation(s), %d warning(s), %.2fs",
        len(observed), len(citations), len(warnings), time.perf_counter() - t0,
    )

    return QueryResponse(
        answer_markdown=draft or "I wasn't able to produce an answer.",
        citations=citations,
        retrieved_chunks=previews,
        citation_warnings=warnings,
    )


async def _continue_react_loop(
    session: AsyncSession,
    settings: Settings,
    document_ids: list[uuid.UUID] | None,
    messages: list[dict[str, Any]],
) -> tuple[str, list[str], str | None]:
    """Continue an in-progress ReAct loop with a pre-built message history.

    Used for the critic feedback round. Returns (draft, new_observed_ids, err).
    """
    observed: list[str] = []
    seen: set[str] = set()
    history = list(messages)

    # Budget for the critic-driven revision is half the main loop, min 2 steps.
    budget = max(2, settings.agent_max_iterations // 2)

    for step in range(budget):
        logger.info("react_loop (revision): step %d/%d", step + 1, budget)
        try:
            resp = await _openai_chat(history, settings, tools=TOOL_SCHEMAS)
        except Exception as exc:  # noqa: BLE001
            return "", observed, str(exc)

        choice = resp["choices"][0]["message"]
        tool_calls = choice.get("tool_calls") or []
        if not tool_calls:
            return (choice.get("content") or "").strip(), observed, None

        history.append({
            "role": "assistant",
            "content": choice.get("content"),
            "tool_calls": tool_calls,
        })
        for tc in tool_calls:
            call_id = tc.get("id", "")
            fn = tc.get("function", {})
            name = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
            result = await _execute_tool_call(session, settings, name, raw_args, document_ids)
            for cid in _collect_chunk_ids_from_result(name, result):
                if cid not in seen:
                    seen.add(cid)
                    observed.append(cid)
            history.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": json.dumps(result)[:8000],
            })

    return "", observed, "iteration cap reached"


# ── Streaming variant ────────────────────────────────────────────────────────


async def stream_agent(
    session: AsyncSession,
    question: str,
    settings: Settings,
    document_ids: list[uuid.UUID] | None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Async generator yielding SSE-ready event dicts.

    Event shapes:
      {"type": "status",      "message": str}
      {"type": "tool_call",   "name": str, "args": dict, "call_id": str}
      {"type": "tool_result", "name": str, "summary": str, "call_id": str}
      {"type": "delta",       "content": str}
      {"type": "done",        "retrieved_chunks": [...], "citations": [...], "citation_warnings": [...]}
      {"type": "error",       "message": str}

    Tool-call events surface in real time so the UI can show "thinking".
    The final answer is emitted as `delta` events word-by-word.
    """
    if settings.llm_backend != "openai":
        logger.info("stream_agent: llm_backend=%s, falling back to RAG stream", settings.llm_backend)
        from app.services.rag import stream_query
        classic = settings.model_copy(update={"agentic_mode": False})
        async for ev in stream_query(session, question, classic, document_ids):
            yield ev
        return

    yield {"type": _Event.STATUS, "message": "Thinking…"}

    draft = ""
    observed_chunk_ids: list[str] = []
    last_messages: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    async for event in _react_loop(session, question, settings, document_ids):
        et = event["type"]
        if et == _Event.ERROR:
            yield event
            return
        if et == "draft":
            draft = event["content"]
            observed_chunk_ids = event["observed_chunk_ids"]
            last_messages = event["messages"]
            seen_ids = set(observed_chunk_ids)
            break
        # Pass through tool_call / tool_result events to the client.
        yield event

    observed = await _resolve_observed_chunks(session, observed_chunk_ids)

    # Critic + optional one-round revision (also streams its tool events).
    if settings.agent_enable_critic and draft:
        yield {"type": _Event.STATUS, "message": "Checking citations…"}
        verdict = await _critique(question, draft, observed, settings)
        if not verdict["ok"] and verdict["issues"]:
            yield {
                "type": _Event.STATUS,
                "message": f"Revising — {len(verdict['issues'])} issue(s) flagged",
            }
            feedback = (
                "The reviewer flagged the following issues with your draft:\n- "
                + "\n- ".join(verdict["issues"])
                + "\n\nSuggestions:\n- "
                + "\n- ".join(verdict["suggestions"] or ["Make additional tool calls if needed."])
                + "\n\nPlease revise."
            )
            last_messages.append({"role": "user", "content": feedback})

            # Stream tool events from the revision pass too.
            async for ev in _stream_react_continuation(
                session, settings, document_ids, last_messages, seen_ids,
            ):
                if ev["type"] == "draft":
                    if ev["content"]:
                        draft = ev["content"]
                    for cid in ev["observed_chunk_ids"]:
                        if cid not in seen_ids:
                            seen_ids.add(cid)
                            observed_chunk_ids.append(cid)
                    break
                yield ev
            observed = await _resolve_observed_chunks(session, observed_chunk_ids)

    # Stream the final answer text as deltas.
    yield {"type": _Event.STATUS, "message": "Answering…"}
    if draft:
        # Emit by paragraph chunks of words so the UI feels responsive without
        # a tight per-character loop. We don't have a true token stream from
        # the final call here (the model produced it non-streamed during the
        # loop). For full token streaming we'd need to convert the last loop
        # leg to a streaming call — left as a follow-up.
        for token in _word_stream(draft):
            yield {"type": _Event.DELTA, "content": token}
            await asyncio.sleep(0)  # let event loop flush

    citations, warnings = _build_citations(draft, observed)
    previews = [
        ChunkPreview(
            id=str(c.id),
            document_id=str(c.document_id),
            chunk_index=c.chunk_index,
            page_start=c.page_start,
            page_end=c.page_end,
            text=(c.text if len(c.text) <= 900 else c.text[:897] + "..."),
        ).model_dump()
        for c in observed
    ]
    yield {
        "type": _Event.DONE,
        "retrieved_chunks": previews,
        "citations": [c.model_dump() for c in citations],
        "citation_warnings": warnings,
    }


def _word_stream(text: str):
    """Yield word-plus-trailing-space tokens. Preserves newlines as their own tokens."""
    i = 0
    n = len(text)
    while i < n:
        # consume whitespace as its own token (so newlines render correctly)
        if text[i].isspace():
            j = i
            while j < n and text[j].isspace():
                j += 1
            yield text[i:j]
            i = j
            continue
        j = i
        while j < n and not text[j].isspace():
            j += 1
        yield text[i:j]
        i = j


async def _stream_react_continuation(
    session: AsyncSession,
    settings: Settings,
    document_ids: list[uuid.UUID] | None,
    messages: list[dict[str, Any]],
    seen_ids: set[str],
) -> AsyncGenerator[dict[str, Any], None]:
    """Streaming version of _continue_react_loop — yields the same tool_call /
    tool_result events, then a single 'draft' event at the end."""
    observed: list[str] = []
    history = list(messages)
    budget = max(2, settings.agent_max_iterations // 2)

    for step in range(budget):
        try:
            resp = await _openai_chat(history, settings, tools=TOOL_SCHEMAS)
        except Exception as exc:  # noqa: BLE001
            # Don't emit an `error` event — caller still has the original draft
            # to fall back on. Surface this as a status message instead.
            logger.warning("revision LLM call failed at step %d: %s", step + 1, exc)
            yield {
                "type": _Event.STATUS,
                "message": "Revision pass failed; keeping original answer.",
            }
            yield {
                "type": "draft",
                "content": "",
                "observed_chunk_ids": observed,
                "exhausted": True,
            }
            return

        choice = resp["choices"][0]["message"]
        tool_calls = choice.get("tool_calls") or []
        if not tool_calls:
            yield {
                "type": "draft",
                "content": (choice.get("content") or "").strip(),
                "observed_chunk_ids": observed,
            }
            return

        history.append({
            "role": "assistant",
            "content": choice.get("content"),
            "tool_calls": tool_calls,
        })
        for tc in tool_calls:
            call_id = tc.get("id", "")
            fn = tc.get("function", {})
            name = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
            try:
                parsed_args = json.loads(raw_args) if raw_args else {}
            except json.JSONDecodeError:
                parsed_args = {"_raw": raw_args}
            yield {
                "type": _Event.TOOL_CALL,
                "name": name,
                "args": parsed_args,
                "call_id": call_id,
            }
            result = await _execute_tool_call(session, settings, name, raw_args, document_ids)
            for cid in _collect_chunk_ids_from_result(name, result):
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    observed.append(cid)
            yield {
                "type": _Event.TOOL_RESULT,
                "name": name,
                "summary": _summarise_tool_result(name, result),
                "call_id": call_id,
            }
            history.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": json.dumps(result)[:8000],
            })

    yield {
        "type": "draft",
        "content": "",
        "observed_chunk_ids": observed,
        "exhausted": True,
    }
