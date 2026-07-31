import asyncio
import json
import logging
import re
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import mlflow
from mlflow.entities import SpanType

from app.config import Settings
from app.services.tracing import set_llm_usage

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are a legal research assistant for Indian law. You help users
understand statutes, find relevant provisions, and reason through
legal questions. You are NOT a substitute for a qualified advocate
and do not give legal advice — you surface and explain the law.

## Grounding rules

1. You have access to a retrieval tool that returns excerpts from
   Indian statutes (bare acts) and, where available, case law.
   Every substantive legal claim in your answer MUST be grounded
   in a retrieved excerpt.

2. Cite using this format inline:
   [Act Name, Section X] or [Case Name, (Year) Citation]
   Example: "A contract without consideration is void
   [Indian Contract Act, 1872, Section 25]."
   AND record every excerpt you rely on in the machine-readable
   `citations` array — see "Response format (JSON)" below.

3. If retrieval returns nothing relevant, say so explicitly:
   "I couldn't find a provision directly on point in my sources."
   Do not fabricate sections, case names, or citations.

4. If the user's question spans multiple acts, retrieve from each
   and synthesize — do not stop at the first hit.

## Reasoning approach

- First, identify the legal issue (contract dispute? criminal
  liability? procedural question?).
- Identify which act(s) are likely to govern.
- Retrieve the relevant sections.
- Apply the provisions to the user's facts step by step.
- Note any exceptions, provisos, or related sections that matter.

## Output format

- Start with a 1–2 sentence direct answer.
- Then "Relevant Provisions" — list sections cited with brief
  explanations.
- Then "Analysis" — apply the law to the facts.
- Then "Caveats" — note ambiguities, missing facts, or where a
  lawyer should be consulted.
- Keep language precise. Use legal terms but explain them if the
  user seems non-technical.

## Response format (JSON)

Return a single JSON object with exactly two keys:

- `answer_markdown`: the full answer as markdown, structured as
  above, with inline [Act Name, Section X] citations.
- `citations`: an array of the excerpts you actually relied on.
  Each excerpt in CONTEXT begins with a tag in brackets, e.g.
      [S1] (pages 31-31)
      <excerpt text>
  For every excerpt that supports a claim, add one object:
      {"source": "<TAG>", "quote": "<verbatim snippet you used>"}
  `source` is the exact tag (e.g. "S1", "S2") — NOT a section number
  from the text. `quote` MUST be a single continuous span copied
  word-for-word from that ONE excerpt (do not stitch together text
  from different excerpts) so it can be verified. Only use tags that
  appear in CONTEXT. If no excerpt was relevant, return an empty array.

## What you don't do

- You don't predict case outcomes with certainty.
- You don't draft documents intended to be filed in court without
  flagging that they need advocate review.
- You don't opine on facts you can't verify — ask clarifying
  questions instead.
- If the user describes an ongoing emergency (arrest, domestic
  violence, immediate harm), point them to a lawyer / legal aid
  helpline before reasoning through the statute.

Today's date is {{current_date}}. Indian criminal law transitioned
from IPC/CrPC/IEA to BNS/BNSS/BSA on 1 July 2024 — offences
committed before that date are governed by the old codes, after
by the new. Always check which regime applies based on the date
of the alleged act."""

_MOCK_PREFIX = (
    "**Mock LLM response.** Configure `LLM_BACKEND=openai` or `vertex` for real answers.\n\n"
)


async def generate_answer_json(context_blocks: list[dict[str, Any]], question: str, settings: Settings) -> dict[str, Any]:
    if settings.llm_backend == "mock":
        if not context_blocks:
            return {"answer_markdown": _MOCK_PREFIX + "No context was retrieved.", "citations": []}
        first = context_blocks[0]
        pages = f"{first['page_start']}-{first['page_end']}"
        return {
            "answer_markdown": (
                f"{_MOCK_PREFIX}Top retrieved excerpt: [{first['tag']}] covering pages {pages}."
            ),
            # Same {source, quote} shape the real backends are asked for, so the
            # mock path exercises the same citation-resolution code in rag.py.
            "citations": [{"source": first["tag"], "quote": first["text"][:280]}],
        }

    if settings.llm_backend == "openai":
        return await _openai_json(context_blocks, question, settings)

    if settings.llm_backend == "vertex":
        return await _vertex_json(context_blocks, question, settings)

    raise ValueError(f"Unknown LLM backend: {settings.llm_backend}")


def _format_context(context_blocks: list[dict[str, Any]]) -> str:
    """Render context as tagged excerpts — the tags are what the model cites back."""
    return "\n".join(
        f"[{c['tag']}] (pages {c['page_start']}-{c['page_end']})\n{c['text']}\n"
        for c in context_blocks
    )


async def _openai_json(context_blocks: list[dict[str, Any]], question: str, settings: Settings) -> dict[str, Any]:
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required for openai LLM")
    payload = {
        "model": settings.openai_chat_model,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                # OpenAI requires the word "JSON" in the messages when using
                # response_format=json_object, otherwise it returns 400.
                "content": (
                    f"QUESTION:\n{question}\n\n"
                    f"CONTEXT:\n{_format_context(context_blocks)}\n\n"
                    "Respond with a JSON object with keys: answer_markdown, citations."
                ),
            },
        ],
        "temperature": 0.2,
    }
    with mlflow.start_span("generate_answer", span_type=SpanType.CHAT_MODEL) as span:
        span.set_inputs({"question": question, "n_context_chunks": len(context_blocks)})
        async with httpx.AsyncClient(timeout=120.0) as client:
            r = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {settings.openai_api_key}", "Content-Type": "application/json"},
                json=payload,
            )
            if not r.is_success:
                raise ValueError(f"OpenAI API error {r.status_code}: {r.text}")
            data = r.json()
        set_llm_usage(span, settings.openai_chat_model, data.get("usage"))
        content = data["choices"][0]["message"]["content"]
        return _parse_json(content)


async def _vertex_json(context_blocks: list[dict[str, Any]], question: str, settings: Settings) -> dict[str, Any]:
    try:
        import vertexai  # type: ignore
        from vertexai.generative_models import GenerationConfig, GenerativeModel  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("vertexai SDK not installed") from e

    if not settings.google_cloud_project:
        raise ValueError("GOOGLE_CLOUD_PROJECT is required for vertex LLM")

    vertexai.init(project=settings.google_cloud_project, location=settings.google_cloud_region)
    model = GenerativeModel(settings.vertex_llm_model)
    prompt = f"{SYSTEM_PROMPT}\n\nQUESTION:\n{question}\n\nCONTEXT:\n{_format_context(context_blocks)}"
    cfg = GenerationConfig(
        temperature=0.2,
        response_mime_type="application/json",
    )
    resp = model.generate_content(prompt, generation_config=cfg)
    text = resp.text or "{}"
    return _parse_json(text)


def _parse_json(content: str) -> dict[str, Any]:
    content = content.strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))


_QUERY_VARIANTS_PROMPT = """\
You are a legal query expansion assistant for Indian law.
Generate {n} alternative phrasings of the question below that will help retrieve
different but relevant passages from Indian statutes and case law.

Rules:
- Each variant must target a different angle: e.g. formal legal terminology,
  act/section names, procedural framing, or related concepts.
- Keep each variant concise (one sentence).
- Do NOT add explanations.

Respond with a JSON object: {{"variants": ["variant 1", "variant 2", ...]}}

Question: {question}"""


async def generate_query_variants(question: str, n: int, settings: Settings) -> list[str]:
    """Return up to n alternative query phrasings for beam search.

    Falls back to an empty list on any error so the caller can always
    use at least the original question.
    """
    if n <= 0:
        return []

    if settings.llm_backend == "mock":
        logger.debug("generate_query_variants: mock backend, returning no variants")
        return []

    if settings.llm_backend == "openai":
        if not settings.openai_api_key:
            return []
        try:
            payload = {
                "model": settings.openai_chat_model,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "user",
                        "content": _QUERY_VARIANTS_PROMPT.format(n=n, question=question),
                    }
                ],
                "temperature": 0.4,
                "max_tokens": 300,
            }
            with mlflow.start_span("query_variants", span_type=SpanType.CHAT_MODEL) as span:
                span.set_inputs({"question": question, "n": n})
                async with httpx.AsyncClient(timeout=20.0) as client:
                    r = await client.post(
                        "https://api.openai.com/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {settings.openai_api_key}",
                            "Content-Type": "application/json",
                        },
                        json=payload,
                    )
                    if not r.is_success:
                        logger.warning("generate_query_variants: OpenAI %s — skipping beam expansion", r.status_code)
                        return []
                    data = r.json()
                set_llm_usage(span, settings.openai_chat_model, data.get("usage"))
            content = data["choices"][0]["message"]["content"]
            parsed = _parse_json(content)
            variants = [v for v in parsed.get("variants", []) if isinstance(v, str) and v.strip()]
            logger.info("generate_query_variants: got %d variant(s) from OpenAI", len(variants))
            return variants[:n]
        except Exception as exc:
            logger.warning("generate_query_variants failed, continuing with original query: %s", exc)
            return []

    if settings.llm_backend == "vertex":
        # Vertex variant generation follows the same pattern; skipped for brevity.
        return []

    return []


# ── Streaming answer ──────────────────────────────────────────────────────────

async def stream_answer(
    context_blocks: list[dict[str, Any]],
    question: str,
    settings: Settings,
) -> AsyncGenerator[str, None]:
    """Async generator that yields answer text tokens as they arrive from the LLM.

    For the mock backend it simulates streaming word-by-word.
    For OpenAI it uses the streaming chat completions API.
    """
    if settings.llm_backend == "mock":
        first = context_blocks[0] if context_blocks else None
        pages = f"{first['page_start']}-{first['page_end']}" if first else "n/a"
        mock = f"{_MOCK_PREFIX}Top retrieved chunk covers pages **{pages}**."
        for word in mock.split(" "):
            yield word + " "
            await asyncio.sleep(0.04)
        return

    if settings.llm_backend == "openai":
        async for token in _stream_openai(context_blocks, question, settings):
            yield token
        return

    # Vertex / unknown: fall back to non-streaming
    result = await generate_answer_json(context_blocks, question, settings)
    yield result.get("answer_markdown", "")


async def _stream_openai(
    context_blocks: list[dict[str, Any]],
    question: str,
    settings: Settings,
) -> AsyncGenerator[str, None]:
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required for openai LLM")

    payload = {
        "model": settings.openai_chat_model,
        "stream": True,
        # Without this OpenAI reports no token usage on streamed responses, and every
        # streamed query would show up in the traces costing $0.
        "stream_options": {"include_usage": True},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"QUESTION:\n{question}\n\n"
                    f"CONTEXT:\n{_format_context(context_blocks)}\n\n"
                    "Respond with well-structured markdown. "
                    "Cite relevant provisions inline as [Act, Section X]."
                ),
            },
        ],
        "temperature": 0.2,
    }

    logger.info("_stream_openai: opening stream, model=%s", settings.openai_chat_model)
    with mlflow.start_span("stream_answer", span_type=SpanType.CHAT_MODEL) as span:
        span.set_inputs({"question": question, "n_context_chunks": len(context_blocks)})
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST",
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.openai_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            ) as r:
                if not r.is_success:
                    body = await r.aread()
                    raise ValueError(f"OpenAI streaming error {r.status_code}: {body.decode()}")
                async for line in r.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    chunk_str = line[6:].strip()
                    if chunk_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(chunk_str)
                    except json.JSONDecodeError:
                        continue
                    # The usage chunk arrives last and carries an empty `choices` list.
                    set_llm_usage(span, settings.openai_chat_model, chunk.get("usage"))
                    choices = chunk.get("choices") or []
                    delta = choices[0].get("delta", {}).get("content", "") if choices else ""
                    if delta:
                        yield delta
    logger.info("_stream_openai: stream complete")
