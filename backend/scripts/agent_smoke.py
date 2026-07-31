#!/usr/bin/env python3
"""Run a handful of representative legal queries through the agentic loop.

Usage (from the backend/ directory):

    # First time: make sure section metadata is populated
    python -m scripts.ingest_local --reset

    # Then run the smoke test (requires LLM_BACKEND=openai + OPENAI_API_KEY)
    AGENTIC_MODE=true python -m scripts.agent_smoke
    AGENTIC_MODE=true python -m scripts.agent_smoke --no-critic
    AGENTIC_MODE=true python -m scripts.agent_smoke --question "Section 138 NI Act"

Each query exercises a different path:
  1. Exact section lookup (lookup_section)
  2. Open-ended legal question (statute_search)
  3. Multi-act / IPC-vs-BNS reasoning (multi-tool)
  4. Catalogue discovery (list_acts)
  5. Empty-evidence graceful handling
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND_DIR))

# Force agentic mode for the smoke run unless the user already set it.
os.environ.setdefault("AGENTIC_MODE", "true")

import mlflow  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db import SessionLocal, init_models  # noqa: E402
from app.services.agent import run_agent, stream_agent  # noqa: E402
from app.services.tracing import init_tracing  # noqa: E402


DEFAULT_QUERIES: list[tuple[str, str]] = [
    ("lookup_section",   "What does Section 138 of the Negotiable Instruments Act say?"),
    ("statute_search",   "Is a contract without consideration valid under Indian law?"),
    ("multi_tool",       "How is cheating defined under IPC compared to BNS?"),
    ("list_acts",        "Which acts do you currently have indexed?"),
    ("empty_evidence",   "Foo bar baz nonsense — does this match any statute?"),
]


def _hr(char: str = "─", width: int = 80) -> None:
    print(char * width)


async def _run_one(label: str, question: str, *, stream: bool) -> None:
    settings = get_settings()
    _hr("═")
    print(f"  [{label}]  {question}")
    _hr()
    print(f"  agentic_mode={settings.agentic_mode}  llm_backend={settings.llm_backend}  "
          f"max_iters={settings.agent_max_iterations}  critic={settings.agent_enable_critic}")
    _hr()

    async with SessionLocal() as session:
        if stream:
            tool_events: list[str] = []
            answer_parts: list[str] = []
            async for event in stream_agent(session, question, settings, document_ids=None):
                t = event.get("type")
                if t == "tool_call":
                    args = event.get("args", {})
                    args_preview = ", ".join(f"{k}={v!r}" for k, v in list(args.items())[:3] if k != "document_ids")
                    line = f"  ▸ tool_call  {event['name']}({args_preview})"
                    tool_events.append(line)
                    print(line)
                elif t == "tool_result":
                    line = f"      ↳ {event['name']}: {event.get('summary')}"
                    tool_events.append(line)
                    print(line)
                elif t == "status":
                    print(f"  · {event.get('message')}")
                elif t == "delta":
                    answer_parts.append(event.get("content", ""))
                elif t == "done":
                    print()
                    print("  ── Final answer ──")
                    print("".join(answer_parts).strip() or "(empty)")
                    cw = event.get("citation_warnings") or []
                    if cw:
                        print()
                        print(f"  warnings ({len(cw)}):")
                        for w in cw:
                            print(f"    - {w}")
                    cits = event.get("citations") or []
                    print()
                    print(f"  citations: {len(cits)} chunk(s) observed")
                elif t == "error":
                    print(f"  ERROR: {event.get('message')}")
        else:
            response = await run_agent(session, question, settings, document_ids=None)
            print(response.answer_markdown)
            print()
            print(f"  citations: {len(response.citations)} chunk(s) observed")
            if response.citation_warnings:
                print(f"  warnings ({len(response.citation_warnings)}):")
                for w in response.citation_warnings:
                    print(f"    - {w}")
    print()


async def _main_async(args: argparse.Namespace) -> None:
    if args.no_critic:
        os.environ["AGENT_ENABLE_CRITIC"] = "false"

    get_settings.cache_clear()  # type: ignore[attr-defined]
    settings = get_settings()
    init_tracing(settings)

    if settings.llm_backend != "openai":
        print(
            f"\n  WARNING: LLM_BACKEND={settings.llm_backend!r} — the agent will "
            "fall back to the classic RAG pipeline. Set LLM_BACKEND=openai "
            "(and OPENAI_API_KEY) for the real agentic experience.\n"
        )
    if not settings.agentic_mode:
        print("  WARNING: AGENTIC_MODE=false — this run will use the classic pipeline.\n")

    await init_models()

    queries: list[tuple[str, str]]
    if args.question:
        queries = [("custom", args.question)]
    else:
        queries = DEFAULT_QUERIES

    for label, q in queries:
        try:
            await _run_one(label, q, stream=args.stream)
        except Exception as exc:  # noqa: BLE001
            print(f"  FAILED: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--question", "-q",
        help="Ask a single custom question instead of the default suite.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use the streaming variant so you can see tool_call events in real time.",
    )
    parser.add_argument(
        "--no-critic",
        action="store_true",
        help="Disable the critic pass for this run (sets AGENT_ENABLE_CRITIC=false).",
    )
    args = parser.parse_args()
    asyncio.run(_main_async(args))
    # Traces export on a background queue — without this the process can exit first.
    mlflow.flush_trace_async_logging()


if __name__ == "__main__":
    main()
