"""Tool registry: single import point for the agent loop."""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from app.services.tools import list_acts, lookup_section, read_chunk, statute_search


ToolFn = Callable[..., Awaitable[dict[str, Any]]]


class Tool:
    """Pairs an OpenAI function-calling schema with its Python coroutine."""

    __slots__ = ("name", "schema", "run")

    def __init__(self, name: str, schema: dict[str, Any], run: ToolFn) -> None:
        self.name = name
        self.schema = schema
        self.run = run


ALL_TOOLS: list[Tool] = [
    Tool(list_acts.NAME, list_acts.SCHEMA, list_acts.run),
    Tool(lookup_section.NAME, lookup_section.SCHEMA, lookup_section.run),
    Tool(statute_search.NAME, statute_search.SCHEMA, statute_search.run),
    Tool(read_chunk.NAME, read_chunk.SCHEMA, read_chunk.run),
]


TOOL_SCHEMAS: list[dict[str, Any]] = [t.schema for t in ALL_TOOLS]


_BY_NAME: dict[str, Tool] = {t.name: t for t in ALL_TOOLS}


def get_tool(name: str) -> Tool | None:
    return _BY_NAME.get(name)
