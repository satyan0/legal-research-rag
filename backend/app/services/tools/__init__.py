"""Agent tool layer.

Each submodule defines exactly one tool: a `run` coroutine that the agent loop
calls, and a `SCHEMA` dict in OpenAI function-calling format describing args.

The registry stitches them all together so the agent loop never has to know
about individual tools.
"""

from app.services.tools.registry import ALL_TOOLS, TOOL_SCHEMAS, get_tool

__all__ = ["ALL_TOOLS", "TOOL_SCHEMAS", "get_tool"]
