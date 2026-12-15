"""ToolRegistry for registering tools, exporting schemas, and executing safely."""

from __future__ import annotations

import json
import time
from typing import Any

from ..exceptions import ToolExecutionError, ToolNotFoundError, ToolValidationError
from ..types import ToolCall, ToolResult
from .base import Tool, ToolContext, normalize_arguments, validate_arguments


class ToolRegistry:
    """Central registry of tools available to the Agent runtime."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool, *, overwrite: bool = False) -> None:
        name = getattr(tool, "name", "").strip()
        if not name:
            raise ValueError("Tool must define a non-empty 'name'.")
        if not overwrite and name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered.")
        self._tools[name] = tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def has(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            available = ", ".join(sorted(self._tools)) or "(none)"
            raise ToolNotFoundError(
                f"Unknown tool '{name}'. Available tools: {available}."
            )
        return self._tools[name]

    def list_tools(self) -> list[Tool]:
        return [self._tools[k] for k in sorted(self._tools)]

    def get_openai_schemas(self) -> list[dict[str, Any]]:
        return [tool.to_openai_schema() for tool in self.list_tools()]

    def execute(self, call: ToolCall, ctx: ToolContext) -> ToolResult:
        """Validate and execute a ToolCall, converting errors into structured ToolResults."""
        start = time.perf_counter()
        try:
            tool = self.get(call.name)
            validate_arguments(tool.name, tool.parameters, call.arguments)
            normalized_args = normalize_arguments(tool.parameters, call.arguments)
            output = tool.execute(normalized_args, ctx)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=str(output),
                success=True,
                error=None,
                latency_ms=elapsed_ms,
            )
        except (ToolNotFoundError, ToolValidationError, ToolExecutionError) as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=json.dumps(
                    {"ok": False, "error": str(exc), "error_type": type(exc).__name__},
                    ensure_ascii=False,
                ),
                success=False,
                error=str(exc),
                latency_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            err_msg = f"Unexpected tool failure in '{call.name}': {exc}"
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=json.dumps(
                    {"ok": False, "error": err_msg, "error_type": type(exc).__name__},
                    ensure_ascii=False,
                ),
                success=False,
                error=err_msg,
                latency_ms=elapsed_ms,
            )
