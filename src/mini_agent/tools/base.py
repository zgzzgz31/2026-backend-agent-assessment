"""Tool abstraction, execution context, and JSON Schema argument validation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..exceptions import ToolValidationError


@dataclass
class ToolContext:
    """Session-scoped context passed into every tool execution."""

    session_id: str
    session_state: dict[str, Any] = field(default_factory=dict)


def _matches_json_type(value: Any, expected_type: str | list[str]) -> bool:
    if isinstance(expected_type, list):
        return any(_matches_json_type(value, t) for t in expected_type)
    if expected_type == "null":
        return value is None
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def _allows_null(prop_schema: dict[str, Any]) -> bool:
    prop_type = prop_schema.get("type")
    return prop_type == "null" or (isinstance(prop_type, list) and "null" in prop_type)


def normalize_arguments(schema: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    """Return a clean copy of arguments, dropping explicit None on optional non-nullable fields."""
    properties = schema.get("properties", {})
    cleaned: dict[str, Any] = {}
    for key, value in args.items():
        if value is None and not _allows_null(properties.get(key, {})):
            continue
        cleaned[key] = value
    return cleaned


def validate_arguments(tool_name: str, schema: dict[str, Any], args: dict[str, Any]) -> None:
    """Validate tool arguments against a standard JSON Schema object definition."""
    if not isinstance(args, dict):
        raise ToolValidationError(f"Tool '{tool_name}' expects a JSON object of arguments.")

    properties = schema.get("properties", {})
    required = schema.get("required", [])
    for field_name in required:
        if field_name not in args or (
            args[field_name] is None and not _allows_null(properties.get(field_name, {}))
        ):
            raise ToolValidationError(
                f"Tool '{tool_name}' missing required argument '{field_name}'."
            )

    if schema.get("additionalProperties") is False:
        unknown_keys = [k for k in args if k not in properties]
        if unknown_keys:
            raise ToolValidationError(
                f"Tool '{tool_name}' received unexpected argument(s): {', '.join(unknown_keys)}."
            )

    for key, value in args.items():
        if key not in properties or value is None:
            continue
        prop_schema = properties[key]
        expected_type = prop_schema.get("type")
        if expected_type and not _matches_json_type(value, expected_type):
            raise ToolValidationError(
                f"Tool '{tool_name}' argument '{key}' expected type '{expected_type}', "
                f"got '{type(value).__name__}'."
            )
        allowed_enum = prop_schema.get("enum")
        if allowed_enum is not None and value not in allowed_enum:
            raise ToolValidationError(
                f"Tool '{tool_name}' argument '{key}' must be one of {allowed_enum}, got {value!r}."
            )


class Tool(ABC):
    """Base contract for every callable tool registered in ToolRegistry."""

    name: str
    description: str
    parameters: dict[str, Any]

    def to_openai_schema(self) -> dict[str, Any]:
        """Export tool definition in standard OpenAI Function Calling JSON Schema format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    @abstractmethod
    def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Run the tool with validated arguments and return a string (typically JSON)."""
