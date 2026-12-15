"""Tool package exports and default registry factory."""

from .base import Tool, ToolContext, validate_arguments
from .builtin import CalculatorTool, SearchTool, TodoTool, WeatherTool
from .registry import ToolRegistry


def create_default_registry() -> ToolRegistry:
    """Create a ToolRegistry populated with the 4 built-in tools."""
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(SearchTool())
    registry.register(WeatherTool())
    registry.register(TodoTool())
    return registry


__all__ = [
    "CalculatorTool",
    "SearchTool",
    "TodoTool",
    "Tool",
    "ToolContext",
    "ToolRegistry",
    "WeatherTool",
    "create_default_registry",
    "validate_arguments",
]
