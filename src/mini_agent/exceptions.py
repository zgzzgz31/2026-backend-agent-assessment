"""Typed exception hierarchy for the MiniAgent runtime."""


class AgentError(Exception):
    """Base class for all MiniAgent runtime errors."""


class ConfigurationError(AgentError):
    """Raised when required configuration (e.g., API key) is missing or invalid."""


class LLMError(AgentError):
    """Raised when an LLM API call fails (network, HTTP error, timeout, bad payload)."""


class OutputParseError(AgentError):
    """Raised when LLM output cannot be parsed into valid tool calls or final answer."""


class ContextBudgetError(AgentError):
    """A complete, valid request cannot fit in the configured context window."""


class ToolError(AgentError):
    """Base error for tool registration, lookup, validation, or execution."""


class ToolNotFoundError(ToolError):
    """Raised when the LLM requests a tool that is not registered."""


class ToolValidationError(ToolError):
    """Raised when tool arguments violate the tool's JSON Schema."""


class ToolExecutionError(ToolError):
    """Raised when a tool raises an unexpected runtime error during execution."""


class MaxIterationsError(AgentError):
    """Raised when the agent loop hits max_iterations without reaching a final answer."""
