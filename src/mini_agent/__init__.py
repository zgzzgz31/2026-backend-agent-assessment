"""Minimal from-scratch Agent runtime with zero external agent frameworks."""

from .agent import MiniAgent
from .config import AgentConfig
from .context import ContextManager
from .llm import LLMClient, OpenAICompatibleClient, ScriptedLLMClient
from .parser import OutputParser
from .session import Session, SessionManager
from .tools import Tool, ToolContext, ToolRegistry, create_default_registry
from .tracer import ExecutionTracer
from .types import (
    LLMResponse,
    ParsedLLMOutput,
    RunResult,
    ToolCall,
    ToolInteraction,
    ToolResult,
    TraceRun,
    TraceStep,
    Turn,
)

__all__ = [
    "AgentConfig",
    "ContextManager",
    "ExecutionTracer",
    "LLMClient",
    "LLMResponse",
    "MiniAgent",
    "OpenAICompatibleClient",
    "OutputParser",
    "ParsedLLMOutput",
    "RunResult",
    "ScriptedLLMClient",
    "Session",
    "SessionManager",
    "Tool",
    "ToolCall",
    "ToolContext",
    "ToolInteraction",
    "ToolRegistry",
    "ToolResult",
    "TraceRun",
    "TraceStep",
    "Turn",
    "create_default_registry",
]
