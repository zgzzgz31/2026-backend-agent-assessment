"""Core data models shared across the MiniAgent runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ToolCall:
    """A single tool invocation requested by the LLM."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResult:
    """Normalized result returned after executing a tool."""

    tool_call_id: str
    name: str
    output: str
    success: bool = True
    error: str | None = None
    latency_ms: float = 0.0


@dataclass
class ToolInteraction:
    """A single paired tool-call and tool-result interaction inside a turn."""

    call: ToolCall
    result: ToolResult
    step_index: int | None = None


@dataclass
class LLMResponse:
    """Raw normalized response from an LLMClient before semantic parsing."""

    content: str | None = None
    reasoning_content: str | None = None
    raw_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    raw_payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedLLMOutput:
    """Structured decision parsed from an LLMResponse."""

    thought: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_answer: str | None = None

    @property
    def is_tool_call(self) -> bool:
        return len(self.tool_calls) > 0


@dataclass
class Turn:
    """An atomic user->agent turn (may contain 0..N paired tool interactions)."""

    turn_id: int
    user_input: str
    final_answer: str
    tool_interactions: list[ToolInteraction] = field(default_factory=list)
    thoughts: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "user_input": self.user_input,
            "final_answer": self.final_answer,
            "tool_interactions": [
                {
                    "call": {
                        "id": ti.call.id,
                        "name": ti.call.name,
                        "arguments": ti.call.arguments,
                    },
                    "result": {
                        "tool_call_id": ti.result.tool_call_id,
                        "name": ti.result.name,
                        "output": ti.result.output,
                        "success": ti.result.success,
                        "error": ti.result.error,
                        "latency_ms": ti.result.latency_ms,
                    },
                    **({"step_index": ti.step_index} if ti.step_index is not None else {}),
                }
                for ti in self.tool_interactions
            ],
            "thoughts": list(self.thoughts),
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Turn:
        interactions: list[ToolInteraction] = []
        for item in data.get("tool_interactions", []):
            call_data = item["call"]
            res_data = item["result"]
            interactions.append(
                ToolInteraction(
                    call=ToolCall(
                        id=call_data["id"],
                        name=call_data["name"],
                        arguments=dict(call_data.get("arguments", {})),
                    ),
                    result=ToolResult(
                        tool_call_id=res_data["tool_call_id"],
                        name=res_data["name"],
                        output=res_data["output"],
                        success=bool(res_data.get("success", True)),
                        error=res_data.get("error"),
                        latency_ms=float(res_data.get("latency_ms", 0.0)),
                    ),
                    step_index=(
                        int(item["step_index"])
                        if item.get("step_index") is not None
                        else None
                    ),
                )
            )
        return cls(
            turn_id=int(data["turn_id"]),
            user_input=str(data["user_input"]),
            final_answer=str(data["final_answer"]),
            tool_interactions=interactions,
            thoughts=list(data.get("thoughts", [])),
            timestamp=str(data.get("timestamp", utc_now_iso())),
        )


@dataclass
class TraceStep:
    """Single step recorded inside an agent execution trace."""

    step: int
    event_type: str  # "llm_decision" | "tool_call" | "compaction" | "error" | "final_answer"
    timestamp: str = field(default_factory=utc_now_iso)
    thought: str | None = None
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_output: str | None = None
    success: bool = True
    error: str | None = None
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "thought": self.thought,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "tool_output": self.tool_output,
            "success": self.success,
            "error": self.error,
            "latency_ms": round(self.latency_ms, 2),
            "metadata": self.metadata,
        }


@dataclass
class TraceRun:
    """Full execution trace for one user turn."""

    trace_id: str
    session_id: str
    user_input: str
    started_at: str = field(default_factory=utc_now_iso)
    finished_at: str | None = None
    steps: list[TraceStep] = field(default_factory=list)
    final_answer: str | None = None
    status: str = "running"  # "running" | "completed" | "max_iterations" | "error"
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "user_input": self.user_input,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
            },
            "final_answer": self.final_answer,
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass
class RunResult:
    """Returned to callers of MiniAgent.run()."""

    session_id: str
    answer: str
    trace: TraceRun
    iterations_used: int
    compacted: bool = False
    status: str = "completed"
