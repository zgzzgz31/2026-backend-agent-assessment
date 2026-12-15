"""Structured execution tracer with in-memory inspection and optional JSONL logging."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from .types import TraceRun, TraceStep, utc_now_iso


class ExecutionTracer:
    """Records step-by-step LLM decisions, tool calls, compactions, and errors."""

    def __init__(self, log_path: str | Path | None = None) -> None:
        self.log_path = Path(log_path) if log_path else None
        self.runs: list[TraceRun] = []
        self.last_write_error: str | None = None

    def start_run(self, session_id: str, user_input: str) -> TraceRun:
        run = TraceRun(
            trace_id=f"tr_{uuid.uuid4().hex[:10]}",
            session_id=session_id,
            user_input=user_input,
        )
        self.runs.append(run)
        return run

    def record_step(
        self,
        run: TraceRun,
        step: int,
        event_type: str,
        *,
        thought: str | None = None,
        tool_name: str | None = None,
        tool_args: dict[str, Any] | None = None,
        tool_output: str | None = None,
        success: bool = True,
        error: str | None = None,
        latency_ms: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> TraceStep:
        entry = TraceStep(
            step=step,
            event_type=event_type,
            thought=thought,
            tool_name=tool_name,
            tool_args=tool_args,
            tool_output=tool_output,
            success=success,
            error=error,
            latency_ms=latency_ms,
            metadata=dict(metadata or {}),
        )
        run.steps.append(entry)
        if event_type == "llm_decision":
            usage = entry.metadata.get("usage")
            if isinstance(usage, dict):
                prompt_t = usage.get("prompt_tokens")
                comp_t = usage.get("completion_tokens")
                total_t = usage.get("total_tokens")
                if isinstance(prompt_t, int) and not isinstance(prompt_t, bool) and prompt_t > 0:
                    run.prompt_tokens += prompt_t
                if isinstance(comp_t, int) and not isinstance(comp_t, bool) and comp_t > 0:
                    run.completion_tokens += comp_t
                if isinstance(total_t, int) and not isinstance(total_t, bool) and total_t > 0:
                    run.total_tokens += total_t
                else:
                    added = (
                        (prompt_t if isinstance(prompt_t, int) and not isinstance(prompt_t, bool) and prompt_t > 0 else 0)
                        + (comp_t if isinstance(comp_t, int) and not isinstance(comp_t, bool) and comp_t > 0 else 0)
                    )
                    run.total_tokens += added
        return entry

    def finish_run(
        self,
        run: TraceRun,
        *,
        status: str,
        final_answer: str | None,
        total_latency_ms: float,
    ) -> None:
        run.status = status
        run.final_answer = final_answer
        run.total_latency_ms = total_latency_ms
        run.finished_at = utc_now_iso()

        if self.log_path is not None:
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(run.to_dict(), ensure_ascii=False) + "\n")
                self.last_write_error = None
            except OSError as exc:
                # Never crash a completed turn solely because the trace log path is unwritable
                self.last_write_error = str(exc)

    def get_session_traces(self, session_id: str) -> list[TraceRun]:
        normalized = session_id.strip() if isinstance(session_id, str) else session_id
        return [r for r in self.runs if r.session_id == normalized]

    def format_trace(self, run: TraceRun) -> str:
        token_part = ""
        if run.total_tokens > 0:
            token_part = (
                f" tokens={run.total_tokens}"
                f"(in={run.prompt_tokens},out={run.completion_tokens})"
            )
        lines = [
            f"[Trace {run.trace_id}] session={run.session_id} status={run.status} "
            f"latency={run.total_latency_ms:.1f}ms{token_part}",
            f"  User: {run.user_input}",
        ]
        for s in run.steps:
            if s.event_type == "compaction":
                lines.append(f"  - Step {s.step} [compaction] {s.metadata}")
            elif s.event_type == "llm_decision":
                thought_preview = (s.thought or "(none)").replace("\n", " ")[:140]
                req_tools = s.metadata.get("requested_tools") or []
                tools_part = f" tools={req_tools}" if req_tools else ""
                lines.append(
                    f"  - Step {s.step} [llm_decision] ({s.latency_ms:.1f}ms){tools_part} thought={thought_preview}"
                )
            elif s.event_type == "tool_call":
                status_tag = "OK" if s.success else "ERR"
                out_preview = (s.tool_output or s.error or "").replace("\n", " ")[:160]
                lines.append(
                    f"  - Step {s.step} [tool:{s.tool_name}] [{status_tag}] ({s.latency_ms:.1f}ms) "
                    f"args={json.dumps(s.tool_args, ensure_ascii=False)} -> {out_preview}"
                )
            elif s.event_type == "error":
                lines.append(f"  - Step {s.step} [error] {s.error}")
            elif s.event_type == "final_answer":
                ans_preview = (s.tool_output or run.final_answer or "").replace("\n", " ")[:140]
                lines.append(f"  - Step {s.step} [final_answer] {ans_preview}")
        return "\n".join(lines)
