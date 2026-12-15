"""Core MiniAgent runtime implementing the 4-step Agent Loop from scratch."""

from __future__ import annotations

import copy
import json
import time
from typing import Any

from .config import AgentConfig
from .context import ContextManager
from .exceptions import ConfigurationError, ContextBudgetError, LLMError, OutputParseError
from .llm import LLMClient
from .parser import OutputParser
from .session import SessionManager, normalize_session_id
from .tools import ToolContext, ToolRegistry, create_default_registry
from .tracer import ExecutionTracer
from .types import RunResult, ToolInteraction


class MiniAgent:
    """Minimal, framework-free Agent runtime.

    4-Step Loop per user turn:
      Step 1: Receive user input & load isolated session (compact context if over budget).
      Step 2: Call LLM with system prompt, recalled memory, history, and tool schemas;
              parse output into thought + (tool_calls | final_answer).
      Step 3: If tool_calls requested, validate & execute each tool in session-scoped context.
      Step 4: Feed tool observations back into the working loop and repeat until final_answer
              or max_iterations is reached.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        tool_registry: ToolRegistry | None = None,
        session_manager: SessionManager | None = None,
        context_manager: ContextManager | None = None,
        parser: OutputParser | None = None,
        tracer: ExecutionTracer | None = None,
        config: AgentConfig | None = None,
    ) -> None:
        self.config = config or AgentConfig()
        self.llm_client = llm_client
        self.tool_registry = tool_registry if tool_registry is not None else create_default_registry()
        self.session_manager = session_manager if session_manager is not None else SessionManager()
        self.context_manager = (
            context_manager
            if context_manager is not None
            else ContextManager(
                max_context_tokens=self.config.max_context_tokens,
                reserved_output_tokens=self.config.reserved_output_tokens,
                keep_recent_turns=self.config.keep_recent_turns,
                max_tool_output_chars=self.config.max_tool_output_chars,
            )
        )
        self.parser = parser if parser is not None else OutputParser()
        self.tracer = (
            tracer
            if tracer is not None
            else ExecutionTracer(log_path=self.config.trace_log_path)
        )

    def run(self, session_id: str, user_input: str) -> RunResult:
        """Execute one full user turn inside the specified isolated session."""
        normalized_sid = normalize_session_id(session_id)
        cleaned_input = user_input.strip()
        run_start = time.perf_counter()
        trace_run = self.tracer.start_run(session_id=normalized_sid, user_input=cleaned_input)

        iterations_used = 0
        compacted = False

        def finish(status: str, answer: str) -> RunResult:
            self.tracer.finish_run(
                trace_run, status=status, final_answer=answer,
                total_latency_ms=(time.perf_counter() - run_start) * 1000.0,
            )
            return RunResult(
                session_id=normalized_sid,
                answer=answer,
                trace=trace_run,
                iterations_used=iterations_used,
                compacted=compacted and status != "error",
                status=status,
            )

        def fail(answer: str, error: str, latency_ms: float = 0.0) -> RunResult:
            self.tracer.record_step(
                trace_run, iterations_used, "error", success=False,
                error=error, latency_ms=latency_ms,
            )
            return finish("error", answer)

        if not cleaned_input:
            msg = "Please enter a non-empty message."
            return fail(msg, msg)

        try:
            session = self.session_manager.get_or_create(normalized_sid).draft()
        except (OSError, ValueError, TypeError) as exc:
            return fail("无法创建会话，请检查存储目录。", f"Session creation failed: {exc}")

        # Stage history and tool state separately. The draft's initial state remains
        # a stable memory snapshot until the entire turn is successfully committed.
        tool_ctx = ToolContext(session_id=normalized_sid, session_state=copy.deepcopy(session.state))
        working_messages: list[dict[str, Any]] = [{"role": "user", "content": cleaned_input}]
        tool_interactions: list[ToolInteraction] = []
        thoughts: list[str] = []

        def commit_turn(status: str, answer: str) -> RunResult:
            session.state = tool_ctx.session_state
            session.add_turn(
                user_input=cleaned_input, final_answer=answer,
                tool_interactions=tool_interactions, thoughts=thoughts,
            )
            try:
                self.session_manager.commit_session(session)
            except (OSError, ValueError, TypeError) as exc:
                return fail(
                    "会话保存失败，本轮更改未提交。请检查存储目录后重试。",
                    f"Session save failed: {exc}",
                )
            if status == "completed":
                self.tracer.record_step(trace_run, iterations_used, "final_answer", tool_output=answer)
            return finish(status, answer)

        tool_schemas = self.tool_registry.get_openai_schemas()
        parse_retries = 0
        for iteration in range(1, self.config.max_iterations + 1):
            try:
                messages, info = self.context_manager.prepare_request(session, working_messages, tool_schemas)
            except ContextBudgetError as exc:
                return fail(f"{exc}请缩短输入或调整预算。", f"ContextBudgetError: {exc}")
            if info is not None:
                compacted = True
                self.tracer.record_step(trace_run, iterations_used, "compaction", metadata=info)

            iterations_used = iteration
            # Step 2: Query LLM
            llm_start = time.perf_counter()
            try:
                raw_response = self.llm_client.chat(
                    messages=messages,
                    tools=tool_schemas if tool_schemas else None,
                    temperature=self.config.temperature,
                )
            except (LLMError, ConfigurationError) as exc:
                llm_ms = (time.perf_counter() - llm_start) * 1000.0
                return fail(
                    f"抱歉，调用模型时发生错误，请稍后重试。（详情：{exc}）",
                    f"LLM call failed: {exc}", llm_ms,
                )
            llm_ms = (time.perf_counter() - llm_start) * 1000.0

            # Parse LLM response into thought + (tool_calls | final_answer)
            try:
                parsed = self.parser.parse(raw_response)
            except OutputParseError as exc:
                self.tracer.record_step(
                    trace_run,
                    step=iteration,
                    event_type="error",
                    success=False,
                    error=f"OutputParseError: {exc}",
                    latency_ms=llm_ms,
                )
                if parse_retries < self.config.max_parse_retries and iteration < self.config.max_iterations:
                    parse_retries += 1
                    failed_assistant = (raw_response.content or "").strip()
                    if not failed_assistant:
                        if raw_response.raw_tool_calls:
                            failed_assistant = json.dumps(
                                raw_response.raw_tool_calls, ensure_ascii=False
                            )[:300]
                        else:
                            failed_assistant = "(empty or unparseable output)"
                    working_messages.append(
                        {"role": "assistant", "content": failed_assistant[:500]}
                    )
                    working_messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"[System Format Correction] Your previous output could not be parsed ({exc}). "
                                "Please either call a valid registered tool with valid JSON object arguments, "
                                "or respond directly with your final answer."
                            ),
                        }
                    )
                    continue

                return finish("error", f"抱歉，解析模型输出失败（{exc}）。请重新尝试或换一种表述。")

            if parsed.thought:
                thoughts.append(parsed.thought)

            self.tracer.record_step(
                trace_run,
                step=iteration,
                event_type="llm_decision",
                thought=parsed.thought,
                latency_ms=llm_ms,
                metadata={
                    "decision": "tool_call" if parsed.is_tool_call else "final_answer",
                    "requested_tools": [tc.name for tc in parsed.tool_calls],
                    "usage": raw_response.usage,
                },
            )

            # Direct reply or final answer after tool observations
            if not parsed.is_tool_call:
                return commit_turn("completed", parsed.final_answer or "")

            # Step 3: Execute requested tools in current session's isolated ToolContext
            working_messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in parsed.tool_calls
                    ],
                }
            )

            for tc in parsed.tool_calls:
                result = self.tool_registry.execute(tc, tool_ctx)
                tool_interactions.append(
                    ToolInteraction(call=tc, result=result, step_index=iteration)
                )
                self.tracer.record_step(
                    trace_run,
                    step=iteration,
                    event_type="tool_call",
                    tool_name=tc.name,
                    tool_args=tc.arguments,
                    tool_output=result.output,
                    success=result.success,
                    error=result.error,
                    latency_ms=result.latency_ms,
                )
                # Step 4: Feed tool observation back into working_messages for next iteration
                working_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": result.tool_call_id,
                        "name": result.name,
                        "content": self.context_manager.truncate_tool_output(result.output),
                    }
                )

        # Max iterations guard triggered
        executed_summary = ", ".join(ti.call.name for ti in tool_interactions) or "none"
        preview_part = ""
        if tool_interactions:
            recent_previews = [
                f"{ti.call.name} -> {ti.result.output.replace(chr(10), ' ').strip()[:80]}"
                for ti in tool_interactions[-3:]
            ]
            preview_part = " 最近工具结果预览：" + "；".join(recent_previews) + "。"
        fallback_answer = (
            f"已达到最大推理轮次限制（max_iterations={self.config.max_iterations}），"
            f"为防止死循环已中止当前任务。本轮已执行工具：{executed_summary}。{preview_part}"
        )
        self.tracer.record_step(
            trace_run,
            step=self.config.max_iterations,
            event_type="error",
            success=False,
            error=f"MaxIterationsError: reached limit {self.config.max_iterations}",
        )
        return commit_turn("max_iterations", fallback_answer)
