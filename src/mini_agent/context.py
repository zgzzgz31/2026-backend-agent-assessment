"""Context assembly, memory recall/placement, and turn-atomic context compaction."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from .exceptions import ContextBudgetError
from .llm import LLMClient
from .session import Session
from .types import Turn

DEFAULT_SYSTEM_PROMPT = (
    "You are MiniAgent, a helpful, concise, and accurate assistant.\n"
    "Rules:\n"
    "1. Use registered tools whenever external lookup, weather, calculation, or todo state is needed.\n"
    "2. Never fabricate tool results; inspect tool outputs carefully before answering.\n"
    "3. If a tool returns an error, adjust your arguments or explain the limitation clearly.\n"
    "4. Respect the current session's context and state; keep answers direct and well-structured."
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
_SUMMARY_THOUGHT_PAIR_RE = re.compile(
    r"<(thought|think)>(.*?)</\1>", re.DOTALL | re.IGNORECASE
)
_SUMMARY_OPEN_THOUGHT_RE = re.compile(r"<(?:thought|think)>", re.IGNORECASE)
_SUMMARY_CLOSE_THOUGHT_RE = re.compile(r"</(?:thought|think)>", re.IGNORECASE)


def _strip_summary_thoughts(text: str) -> str:
    """Remove <think>/<thought> blocks (including prefilled closing tags) from LLM summaries."""
    cleaned = _SUMMARY_THOUGHT_PAIR_RE.sub("", text).strip()
    while True:
        close_m = _SUMMARY_CLOSE_THOUGHT_RE.search(cleaned)
        if close_m is None:
            break
        if _SUMMARY_OPEN_THOUGHT_RE.search(cleaned, 0, close_m.start()) is not None:
            break
        cleaned = cleaned[close_m.end() :].strip()
    if _SUMMARY_OPEN_THOUGHT_RE.search(cleaned):
        raise ValueError("Summarizer LLM returned unclosed <think>/<thought> tag.")
    return cleaned


def estimate_tokens(text: str) -> int:
    """Estimate token count for mixed Chinese/English text without external tokenizer packages."""
    if not text:
        return 0
    cjk_chars = len(_CJK_RE.findall(text))
    other_chars = len(text) - cjk_chars
    return cjk_chars + math.ceil(other_chars / 4)


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate total prompt tokens across an OpenAI-style messages list."""
    total = 0
    for msg in messages:
        total += 4  # per-message framing overhead
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_tokens(content)
        for key in ("name", "tool_call_id"):
            if msg.get(key):
                total += estimate_tokens(msg[key])
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            total += estimate_tokens(json.dumps(tool_calls, ensure_ascii=False))
    return total


def estimate_tool_tokens(tools: list[dict[str, Any]] | None) -> int:
    if not tools:
        return 0
    return estimate_tokens(json.dumps({"tools": tools, "tool_choice": "auto"}, ensure_ascii=False))


def _clip_tokens(text: str, limit: int, *, keep_tail: bool = False) -> str:
    """Clip a mixed-language string using the same estimator as the final check."""
    if estimate_tokens(text) <= limit:
        return text
    marker = "[truncated]"
    if limit < estimate_tokens(marker):
        return ""
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        piece = text[-mid:] if keep_tail else text[:mid]
        if estimate_tokens(piece) + estimate_tokens(marker) <= limit:
            low = mid
        else:
            high = mid - 1
    if keep_tail:
        return marker + text[len(text) - low:]
    return text[:low] + marker


class ContextManager:
    """Controls what enters LLM context, memory placement, and turn-safe compaction.

    Context Placement Order:
    1. Static system prompt (stable prefix for instruction grounding & cache friendliness)
    2. Recalled Session Memory block (compacted summary + active session-scoped state such as todos)
    3. Recent completed whole Turns (user + paired tool_calls/tool_results + final answer;
       intermediate thoughts are deliberately excluded from cross-turn history to avoid bloat)
    4. Active turn working messages (current user prompt + intra-turn tool loop messages)
    """

    def __init__(
        self,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_context_tokens: int = 3000,
        keep_recent_turns: int = 4,
        max_tool_output_chars: int = 1500,
        max_summary_chars: int = 1200,
        summarizer_llm: LLMClient | None = None,
        merge_system_messages: bool = False,
        reserved_output_tokens: int = 256,
    ) -> None:
        self.system_prompt = system_prompt
        self.max_context_tokens = max_context_tokens
        if reserved_output_tokens < 0:
            raise ValueError("reserved_output_tokens must be >= 0.")
        self.reserved_output_tokens = reserved_output_tokens
        self.keep_recent_turns = max(1, keep_recent_turns)
        self.max_tool_output_chars = max(100, max_tool_output_chars)
        self.max_summary_chars = max(200, max_summary_chars)
        self.summarizer_llm = summarizer_llm
        self.merge_system_messages = merge_system_messages

    def truncate_tool_output(self, output: str) -> str:
        """Bound oversized tool output so a single tool cannot blow up context."""
        if len(output) <= self.max_tool_output_chars:
            return output
        omitted = len(output) - self.max_tool_output_chars
        return f"{output[:self.max_tool_output_chars]}... [truncated {omitted} chars]"

    def recall_session_memory(self, session: Session) -> str | None:
        """Recall session-scoped long-term memory (summary + structured state snapshot).

        Recall timing:
        - `session.summary` is recalled whenever prior turns have been compacted.
        - `session.state["todos"]` is recalled whenever the current session has todos,
          providing immediate state awareness without requiring an extra round-trip tool call.
        """
        sections: list[str] = []

        if session.summary.strip():
            sections.append(f"Conversation Summary (earlier turns):\n{session.summary.strip()}")

        todos = session.state.get("todos")
        if isinstance(todos, list) and todos:
            open_todos = [item for item in todos if not item.get("done")]
            done_todos = [item for item in todos if item.get("done")]
            ordered_todos = open_todos + done_todos
            todo_lines: list[str] = []
            for item in ordered_todos[:20]:
                status = "done" if item.get("done") else "open"
                todo_lines.append(
                    f"- [#{item.get('id')}] ({status}, {item.get('priority', 'medium')}) {item.get('title')}"
                )
            if len(ordered_todos) > 20:
                todo_lines.append(f"... ({len(ordered_todos) - 20} more items)")
            sections.append("Current Session Todos:\n" + "\n".join(todo_lines))

        if not sections:
            return None

        return (
            f"[Session Memory | session_id={session.session_id}]\n"
            + "\n\n".join(sections)
        )

    def build_messages(
        self,
        session: Session,
        working_messages: list[dict[str, Any]] | None = None,
        *,
        memory_block: str | None = None,
        use_memory_override: bool = False,
    ) -> list[dict[str, Any]]:
        """Assemble the full LLM message list in deterministic memory-placement order."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt}
        ]

        recalled = memory_block if use_memory_override else self.recall_session_memory(session)
        if recalled:
            if self.merge_system_messages:
                messages[0]["content"] = f"{self.system_prompt}\n\n{recalled}"
            else:
                messages.append({"role": "system", "content": recalled})

        for turn in session.turns:
            messages.extend(self._render_turn_messages(turn))

        if working_messages:
            messages.extend(working_messages)

        return messages

    def _render_turn_messages(self, turn: Turn) -> list[dict[str, Any]]:
        """Render one completed Turn atomically (grouping parallel calls from the same step)."""
        rendered: list[dict[str, Any]] = [{"role": "user", "content": turn.user_input}]

        groups: list[list[Any]] = []
        for interaction in turn.tool_interactions:
            if (
                groups
                and interaction.step_index is not None
                and groups[-1][0].step_index == interaction.step_index
            ):
                groups[-1].append(interaction)
            else:
                groups.append([interaction])

        for group in groups:
            rendered.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": interaction.call.id,
                            "type": "function",
                            "function": {
                                "name": interaction.call.name,
                                "arguments": json.dumps(
                                    interaction.call.arguments, ensure_ascii=False
                                ),
                            },
                        }
                        for interaction in group
                    ],
                }
            )
            for interaction in group:
                rendered.append(
                    {
                        "role": "tool",
                        "tool_call_id": interaction.result.tool_call_id,
                        "name": interaction.result.name,
                        "content": self.truncate_tool_output(interaction.result.output),
                    }
                )

        rendered.append({"role": "assistant", "content": turn.final_answer})
        return rendered

    def prepare_request(
        self,
        session: Session,
        working_messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """Enforce the estimated window before every decision, including retries."""
        schema_tokens = estimate_tool_tokens(tools)
        budget = self.max_context_tokens - self.reserved_output_tokens - schema_tokens
        messages = self.build_messages(session, working_messages)
        initial = estimate_messages_tokens(messages)
        if initial <= budget:
            return messages, None

        required = [{"role": "system", "content": self.system_prompt}, working_messages[0]]
        if estimate_messages_tokens(required) > budget:
            raise ContextBudgetError("系统提示、用户输入、工具定义与回复预留量超过上下文预算。")

        info = self.maybe_compact(session, working_messages, message_budget=budget)
        if info is not None:
            messages = self.build_messages(session, working_messages)
        excess = estimate_messages_tokens(messages) - budget
        # Reduce only the outbound view, oldest observations first. Preserve every
        # call id, its argument object and all matching results, including batches.
        for i, msg in enumerate(messages):
            if excess <= 0:
                break
            if msg["role"] != "tool":
                continue
            size = estimate_tokens(msg["content"])
            clipped = _clip_tokens(msg["content"], max(24, size - excess))
            messages[i] = {**msg, "content": clipped}
            excess -= size - estimate_tokens(clipped)

        if excess > 0:
            # A large todo snapshot must never permanently truncate session.state.
            memory = self.recall_session_memory(session)
            if memory:
                clipped = _clip_tokens(memory, estimate_tokens(memory) - excess - 1)
                if self.merge_system_messages:
                    messages[0]["content"] = self.system_prompt + ("\n\n" + clipped if clipped else "")
                elif clipped:
                    messages[1]["content"] = clipped
                else:
                    messages.pop(1)

        used = estimate_messages_tokens(messages)
        if used > budget:
            raise ContextBudgetError("保留完整工具调用和当前问题后仍超出上下文预算。")
        info = info or {"evicted_turns": 0, "kept_turns": len(session.turns), "tokens_before": initial}
        info.update(
            tokens_after=used,
            message_budget=budget,
            schema_tokens=schema_tokens,
            reserved_output_tokens=self.reserved_output_tokens,
        )
        return messages, info

    @staticmethod
    def _split_turns(turns: list[Turn], keep_count: int) -> tuple[list[Turn], list[Turn]]:
        if keep_count <= 0:
            return list(turns), []
        return turns[:-keep_count], turns[-keep_count:]

    def _estimate_candidate_tokens(
        self,
        session: Session,
        summary: str,
        kept: list[Turn],
        working_messages: list[dict[str, Any]] | None,
    ) -> int:
        temp_session = Session(
            session_id=session.session_id,
            title=session.title,
            turns=kept,
            summary=summary,
            state=session.state,
        )
        return estimate_messages_tokens(self.build_messages(temp_session, working_messages))

    def maybe_compact(
        self,
        session: Session,
        working_messages: list[dict[str, Any]] | None = None,
        *,
        force: bool = False,
        message_budget: int | None = None,
    ) -> dict[str, Any] | None:
        """Compact older whole turns into session.summary when context exceeds budget.

        Returns compaction metadata dict if compaction occurred, else None.
        Guarantees turn-atomic eviction so no tool_call/tool_result pair is ever split,
        and iteratively reduces kept turns until within budget (or min_keep is reached).
        """
        budget = self.max_context_tokens if message_budget is None else message_budget
        has_working = bool(working_messages)
        min_keep = 0 if has_working else 1

        if not session.turns:
            return None
        if not has_working and len(session.turns) <= 1:
            return None

        before_messages = self.build_messages(session, working_messages)
        tokens_before = estimate_messages_tokens(before_messages)

        if not force and tokens_before <= budget:
            return None

        if len(session.turns) > self.keep_recent_turns:
            keep_count = self.keep_recent_turns
        elif len(session.turns) > 1:
            keep_count = max(min_keep, len(session.turns) // 2)
        else:
            keep_count = 0

        over_budget = tokens_before > budget

        # Pre-shrink keep_count before invoking an LLM summarizer if kept turns alone exceed budget
        if over_budget and self.summarizer_llm is not None:
            while keep_count > min_keep:
                _, probe_kept = self._split_turns(session.turns, keep_count)
                if (
                    self._estimate_candidate_tokens(
                        session, session.summary, probe_kept, working_messages
                    )
                    <= budget
                ):
                    break
                keep_count -= 1

        evicted, kept = self._split_turns(session.turns, keep_count)
        if not evicted:
            return None

        new_summary, used_llm = self._summarize_turns(session.summary, evicted)
        tokens_after = self._estimate_candidate_tokens(
            session, new_summary, kept, working_messages
        )

        # Iteratively reduce keep_count until within budget or min_keep is reached
        while over_budget and tokens_after > budget and keep_count > min_keep:
            keep_count -= 1
            if self.summarizer_llm is None:
                evicted, kept = self._split_turns(session.turns, keep_count)
                new_summary, used_llm = self._summarize_turns(session.summary, evicted)
            else:
                newly_evicted = kept[0]
                evicted.append(newly_evicted)
                kept = kept[1:]
                new_summary, step_used_llm = self._summarize_turns(new_summary, [newly_evicted])
                used_llm = used_llm or step_used_llm
            tokens_after = self._estimate_candidate_tokens(
                session, new_summary, kept, working_messages
            )

        # After the last eviction, a summary alone can still exceed the window.
        # Keep its newest facts. If the active request leaves no useful space,
        # retain the stored summary and reduce only the outbound view instead.
        if has_working and tokens_after > budget:
            available = estimate_tokens(new_summary) - (tokens_after - budget) - 1
            if available >= 24:
                new_summary = _clip_tokens(new_summary, available, keep_tail=True)
                # Discard a partial oldest line if there are complete newer lines.
                _, _, complete = new_summary.partition("\n")
                if complete:
                    new_summary = "...\n" + complete
                tokens_after = self._estimate_candidate_tokens(session, new_summary, kept, working_messages)

        session.summary = new_summary
        session.turns = kept

        return {
            "evicted_turns": len(evicted),
            "kept_turns": len(kept),
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "used_llm_summarizer": used_llm,
        }

    def _summarize_turns(
        self, existing_summary: str, evicted_turns: list[Turn]
    ) -> tuple[str, bool]:
        if self.summarizer_llm is not None:
            try:
                return self._llm_summarize(existing_summary, evicted_turns), True
            except Exception:
                # Never fail the main turn just because summarization LLM errored
                pass
        return self._deterministic_summarize(existing_summary, evicted_turns), False

    def _llm_summarize(self, existing_summary: str, evicted_turns: list[Turn]) -> str:
        assert self.summarizer_llm is not None
        transcript_lines: list[str] = []
        for turn in evicted_turns:
            tools_used = ", ".join(ti.call.name for ti in turn.tool_interactions) or "none"
            transcript_lines.append(
                f"Turn #{turn.turn_id}: User={turn.user_input} | Tools={tools_used} | Assistant={turn.final_answer}"
            )
        prompt = (
            "Summarize the following conversation history into concise bullet points preserving key facts, "
            "decisions, calculations, preferences, and pending items. Stay under 200 words.\n\n"
            f"Existing Summary:\n{existing_summary or '(none)'}\n\n"
            "New Turns to Fold In:\n" + "\n".join(transcript_lines)
        )
        messages = [
            {"role": "system", "content": "You produce concise, factual conversation summaries."},
            {"role": "user", "content": prompt},
        ]
        if estimate_messages_tokens(messages) + self.reserved_output_tokens > self.max_context_tokens:
            raise ContextBudgetError("摘要请求超过上下文预算，改用本地摘要。")
        resp = self.summarizer_llm.chat(messages=messages, tools=None, temperature=0.0)
        text = _strip_summary_thoughts(resp.content or "")
        if not text:
            raise ValueError("Summarizer LLM returned empty summary.")
        if len(text) <= self.max_summary_chars:
            return text
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        kept_lines: list[str] = []
        used = 0
        for ln in lines:
            sep = 1 if kept_lines else 0
            if used + len(ln) + sep <= self.max_summary_chars:
                kept_lines.append(ln)
                used += len(ln) + sep
            else:
                break
        if kept_lines:
            return "\n".join(kept_lines)
        return text[: self.max_summary_chars - 3].rstrip() + "..."

    def _deterministic_summarize(self, existing_summary: str, evicted_turns: list[Turn]) -> str:
        lines: list[str] = []
        if existing_summary.strip():
            for raw_line in existing_summary.strip().splitlines():
                cleaned_line = raw_line.strip()
                if cleaned_line and cleaned_line != "...":
                    lines.append(cleaned_line)

        for turn in evicted_turns:
            user_brief = turn.user_input.replace("\n", " ").strip()[:60]
            ans_brief = turn.final_answer.replace("\n", " ").strip()[:80]
            if turn.tool_interactions:
                tool_notes = "; ".join(
                    f"{ti.call.name}({json.dumps(ti.call.arguments, ensure_ascii=False)[:40]})"
                    f"=>{ti.result.output.replace(chr(10), ' ').strip()[:50]}"
                    for ti in turn.tool_interactions
                )
                lines.append(
                    f"- Turn {turn.turn_id}: U='{user_brief}' | Tools=[{tool_notes}] | A='{ans_brief}'"
                )
            else:
                lines.append(f"- Turn {turn.turn_id}: U='{user_brief}' | A='{ans_brief}'")

        combined = "\n".join(lines)
        if len(combined) <= self.max_summary_chars:
            return combined

        # Drop whole oldest lines so summary never slices mid-line
        kept_lines: list[str] = []
        budget = self.max_summary_chars - 4  # reserve space for "...\n"
        used = 0
        for line in reversed(lines):
            sep = 1 if kept_lines else 0
            if used + len(line) + sep <= budget:
                kept_lines.append(line)
                used += len(line) + sep
            else:
                break

        if kept_lines:
            kept_lines.reverse()
            return "...\n" + "\n".join(kept_lines)

        # Fallback only if a single line alone exceeds max_summary_chars
        newest = lines[-1]
        return newest[: self.max_summary_chars - 3] + "..."
