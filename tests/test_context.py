"""Unit tests for ContextManager: placement order, memory recall, truncation, and turn-atomic compaction."""

from __future__ import annotations

from typing import Any

import pytest

from mini_agent.context import ContextManager, estimate_messages_tokens
from mini_agent.exceptions import LLMError
from mini_agent.llm import ScriptedLLMClient
from mini_agent.session import Session
from mini_agent.types import LLMResponse, ToolCall, ToolInteraction, ToolResult, Turn


def _assert_no_orphaned_tool_messages(messages: list[dict[str, Any]]) -> None:
    """Invariant: every 'tool' message must match an immediately preceding assistant tool_call."""
    pending_ids: set[str] = set()
    for idx, msg in enumerate(messages):
        role = msg["role"]
        if role == "assistant" and msg.get("tool_calls"):
            pending_ids = {tc["id"] for tc in msg["tool_calls"]}
        elif role == "tool":
            call_id = msg.get("tool_call_id")
            assert call_id in pending_ids, (
                f"Orphaned tool message at index {idx}: tool_call_id={call_id} "
                f"not in pending_ids={pending_ids}"
            )
            pending_ids.remove(call_id)
        else:
            assert not pending_ids, (
                f"Unresolved tool_calls {pending_ids} before message index {idx} (role={role})"
            )
    assert not pending_ids, f"Trailing unresolved tool_calls at end: {pending_ids}"


def test_memory_placement_order_and_thought_exclusion() -> None:
    session = Session(session_id="win1")
    session.state["todos"] = [{"id": 1, "title": "带雨伞", "priority": "high", "done": False}]
    session.add_turn(
        user_input="上海天气怎么样？",
        final_answer="上海小雨，16度。",
        tool_interactions=[
            ToolInteraction(
                call=ToolCall(id="c1", name="weather", arguments={"city": "上海"}),
                result=ToolResult(tool_call_id="c1", name="weather", output='{"condition": "Light Rain"}'),
            )
        ],
        thoughts=["INTERNAL_SECRET_THOUGHT_SHOULD_NOT_ENTER_FUTURE_CONTEXT"],
    )

    cm = ContextManager()
    messages = cm.build_messages(session, working_messages=[{"role": "user", "content": "明天呢？"}])

    # [0] static system prompt, [1] recalled Session Memory, [2..5] turn 1, [6] current user
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "system"
    assert "[Session Memory | session_id=win1]" in messages[1]["content"]
    assert "带雨伞" in messages[1]["content"]
    assert messages[2] == {"role": "user", "content": "上海天气怎么样？"}
    assert messages[-1] == {"role": "user", "content": "明天呢？"}

    # Intermediate thought must NOT pollute cross-turn context
    serialized = str(messages)
    assert "INTERNAL_SECRET_THOUGHT_SHOULD_NOT_ENTER_FUTURE_CONTEXT" not in serialized
    _assert_no_orphaned_tool_messages(messages)


def test_tool_output_truncation() -> None:
    cm = ContextManager(max_tool_output_chars=120)
    huge = "x" * 500
    truncated = cm.truncate_tool_output(huge)
    assert len(truncated) < 200
    assert "[truncated 380 chars]" in truncated


def test_turn_atomic_compaction_reduces_tokens_without_orphaning_tools() -> None:
    session = Session(session_id="long_session")
    for i in range(1, 7):
        session.add_turn(
            user_input=f"第 {i} 轮请求：请帮我计算并分析项目进度数据 " + ("详情" * 35),
            final_answer=f"第 {i} 轮结论：已完成分析，关键数值={i * 100} " + ("说明" * 35),
            tool_interactions=[
                ToolInteraction(
                    call=ToolCall(id=f"c_{i}", name="calculator", arguments={"expression": f"{i}*100"}),
                    result=ToolResult(
                        tool_call_id=f"c_{i}",
                        name="calculator",
                        output=f'{{"ok": true, "result": {i * 100}}}',
                    ),
                )
            ],
        )

    cm = ContextManager(max_context_tokens=1300, keep_recent_turns=2)
    before_tokens = estimate_messages_tokens(cm.build_messages(session))
    assert before_tokens > 1300

    info = cm.maybe_compact(session)
    assert info is not None
    assert info["evicted_turns"] == 4
    assert info["kept_turns"] == 2
    assert info["tokens_after"] < info["tokens_before"]
    assert info["tokens_after"] <= 1300

    # Older turns folded into summary; recent 2 whole turns remain
    assert len(session.turns) == 2
    assert [t.turn_id for t in session.turns] == [5, 6]
    assert "Turn 1" in session.summary
    assert "Turn 4" in session.summary

    # Verify rebuilt messages contain summary and ZERO orphaned tool messages
    rebuilt = cm.build_messages(session, working_messages=[{"role": "user", "content": "继续"}])
    assert any("Conversation Summary" in m["content"] for m in rebuilt if m["role"] == "system")
    _assert_no_orphaned_tool_messages(rebuilt)


def test_llm_summarizer_and_deterministic_fallback() -> None:
    # Case 1: LLM summarizer succeeds
    s1 = Session(session_id="llm_sum")
    s1.add_turn("查北京天气", "北京晴朗18度")
    s1.add_turn("记个跑步待办", "已添加跑步待办")
    s1.add_turn("再查上海天气", "上海小雨16度")

    summarizer_ok = ScriptedLLMClient([LLMResponse(content="- 北京晴18度；已记跑步待办。")])
    cm_ok = ContextManager(keep_recent_turns=1, summarizer_llm=summarizer_ok)
    info = cm_ok.maybe_compact(s1, force=True)
    assert info is not None
    assert info["used_llm_summarizer"] is True
    assert s1.summary == "- 北京晴18度；已记跑步待办。"

    # Case 2: LLM summarizer errors -> falls back cleanly to deterministic summary
    s2 = Session(session_id="fallback_sum")
    s2.add_turn("写周报", "已完成大纲")
    s2.add_turn("加一条待办", "已记录")
    summarizer_fail = ScriptedLLMClient([LLMError("503 Service Unavailable")])
    cm_fail = ContextManager(keep_recent_turns=1, summarizer_llm=summarizer_fail)
    info2 = cm_fail.maybe_compact(s2, force=True)
    assert len(summarizer_fail.calls) == 1
    assert info2 is not None
    assert info2["used_llm_summarizer"] is False
    assert "写周报" in s2.summary


def test_iterative_compaction_reduces_keep_count_and_supports_zero_with_working() -> None:
    # Case 1: Without working_messages, tight budget iteratively reduces keep_count down to 1
    s1 = Session(session_id="iter_reduce")
    for i in range(1, 5):
        s1.add_turn(f"问题 {i}: " + ("背景" * 40), f"回答 {i}: " + ("结论" * 40))

    cm1 = ContextManager(max_context_tokens=500, keep_recent_turns=3, max_summary_chars=250)
    info1 = cm1.maybe_compact(s1)
    assert info1 is not None
    assert info1["kept_turns"] == 1
    assert info1["evicted_turns"] == 3
    assert [t.turn_id for t in s1.turns] == [4]

    # Case 2: With working_messages, even 1 oversized historical turn can be compacted to kept_turns=0
    s2 = Session(session_id="iter_zero")
    s2.add_turn("第一轮超长背景：" + ("内容" * 120), "第一轮超长回答：" + ("分析" * 120))
    cm2 = ContextManager(max_context_tokens=300, keep_recent_turns=2, max_summary_chars=200)
    info2 = cm2.maybe_compact(s2, working_messages=[{"role": "user", "content": "继续"}])
    assert info2 is not None
    assert info2["kept_turns"] == 0
    assert info2["evicted_turns"] == 1
    assert s2.turns == []
    assert "Turn 1" in s2.summary


def test_history_summary_itself_is_bounded_after_last_turn_eviction() -> None:
    s = Session("history")
    for _ in range(4):
        s.add_turn("字" * 150, "答" * 200)
    cm = ContextManager(max_context_tokens=500, keep_recent_turns=2)
    active = [{"role": "user", "content": "继续"}]
    info = cm.maybe_compact(s, working_messages=active)
    assert info and info["kept_turns"] == 0
    assert info["tokens_after"] == estimate_messages_tokens(cm.build_messages(s, active)) <= 500
    assert "Turn 4" in s.summary


def test_oversized_summarizer_request_falls_back_before_calling_model() -> None:
    s = Session("s")
    s.add_turn("字" * 4000, "内容")
    llm = ScriptedLLMClient([LLMResponse(content="unexpected")])
    cm = ContextManager(max_context_tokens=1000, summarizer_llm=llm)
    info = cm.maybe_compact(s, working_messages=[{"role": "user", "content": "继续"}])
    assert info and not info["used_llm_summarizer"]
    assert not llm.calls and "Turn 1" in s.summary


@pytest.mark.parametrize("merge", [False, True])
def test_large_todo_snapshot_only_trims_the_outbound_view(merge: bool) -> None:
    s = Session("todo")
    title = "细节" * 1500
    s.state["todos"] = [{"id": 1, "title": title, "done": False}]
    cm = ContextManager(max_context_tokens=1000, merge_system_messages=merge)
    question = {"role": "user", "content": "还有什么待办？"}
    messages, info = cm.prepare_request(s, [question], [])
    assert info and info["evicted_turns"] == 0
    assert estimate_messages_tokens(messages) + cm.reserved_output_tokens <= 1000
    assert messages[0]["content"].startswith(cm.system_prompt) and messages[-1] == question
    assert "[truncated]" in messages[-2]["content"]
    assert s.state["todos"][0]["title"] == title


def test_llm_summarizer_strips_think_tags_and_deterministic_drops_whole_lines() -> None:
    # LLM summarizer strips <think> blocks so internal reasoning never enters session.summary
    s_think = Session(session_id="strip_think")
    s_think.add_turn("查天气", "上海小雨")
    s_think.add_turn("记待办", "带伞")
    summarizer = ScriptedLLMClient([LLMResponse(content="<think>internal</think>- 上海小雨；已记带伞。")])
    cm_think = ContextManager(keep_recent_turns=1, summarizer_llm=summarizer)
    info = cm_think.maybe_compact(s_think, force=True)
    assert info is not None and info["used_llm_summarizer"] is True
    assert "<think>" not in s_think.summary
    assert s_think.summary == "- 上海小雨；已记带伞。"

    # Deterministic summary includes brief tool output preview and trims whole lines (never mid-line)
    s_det = Session(session_id="det_lines")
    for i in range(1, 6):
        s_det.add_turn(
            f"查询城市 {i}",
            f"城市 {i} 天气结论",
            tool_interactions=[
                ToolInteraction(
                    call=ToolCall(id=f"w_{i}", name="weather", arguments={"city": f"city_{i}"}),
                    result=ToolResult(
                        tool_call_id=f"w_{i}",
                        name="weather",
                        output=f'{{"condition": "Rain_{i}", "temp": {10 + i}}}',
                    ),
                )
            ],
        )
    cm_det = ContextManager(max_context_tokens=10, keep_recent_turns=1, max_summary_chars=240)
    cm_det.maybe_compact(s_det)
    assert len(s_det.summary) <= 240
    assert "Rain_" in s_det.summary
    lines = s_det.summary.splitlines()
    assert lines[0] == "..."
    assert all(line.startswith("- Turn ") for line in lines[1:])


def test_recall_prioritizes_open_todos_and_merge_system_messages() -> None:
    session = Session(session_id="todo_prio")
    # 21 done todos followed by 2 open todos -> open todos must appear first (not hidden past cap 20)
    todos = [
        {"id": i, "title": f"Completed task {i}", "priority": "low", "done": True}
        for i in range(1, 22)
    ]
    todos.append({"id": 22, "title": "Urgent open task A", "priority": "high", "done": False})
    todos.append({"id": 23, "title": "Urgent open task B", "priority": "medium", "done": False})
    session.state["todos"] = todos

    cm = ContextManager(merge_system_messages=True)
    recalled = cm.recall_session_memory(session)
    assert recalled is not None
    assert "Urgent open task A" in recalled
    assert "Urgent open task B" in recalled
    assert recalled.index("Urgent open task A") < recalled.index("Completed task 1")

    msgs = cm.build_messages(session, working_messages=[{"role": "user", "content": "hi"}])
    system_msgs = [m for m in msgs if m["role"] == "system"]
    assert len(system_msgs) == 1
    assert "[Session Memory | session_id=todo_prio]" in system_msgs[0]["content"]


def test_parallel_tool_calls_grouped_in_turn_replay_and_backwards_compatible() -> None:
    turn = Turn(
        turn_id=1,
        user_input="查上海天气并看下待办",
        final_answer="上海小雨，当前无待办。",
        tool_interactions=[
            ToolInteraction(
                call=ToolCall(id="p1", name="weather", arguments={"city": "上海"}),
                result=ToolResult(tool_call_id="p1", name="weather", output='{"condition": "Light Rain"}'),
                step_index=1,
            ),
            ToolInteraction(
                call=ToolCall(id="p2", name="todo", arguments={"action": "list"}),
                result=ToolResult(tool_call_id="p2", name="todo", output='{"todos": []}'),
                step_index=1,
            ),
        ],
    )
    # Round-trip serialization preserves step_index
    restored = Turn.from_dict(turn.to_dict())
    assert [ti.step_index for ti in restored.tool_interactions] == [1, 1]

    session = Session(session_id="parallel_s", turns=[restored])
    cm = ContextManager()
    msgs = cm.build_messages(session)
    assistant_tool_msgs = [m for m in msgs if m["role"] == "assistant" and m.get("tool_calls")]
    assert len(assistant_tool_msgs) == 1
    assert [tc["id"] for tc in assistant_tool_msgs[0]["tool_calls"]] == ["p1", "p2"]
    _assert_no_orphaned_tool_messages(msgs)

    # Legacy serialized JSON without step_index still deserializes cleanly
    legacy_dict = turn.to_dict()
    for item in legacy_dict["tool_interactions"]:
        item.pop("step_index", None)
    legacy_turn = Turn.from_dict(legacy_dict)
    assert all(ti.step_index is None for ti in legacy_turn.tool_interactions)


def test_multipass_llm_summarizer_reports_used_llm_and_trims_clean_lines() -> None:
    s = Session(session_id="mix_llm")
    for i in range(1, 5):
        s.add_turn(f"Turn {i} user " + "背景" * 30, f"Turn {i} ans " + "详情" * 30)

    # Pass 1 succeeds with LLM summary, Pass 2 fails -> used_llm_summarizer stays True
    summ = ScriptedLLMClient(
        [
            LLMResponse(content="- 关键事实 A\n- 关键事实 B " + "细节" * 160),
            LLMError("503 on pass 2"),
        ]
    )
    cm = ContextManager(
        max_context_tokens=1000,
        keep_recent_turns=2,
        max_summary_chars=450,
        summarizer_llm=summ,
    )
    info = cm.maybe_compact(s, message_budget=500)
    assert len(summ.calls) == 2
    assert info is not None
    assert info["used_llm_summarizer"] is True
    assert len(s.summary) <= 450

    # Single-pass LLM summary exceeding max_summary_chars drops whole trailing lines cleanly
    s2 = Session(session_id="trim_llm")
    s2.add_turn("Q1", "A1")
    s2.add_turn("Q2", "A2")
    long_lines = "\n".join(f"- Fact line {i}: summary detail item" for i in range(1, 15))
    cm2 = ContextManager(
        keep_recent_turns=1,
        max_summary_chars=210,
        summarizer_llm=ScriptedLLMClient([LLMResponse(content=long_lines)]),
    )
    cm2.maybe_compact(s2, force=True)
    assert len(s2.summary) <= 210
    assert all(line.startswith("- Fact line ") for line in s2.summary.splitlines())
