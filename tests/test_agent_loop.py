"""End-to-end integration tests for MiniAgent loop, multi-session isolation, follow-ups, errors, and traces."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from mini_agent import (
    AgentConfig,
    ExecutionTracer,
    LLMResponse,
    MiniAgent,
    ScriptedLLMClient,
    SessionManager,
    create_default_registry,
)
from mini_agent.context import estimate_messages_tokens, estimate_tool_tokens
from mini_agent.exceptions import LLMError


def _tool_resp(thought: str, call_id: str, name: str, args: dict) -> LLMResponse:
    return LLMResponse(
        content=f"<thought>{thought}</thought>",
        raw_tool_calls=[
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        ],
    )


def test_direct_reply_without_tools() -> None:
    llm = ScriptedLLMClient([LLMResponse(content="<thought>Simple question.</thought>Hello! I am MiniAgent.")])
    agent = MiniAgent(llm_client=llm)

    res = agent.run("s1", "Hi there")
    assert res.status == "completed"
    assert res.iterations_used == 1
    assert res.answer == "Hello! I am MiniAgent."
    assert len(llm.calls) == 1
    assert len(llm.calls[0]["tools"]) == 4  # All 4 tool schemas passed to LLM
    assert any(s.event_type == "llm_decision" and s.thought == "Simple question." for s in res.trace.steps)


def test_multi_step_tool_loop_weather_and_todo() -> None:
    llm = ScriptedLLMClient(
        [
            _tool_resp("Query Shanghai weather first.", "c1", "weather", {"city": "上海"}),
            _tool_resp("It rains; record umbrella todo.", "c2", "todo", {"action": "add", "title": "带雨伞"}),
            LLMResponse(content="<thought>Done.</thought>上海小雨，已为你记下【带雨伞】待办。"),
        ]
    )
    agent = MiniAgent(llm_client=llm)

    res = agent.run("window_1", "查上海天气并记带伞待办")
    assert res.status == "completed"
    assert res.iterations_used == 3
    assert "带雨伞" in res.answer

    # Verify tool observation from step 1 was actually sent to step 2 LLM call
    step2_msgs = llm.calls[1]["messages"]
    tool_msgs = [m for m in step2_msgs if m["role"] == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["name"] == "weather"
    assert "Light Rain" in tool_msgs[0]["content"]

    # Verify todo persisted inside window_1 session state
    todos = agent.session_manager.get_session("window_1").state["todos"]
    assert len(todos) == 1
    assert todos[0]["title"] == "带雨伞"


def test_window1_and_window2_strict_session_isolation_and_followups() -> None:
    """Proves requirement:
    Window 1 (weather + todo) and Window 2 (weekly report + todo) run interleaved
    with pure and tool-based follow-ups, with ZERO cross-session contamination.
    """
    llm = ScriptedLLMClient(
        [
            # 1) window_1 turn 1: weather -> todo -> answer
            _tool_resp("Check weather", "w1_c1", "weather", {"city": "上海"}),
            _tool_resp("Add rain todo", "w1_c2", "todo", {"action": "add", "title": "出门带雨伞"}),
            LLMResponse(content="上海小雨，已记待办：出门带雨伞。"),
            # 2) window_2 turn 1: search -> todo -> answer
            _tool_resp("Search weekly report", "w2_c1", "search", {"query": "周报"}),
            _tool_resp("Add report todo", "w2_c2", "todo", {"action": "add", "title": "周五交周报"}),
            LLMResponse(content="已生成周报大纲，并记待办：周五交周报。"),
            # 3) window_1 turn 2: TOOL FOLLOW-UP (calculator)
            _tool_resp("Calculate commute", "w1_c3", "calculator", {"expression": "30 + 15"}),
            LLMResponse(content="加上雨天预留时间一共 45 分钟，记得带雨伞。"),
            # 4) window_2 turn 2: PURE CONVERSATIONAL FOLLOW-UP (no tools)
            LLMResponse(content="好的，精简版周报如下：1.完成Agent核心 2.完成测试 3.下周上线。"),
        ]
    )
    agent = MiniAgent(llm_client=llm)

    r1 = agent.run("window_1", "查上海天气并记带伞待办")
    r2 = agent.run("window_2", "帮我写周报并记周五交周报待办")
    r3 = agent.run("window_1", "平时通勤 30 分钟，雨天多留 15 分钟总共多久？")
    r4 = agent.run("window_2", "把刚才周报精简成三点")

    assert all(r.status == "completed" for r in (r1, r2, r3, r4))
    assert "45" in r3.answer
    assert "精简版周报" in r4.answer

    # Inspect EXACT payload sent to LLM on window_1 follow-up (call index 6)
    w1_followup_payload = json.dumps(llm.calls[6]["messages"], ensure_ascii=False)
    assert "出门带雨伞" in w1_followup_payload
    assert "上海" in w1_followup_payload
    assert "周报" not in w1_followup_payload
    assert "周五交周报" not in w1_followup_payload

    # Inspect EXACT payload sent to LLM on window_2 pure follow-up (call index 8)
    w2_followup_payload = json.dumps(llm.calls[8]["messages"], ensure_ascii=False)
    assert "周报" in w2_followup_payload
    assert "周五交周报" in w2_followup_payload
    assert "出门带雨伞" not in w2_followup_payload
    assert "Light Rain" not in w2_followup_payload

    # Check isolated session states directly
    assert [t["title"] for t in agent.session_manager.get_session("window_1").state["todos"]] == ["出门带雨伞"]
    assert [t["title"] for t in agent.session_manager.get_session("window_2").state["todos"]] == ["周五交周报"]


def test_max_iterations_guard_prevents_infinite_loop() -> None:
    infinite_calls = [
        _tool_resp("Keep calling calculator", f"c_{i}", "calculator", {"expression": "1+1"})
        for i in range(10)
    ]
    llm = ScriptedLLMClient(infinite_calls)
    agent = MiniAgent(llm_client=llm, config=AgentConfig(max_iterations=3))

    res = agent.run("loop_session", "Keep calculating forever")
    assert res.status == "max_iterations"
    assert res.iterations_used == 3
    assert len(llm.calls) == 3
    assert "max_iterations=3" in res.answer
    assert any("MaxIterationsError" in (s.error or "") for s in res.trace.steps)


def test_parse_error_self_repair_and_tool_error_recovery() -> None:
    llm = ScriptedLLMClient(
        [
            # Iteration 1: Malformed JSON arguments -> triggers OutputParseError self-repair
            LLMResponse(
                raw_tool_calls=[
                    {"id": "bad_1", "function": {"name": "calculator", "arguments": "{broken"}}
                ]
            ),
            # Iteration 2: Calls an unknown tool -> tool error fed back as observation
            _tool_resp("Try wrong tool name", "bad_2", "calc_wrong", {"expression": "2+2"}),
            # Iteration 3: Recovers and calls real calculator
            _tool_resp("Use registered calculator", "ok_3", "calculator", {"expression": "2 + 2"}),
            # Iteration 4: Final answer
            LLMResponse(content="计算结果是 4。"),
        ]
    )
    agent = MiniAgent(llm_client=llm, config=AgentConfig(max_iterations=6, max_parse_retries=2))

    res = agent.run("recover_session", "帮我算 2+2")
    assert res.status == "completed"
    assert res.iterations_used == 4
    assert "4" in res.answer

    # Confirm corrective system hint was injected before iteration 2
    iter2_payload = json.dumps(llm.calls[1]["messages"], ensure_ascii=False)
    assert "System Format Correction" in iter2_payload

    # Confirm unknown tool error observation was injected before iteration 3
    iter3_payload = json.dumps(llm.calls[2]["messages"], ensure_ascii=False)
    assert "Unknown tool 'calc_wrong'" in iter3_payload


def test_llm_network_error_handled_gracefully_without_corrupting_session() -> None:
    llm = ScriptedLLMClient([LLMError("Connection timed out")])
    agent = MiniAgent(llm_client=llm)

    res = agent.run("err_session", "Hello")
    assert res.status == "error"
    assert "Connection timed out" in res.answer
    assert len(agent.session_manager.get_session("err_session").turns) == 0
    assert any(s.event_type == "error" for s in res.trace.steps)


def test_automatic_compaction_and_jsonl_trace_logging(tmp_path: Path) -> None:
    log_file = tmp_path / "traces.jsonl"
    llm = ScriptedLLMClient(
        [
            LLMResponse(content="回复一：" + "内容" * 60),
            LLMResponse(content="回复二：" + "内容" * 60),
            LLMResponse(content="回复三：" + "内容" * 60),
            LLMResponse(content="回复四：我记得之前聊过的第一轮主题。"),
        ]
    )
    config = AgentConfig(
        max_iterations=4,
        # The window includes four tool schemas and 256 reserved reply tokens.
        max_context_tokens=1470,
        keep_recent_turns=1,
        trace_log_path=str(log_file),
    )
    agent = MiniAgent(
        llm_client=llm,
        tool_registry=create_default_registry(),
        session_manager=SessionManager(),
        tracer=ExecutionTracer(log_path=log_file),
        config=config,
    )

    agent.run("compact_s", "第一轮问题：" + "背景" * 50)
    agent.run("compact_s", "第二轮问题：" + "细节" * 50)
    r3 = agent.run("compact_s", "第三轮问题：" + "补充" * 50)
    r4 = agent.run("compact_s", "第四轮追问：总结之前的内容")

    assert r3.compacted or r4.compacted
    assert len(llm.calls) == 4
    session = agent.session_manager.get_session("compact_s")
    assert session.summary != ""
    assert "第一轮问题" in session.summary

    # Verify JSONL trace log written cleanly to disk
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4
    parsed_records = [json.loads(line) for line in lines]
    assert all(rec["session_id"] == "compact_s" and rec["status"] == "completed" for rec in parsed_records)
    assert any(
        step["event_type"] == "compaction"
        for rec in parsed_records
        for step in rec["steps"]
    )


def test_empty_input_and_exhausted_parse_retries() -> None:
    # Empty input must not call LLM
    llm_empty = ScriptedLLMClient([])
    agent_empty = MiniAgent(llm_client=llm_empty)
    r_empty = agent_empty.run("s_empty", "   ")
    assert r_empty.status == "error"
    assert r_empty.iterations_used == 0
    assert len(llm_empty.calls) == 0

    # Repeated unparseable output exhausts max_parse_retries gracefully
    llm_bad = ScriptedLLMClient([LLMResponse(content="   "), LLMResponse(content="   ")])
    agent_bad = MiniAgent(
        llm_client=llm_bad,
        config=AgentConfig(max_iterations=5, max_parse_retries=1),
    )
    r_bad = agent_bad.run("s_bad", "hi")
    assert r_bad.status == "error"
    assert r_bad.iterations_used == 2
    assert "解析模型输出失败" in r_bad.answer
    assert len(agent_bad.session_manager.get_session("s_bad").turns) == 0


def test_intra_turn_prefix_stability_on_state_mutation() -> None:
    """Memory is recalled at turn start, so mutating todos mid-turn preserves prompt prefix stability
    within the turn and surfaces the updated todo in Session Memory on the NEXT turn."""
    llm = ScriptedLLMClient(
        [
            _tool_resp("Add todo", "c1", "todo", {"action": "add", "title": "买咖啡"}),
            LLMResponse(content="已记下买咖啡。"),
            LLMResponse(content="你当前待办里有买咖啡。"),
        ]
    )
    agent = MiniAgent(llm_client=llm)

    agent.run("prefix_s", "帮我记个买咖啡的待办")
    # Turn 1 iter 1 and iter 2 share the exact same prefix (system prompt + user message)
    assert llm.calls[0]["messages"][:2] == llm.calls[1]["messages"][:2]

    agent.run("prefix_s", "我有什么待办？")
    # Turn 2 recalls the updated Session Memory containing 买咖啡 right after system prompt
    turn2_msgs = llm.calls[2]["messages"]
    assert turn2_msgs[1]["role"] == "system"
    assert "[Session Memory | session_id=prefix_s]" in turn2_msgs[1]["content"]
    assert "买咖啡" in turn2_msgs[1]["content"]


def test_mid_turn_failure_rolls_back_state_and_compaction(tmp_path: Path) -> None:
    # Seed a persisted session with 2 turns and 1 existing todo
    mgr = SessionManager(storage_dir=tmp_path)
    llm_seed = ScriptedLLMClient(
        [
            _tool_resp("Add initial todo", "init_1", "todo", {"action": "add", "title": "保留待办"}),
            LLMResponse(content="初始回复一：" + "记录" * 50),
            LLMResponse(content="初始回复二：" + "详情" * 50),
        ]
    )
    config = AgentConfig(max_iterations=5, max_context_tokens=1440, keep_recent_turns=1)
    seed_agent = MiniAgent(
        llm_client=llm_seed,
        session_manager=mgr,
        config=config,
    )
    assert seed_agent.run("rb_s", "第一轮：" + "背景" * 40).status == "completed"
    assert seed_agent.run("rb_s", "第二轮：" + "补充" * 40).status == "completed"

    before_session = mgr.get_session("rb_s")
    before_turn_ids = [t.turn_id for t in before_session.turns]
    before_summary = before_session.summary
    before_todos = [t["title"] for t in before_session.state.get("todos", [])]
    assert before_todos == ["保留待办"]

    # Case 1: Turn triggers compaction AND adds a ghost todo, then fails on LLMError -> full rollback
    llm_fail_mid = ScriptedLLMClient(
        [
            _tool_resp("Mutate todo mid-turn", "ghost_1", "todo", {"action": "add", "title": "幽灵待办"}),
            LLMError("Upstream 502 Bad Gateway"),
        ]
    )
    fail_agent = MiniAgent(
        llm_client=llm_fail_mid,
        session_manager=mgr,
        config=config,
    )
    r_fail = fail_agent.run("rb_s", "第三轮会触发压缩并中途失败：" + "超长" * 40)
    assert r_fail.status == "error"
    assert r_fail.compacted is False
    assert len(llm_fail_mid.calls) == 2
    assert any(s.event_type == "compaction" for s in r_fail.trace.steps)

    after_session = mgr.get_session("rb_s")
    assert [t.turn_id for t in after_session.turns] == before_turn_ids
    assert after_session.summary == before_summary
    assert [t["title"] for t in after_session.state.get("todos", [])] == ["保留待办"]

    # Case 2: Turn adds a ghost todo then exhausts parse retries -> full rollback
    llm_parse_fail = ScriptedLLMClient(
        [
            _tool_resp("Mutate todo", "ghost_2", "todo", {"action": "add", "title": "幽灵待办2"}),
            LLMResponse(content="   "),
            LLMResponse(content="   "),
        ]
    )
    parse_fail_agent = MiniAgent(
        llm_client=llm_parse_fail,
        session_manager=mgr,
        config=AgentConfig(max_iterations=5, max_parse_retries=1, max_context_tokens=1440, keep_recent_turns=1),
    )
    r_pfail = parse_fail_agent.run("rb_s", "第四轮解析失败")
    assert r_pfail.status == "error"
    assert len(llm_parse_fail.calls) == 3
    assert [t["title"] for t in mgr.get_session("rb_s").state.get("todos", [])] == ["保留待办"]


def test_parse_error_retry_preserves_alternating_roles() -> None:
    llm = ScriptedLLMClient(
        [
            LLMResponse(content='{"thought": "oops", "tool_calls": [{"name": "weather"'),
            LLMResponse(content="已修复格式，这是最终答案。"),
        ]
    )
    agent = MiniAgent(llm_client=llm, config=AgentConfig(max_iterations=4, max_parse_retries=2))
    res = agent.run("alt_s", "测试格式自修复")
    assert res.status == "completed"

    retry_messages = llm.calls[1]["messages"]
    for i in range(1, len(retry_messages)):
        assert not (
            retry_messages[i - 1]["role"] == "user" and retry_messages[i]["role"] == "user"
        ), f"Found consecutive user messages at {i - 1} and {i}: {retry_messages}"


def test_normalized_session_id_matches_trace_and_unwritable_trace_log_safe(tmp_path: Path) -> None:
    # Passing an existing directory as log_path triggers OSError when opened for append
    unwritable_log_path = tmp_path / "dir_not_file"
    unwritable_log_path.mkdir()

    tracer = ExecutionTracer(log_path=unwritable_log_path)
    llm = ScriptedLLMClient(
        [
            _tool_resp("Check weather", "t1", "weather", {"city": "北京"}),
            LLMResponse(
                content="北京晴朗 18°C。",
                usage={"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
            ),
        ]
    )
    # Give first response token usage too
    llm._script[0].usage = {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100}  # type: ignore[union-attr]

    agent = MiniAgent(llm_client=llm, tracer=tracer)
    res = agent.run("  padded_win  ", "北京天气怎么样？")

    assert res.status == "completed"
    assert res.session_id == "padded_win"
    assert res.trace.session_id == "padded_win"
    assert len(tracer.get_session_traces("  padded_win  ")) == 1
    assert tracer.last_write_error is not None  # logged write failure without crashing turn
    assert res.trace.prompt_tokens == 200
    assert res.trace.completion_tokens == 50
    assert res.trace.total_tokens == 250

    formatted = tracer.format_trace(res.trace)
    assert "tokens=250(in=200,out=50)" in formatted
    assert "tools=['weather']" in formatted


def test_max_iterations_fallback_includes_tool_output_preview() -> None:
    llm = ScriptedLLMClient(
        [
            _tool_resp("Step 1", "c1", "calculator", {"expression": "21 * 2"}),
            _tool_resp("Step 2", "c2", "weather", {"city": "北京"}),
        ]
    )
    agent = MiniAgent(llm_client=llm, config=AgentConfig(max_iterations=2))
    res = agent.run("max_preview", "loop forever")
    assert res.status == "max_iterations"
    assert "max_iterations=2" in res.answer
    assert "42" in res.answer
    assert "Sunny" in res.answer


def test_explaining_an_action_does_not_mutate_todos() -> None:
    text = '下面是写法。\nAction: todo\nAction Input: {"action":"add","title":"示例"}'
    llm = ScriptedLLMClient([LLMResponse(content=text), LLMResponse(content="unexpected")])
    agent = MiniAgent(llm)
    result = agent.run("s", "只演示格式，不要添加待办")
    assert result.answer == text and result.iterations_used == 1
    assert not agent.session_manager.get_session("s").state
    assert not any(step.event_type == "tool_call" for step in result.trace.steps)


def test_unknown_weather_is_an_error_in_trace_history_and_observation() -> None:
    llm = ScriptedLLMClient([
        _tool_resp("check", "w", "weather", {"city": "成都"}),
        LLMResponse(content="暂时没有成都的数据。"),
    ])
    agent = MiniAgent(llm)
    result = agent.run("s", "成都天气")
    assert result.status == "completed"
    step = next(s for s in result.trace.steps if s.event_type == "tool_call")
    assert not step.success and "成都" in step.error
    observation = json.loads(llm.calls[1]["messages"][-1]["content"])
    assert observation["ok"] is False and observation["error"] == step.error
    saved = agent.session_manager.get_session("s").turns[0].tool_interactions[0]
    assert not saved.result.success and saved.result.error == step.error
    assert "[ERR]" in agent.tracer.format_trace(result.trace)


@pytest.mark.parametrize("limit", [1, 3])
def test_failed_session_replace_leaves_memory_and_disk_unchanged(tmp_path: Path, limit: int) -> None:
    mgr = SessionManager(tmp_path)
    session = mgr.create_session("s")
    session.add_turn("旧问题", "旧回答" * 900)
    mgr.save_session(session)
    before = session.to_dict()
    llm = ScriptedLLMClient([
        _tool_resp("add", "t", "todo", {"action": "add", "title": "带伞"}),
        LLMResponse(content="记好了"),
    ])
    agent = MiniAgent(llm, session_manager=mgr, config=AgentConfig(max_iterations=limit))
    with patch("mini_agent.session.os.replace", side_effect=OSError("disk full")):
        result = agent.run("s", "帮我记住带伞")
    assert result.status == result.trace.status == "error"
    assert result.trace.finished_at and not result.compacted
    assert any(s.event_type == "compaction" for s in result.trace.steps)
    assert any("disk full" in (s.error or "") for s in result.trace.steps)
    assert not any(s.event_type == "final_answer" for s in result.trace.steps)
    assert session.to_dict() == mgr.get_session("s").to_dict() == before
    assert SessionManager(tmp_path).get_session("s").to_dict() == before
    assert not list(tmp_path.glob(".tmp_session_*"))
    retry = MiniAgent(ScriptedLLMClient([LLMResponse(content="ok")]), session_manager=mgr)
    assert retry.run("s", "再试").status == "completed"
    assert session.turns[-1].turn_id == before["next_turn_id"]


def test_failed_initial_session_save_never_publishes_empty_session(tmp_path: Path) -> None:
    path = tmp_path / "file"
    path.write_text("occupied", encoding="utf-8")
    mgr = SessionManager(path)
    llm = ScriptedLLMClient([])
    result = MiniAgent(llm, session_manager=mgr).run("s", "你好")
    assert result.status == result.trace.status == "error"
    assert result.trace.finished_at and not mgr.has_session("s") and not llm.calls


@pytest.mark.parametrize("size", [3200, 2400])
def test_impossible_input_or_schema_budget_is_rejected_before_chat(size: int) -> None:
    llm = ScriptedLLMClient([LLMResponse(content="unexpected")])
    agent = MiniAgent(llm)
    result = agent.run("s", "字" * size)
    assert not llm.calls and result.iterations_used == 0
    assert result.status == result.trace.status == "error"
    assert "预算" in result.answer and not agent.session_manager.get_session("s").turns


def test_every_iteration_includes_schemas_and_reply_reserve_in_budget() -> None:
    script = []
    for i in range(5):
        script.append(LLMResponse(raw_tool_calls=[
            {"id": f"c{i}_{j}", "name": "search", "arguments": {"query": q, "top_k": 5}}
            for j, q in enumerate(("agent weather report python context", "Python ReAct weekly rain memory"))
        ]))
    llm = ScriptedLLMClient([*script, LLMResponse(content="汇总完毕")])
    agent = MiniAgent(llm)
    result = agent.run("s", "分批查询")
    assert result.status == "completed" and result.compacted and len(llm.calls) == 6
    for call in llm.calls:
        messages = call["messages"]
        schemas = estimate_tool_tokens(call["tools"])
        assert estimate_messages_tokens(messages) + schemas + agent.config.reserved_output_tokens <= 3000
        assert messages[1]["content"] == "分批查询"
        ids = [tc["id"] for m in messages for tc in m.get("tool_calls", [])]
        assert ids == [m["tool_call_id"] for m in messages if m["role"] == "tool"]
    assert llm.calls[-1]["messages"][-1]["tool_call_id"] == "c4_1"
    assert len(agent.session_manager.get_session("s").turns[0].tool_interactions) == 10


def test_budget_error_after_tool_rolls_back_pending_changes() -> None:
    llm = ScriptedLLMClient([
        _tool_resp("add", "t", "todo", {"action": "add", "title": "字" * 3500}),
        LLMResponse(content="unexpected"),
    ])
    agent = MiniAgent(llm)
    result = agent.run("s", "记个待办")
    assert len(llm.calls) == result.iterations_used == 1
    assert result.status == "error" and "预算" in result.answer
    assert not agent.session_manager.get_session("s").state


def test_parse_retry_cannot_spend_the_reserved_reply_budget() -> None:
    llm = ScriptedLLMClient([LLMResponse(content="Thought: " + "字" * 500), LLMResponse(content="unused")])
    agent = MiniAgent(llm, config=AgentConfig(max_context_tokens=1500, reserved_output_tokens=500))
    result = agent.run("s", "你好")
    assert result.status == "error" and "预算" in result.answer
    assert result.iterations_used == len(llm.calls) == 1
    assert not agent.session_manager.get_session("s").turns
