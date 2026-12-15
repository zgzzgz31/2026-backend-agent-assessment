"""Exercise --live with a real runtime and deterministic model responses."""

from __future__ import annotations

import io
import json
import os
import runpy
import sys
from unittest.mock import patch

import pytest

import demo
from mini_agent import AgentConfig, LLMResponse, MiniAgent, ScriptedLLMClient
from mini_agent.exceptions import LLMError


@pytest.mark.parametrize("case", [
    "success", "missing_search", "empty_search", "wrong_todo", "extra_tool", "lost_context",
])
def test_full_live_showcase(case, monkeypatch, capsys) -> None:
    def tool(name, **args):
        return LLMResponse(raw_tool_calls=[{"name": name, "arguments": args}])

    def commute_followup(messages, tools):
        # The model must receive the original durations in history, not in the follow-up.
        users = [m["content"] for m in messages if m["role"] == "user"]
        assert "35" in users[0] and "20" in users[0]
        assert "35" not in users[-1] and "20" not in users[-1]
        assert "云帆" not in str(messages)
        return tool("calculator", expression="(35+20)*2")

    def writing_followup(messages, tools):
        assert "云帆" in str(messages) and "带伞" not in str(messages)
        assert "云帆" not in messages[-1]["content"]
        return LLMResponse(content="信息缺失" if case == "lost_context" else "云帆本周完成登录改版，下周灰度发布。")

    script = [
        tool("weather", city="上海"),
        tool("todo", action="add", title="带伞出门"),
        LLMResponse(content="已记录。", reasoning_content="HIDDEN_REASONING"),
    ]
    if case != "missing_search":
        script.append(tool("search", query="xyzxyz" if case == "empty_search" else "周报 模板"))
    script.extend([
        tool("todo", action="add", title="周五交周报" if case != "wrong_todo" else "开会"),
        LLMResponse(content="云帆项目周报大纲"),
        commute_followup,
        LLMResponse(content="带伞出门，往返 110 分钟。"),
    ])
    if case == "extra_tool":
        script.append(tool("todo", action="list"))
    script.append(writing_followup)

    agent = MiniAgent(ScriptedLLMClient(script))
    config = AgentConfig(api_key="TEST_VALUE_NOT_FOR_DISPLAY")
    monkeypatch.setattr(demo, "build_agent_from_env", lambda: (agent, config))
    monkeypatch.setattr(sys, "argv", ["demo.py", "--live-full"])
    rc = demo.main()
    out, err = capsys.readouterr()
    assert config.api_key not in out + err and "HIDDEN_REASONING" not in out + err
    if case == "success":
        assert rc == 0 and "4/4 轮通过" in out
        assert all(name in out for name in ("weather", "todo", "search", "calculator"))
        assert len(agent.llm_client.calls) == 9
    else:
        assert rc == 1 and "FAIL" in err


@pytest.mark.parametrize("case", [
    "success", "model_error", "missing_weather", "no_report_todo",
    "same_todos", "wrong_calculation", "wrong_answer", "no_calculator",
    "wrong_window", "tool_error", "missing_key",
])
def test_live_demo_exit_status(case: str, monkeypatch, capsys) -> None:
    def tool(name, **args):
        return LLMResponse(raw_tool_calls=[{"name": name, "arguments": args}])

    script = []
    if case != "missing_weather":
        script.append(tool("weather", city="成都" if case == "tool_error" else "上海"))
    script.extend([
        tool("todo", action="add", title="带伞"),
        LLMResponse(content="上海小雨，已记带伞。"),
    ])
    if case != "no_report_todo":
        script.append(tool("todo", action="add", title="带伞" if case == "same_todos" else "交周报"))
    script.append(LLMResponse(content="周报大纲，待办已记录。"))
    if case != "no_calculator":
        script.append(tool("calculator", expression="55+54" if case == "wrong_calculation" else "(35+20)*2"))
    answer = {"wrong_window": "交周报，结果 110", "wrong_answer": "带伞，结果 1110"}
    script.append(LLMResponse(content=answer.get(case, "带伞，结果 110。")))
    if case == "model_error":
        script = [LLMError("offline")] * 3
    agent = MiniAgent(ScriptedLLMClient(script))
    config = AgentConfig(api_key=None if case == "missing_key" else "test")
    monkeypatch.setattr(demo, "build_agent_from_env", lambda: (agent, config))
    monkeypatch.setattr("sys.argv", ["demo.py", "--live"])
    rc = demo.main()
    output = capsys.readouterr()
    if case == "success":
        assert rc == 0 and "PASS" in output.out
    else:
        assert rc == 1 and "FAIL" in output.err


@pytest.mark.parametrize(("answer", "exit_code"), [("带伞，110。", 0), ("交周报，110。", 1)])
def test_live_entrypoint_with_mock_http(answer, exit_code, tmp_path, monkeypatch, capsys) -> None:
    """Run the script through its HTTP adapter, without a local .env or network."""
    def function_call(name, **args):
        return {"function": {"name": name, "arguments": json.dumps(args)}}

    responses = iter([
        {"tool_calls": [function_call("weather", city="上海")]},
        {"tool_calls": [function_call("todo", action="add", title="带伞")]},
        {"content": "已记录带伞。"},
        {"tool_calls": [function_call("todo", action="add", title="交周报")]},
        {"content": "已记录交周报。"},
        {"tool_calls": [function_call("todo", action="list"), function_call("calculator", expression="55*2")]},
        {"content": answer},
    ])

    def respond(request, timeout):
        payload = json.loads(request.data)
        assert payload["tool_choice"] == "auto" and len(payload["tools"]) == 4
        message = next(responses)
        if message.get("content") == answer:
            todo_list, calculation = payload["messages"][-2:]
            assert [t["title"] for t in json.loads(todo_list["content"])["todos"]] == ["带伞"]
            assert json.loads(calculation["content"])["result"] == 110
        return io.BytesIO(json.dumps({"choices": [{"message": message}]}).encode())

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["demo.py", "--live"])
    with patch.dict(os.environ, {"LLM_API_KEY": "test"}, clear=True):
        with patch("urllib.request.urlopen", side_effect=respond) as http:
            with pytest.raises(SystemExit) as result:
                runpy.run_path(demo.__file__, run_name="__main__")
    assert http.call_count == 7 and result.value.code == exit_code
    output = capsys.readouterr()
    assert ("PASS" in output.out) if exit_code == 0 else ("FAIL" in output.err)
