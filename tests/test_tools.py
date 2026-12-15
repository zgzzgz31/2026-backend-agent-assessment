"""Unit tests for ToolRegistry, JSON Schema validation, and all 4 built-in tools."""

from __future__ import annotations

import json
import pytest

from mini_agent.exceptions import ToolExecutionError
from mini_agent.tools import (
    CalculatorTool,
    SearchTool,
    TodoTool,
    ToolContext,
    ToolRegistry,
    WeatherTool,
    create_default_registry,
)
from mini_agent.types import ToolCall


def test_default_registry_contains_four_tools_with_valid_openai_schemas() -> None:
    registry = create_default_registry()
    names = [t.name for t in registry.list_tools()]
    assert names == ["calculator", "search", "todo", "weather"]

    schemas = registry.get_openai_schemas()
    assert len(schemas) == 4
    for schema in schemas:
        assert schema["type"] == "function"
        fn = schema["function"]
        assert fn["name"]
        assert fn["description"]
        assert fn["parameters"]["type"] == "object"


def test_registry_rejects_duplicate_unless_overwrite() -> None:
    reg = ToolRegistry()
    reg.register(CalculatorTool())
    with pytest.raises(ValueError, match="already registered"):
        reg.register(CalculatorTool())
    reg.register(CalculatorTool(), overwrite=True)
    assert reg.has("calculator")


def test_registry_handles_unknown_tool_and_validation_errors_gracefully() -> None:
    reg = create_default_registry()
    ctx = ToolContext(session_id="s1")

    # Unknown tool
    r_unknown = reg.execute(ToolCall(id="1", name="nonexistent", arguments={}), ctx)
    assert not r_unknown.success
    assert "Unknown tool" in (r_unknown.error or "")

    # Missing required arg
    r_missing = reg.execute(ToolCall(id="2", name="calculator", arguments={}), ctx)
    assert not r_missing.success
    assert "missing required argument" in (r_missing.error or "")

    # Wrong type (bool must NOT pass as integer)
    r_bool_int = reg.execute(
        ToolCall(id="3", name="search", arguments={"query": "agent", "top_k": True}), ctx
    )
    assert not r_bool_int.success
    assert "expected type 'integer'" in (r_bool_int.error or "")

    # Enum violation
    r_enum = reg.execute(ToolCall(id="4", name="todo", arguments={"action": "purge"}), ctx)
    assert not r_enum.success
    assert "must be one of" in (r_enum.error or "")

    # Unexpected extra key
    r_extra = reg.execute(
        ToolCall(id="5", name="weather", arguments={"city": "北京", "hack": 1}), ctx
    )
    assert not r_extra.success
    assert "unexpected argument" in (r_extra.error or "")


def test_calculator_valid_expressions_and_security_guards() -> None:
    reg = ToolRegistry()
    reg.register(CalculatorTool())
    ctx = ToolContext(session_id="s1")

    res = reg.execute(ToolCall(id="1", name="calculator", arguments={"expression": "(12 + 8) * 3.5 / 2"}), ctx)
    assert res.success
    assert json.loads(res.output)["result"] == 35

    res_fn = reg.execute(ToolCall(id="2", name="calculator", arguments={"expression": "round(sqrt(2), 4)"}), ctx)
    assert res_fn.success
    assert json.loads(res_fn.output)["result"] == 1.4142

    # Security: reject code injection, attribute access, division by zero, huge exponent
    malicious_exprs = [
        "__import__('os').system('echo pwned')",
        "(1).__class__.__base__",
        "1 / 0",
        "2 ** 50000",
        "open('secret.txt')",
    ]
    for idx, expr in enumerate(malicious_exprs):
        bad = reg.execute(ToolCall(id=f"bad_{idx}", name="calculator", arguments={"expression": expr}), ctx)
        assert not bad.success, f"Expression should have been rejected: {expr}"


def test_search_tool_local_and_custom_mock() -> None:
    ctx = ToolContext(session_id="s1")
    tool = SearchTool()

    res_cn = json.loads(tool.execute({"query": "周报 模板", "top_k": 2}, ctx))
    assert res_cn["ok"] is True
    assert res_cn["count"] >= 1
    assert "Weekly" in res_cn["results"][0]["title"]

    custom = SearchTool(search_fn=lambda q, k: [{"title": f"Mock:{q}", "snippet": f"top={k}"}])
    res_mock = json.loads(custom.execute({"query": "custom", "top_k": 2}, ctx))
    assert res_mock["results"] == [{"title": "Mock:custom", "snippet": "top=2"}]


def test_weather_tool_aliases_and_unknown_city() -> None:
    ctx = ToolContext(session_id="s1")
    tool = WeatherTool()

    sh = json.loads(tool.execute({"city": "上海"}, ctx))
    assert sh["ok"] is True
    assert "Rain" in sh["condition"]

    bj = json.loads(tool.execute({"city": "Beijing"}, ctx))
    assert bj["ok"] is True
    assert bj["condition"] == "Sunny"

    with pytest.raises(ToolExecutionError, match="Atlantis"):
        tool.execute({"city": "Atlantis"}, ctx)
    unknown = create_default_registry().execute(ToolCall("w", "weather", {"city": "Atlantis"}), ctx)
    assert not unknown.success and json.loads(unknown.output)["ok"] is False


def test_todo_tool_crud_and_strict_session_isolation() -> None:
    reg = ToolRegistry()
    reg.register(TodoTool())

    ctx_win1 = ToolContext(session_id="window_1", session_state={})
    ctx_win2 = ToolContext(session_id="window_2", session_state={})

    # Add different todos into two isolated sessions
    r1 = reg.execute(
        ToolCall(id="1", name="todo", arguments={"action": "add", "title": "带雨伞", "priority": "high"}),
        ctx_win1,
    )
    assert r1.success
    r2 = reg.execute(
        ToolCall(id="2", name="todo", arguments={"action": "add", "title": "提交周报"}),
        ctx_win2,
    )
    assert r2.success

    list1 = json.loads(reg.execute(ToolCall(id="3", name="todo", arguments={"action": "list"}), ctx_win1).output)
    list2 = json.loads(reg.execute(ToolCall(id="4", name="todo", arguments={"action": "list"}), ctx_win2).output)

    assert [t["title"] for t in list1["todos"]] == ["带雨伞"]
    assert [t["title"] for t in list2["todos"]] == ["提交周报"]

    # Complete in window_1 does not affect window_2
    comp = reg.execute(ToolCall(id="5", name="todo", arguments={"action": "complete", "todo_id": 1}), ctx_win1)
    assert comp.success
    assert ctx_win1.session_state["todos"][0]["done"] is True
    assert ctx_win2.session_state["todos"][0]["done"] is False

    # Delete in window_2
    deleted = reg.execute(ToolCall(id="6", name="todo", arguments={"action": "delete", "todo_id": 1}), ctx_win2)
    assert deleted.success
    assert ctx_win2.session_state["todos"] == []
    assert len(ctx_win1.session_state["todos"]) == 1


def test_explicit_none_optional_arguments_handled_safely() -> None:
    reg = create_default_registry()
    ctx = ToolContext(session_id="s_none", session_state={})

    # Via ToolRegistry: optional None args fall back to defaults without TypeError or storing None
    r_search = reg.execute(
        ToolCall(id="n1", name="search", arguments={"query": "agent", "top_k": None}), ctx
    )
    assert r_search.success
    assert json.loads(r_search.output)["ok"] is True

    r_todo = reg.execute(
        ToolCall(
            id="n2",
            name="todo",
            arguments={"action": "add", "title": "Clean test", "priority": None, "todo_id": None},
        ),
        ctx,
    )
    assert r_todo.success
    added = json.loads(r_todo.output)["added"]
    assert added["priority"] == "medium"

    # Direct execute() calls also handle explicit None safely
    direct_search = json.loads(SearchTool().execute({"query": "agent", "top_k": None}, ctx))
    assert direct_search["ok"] is True
    direct_todo = json.loads(
        TodoTool().execute({"action": "add", "title": "Direct", "priority": None}, ctx)
    )
    assert direct_todo["added"]["priority"] == "medium"

    # Required argument with explicit None is still rejected cleanly
    r_req_none = reg.execute(
        ToolCall(id="n3", name="calculator", arguments={"expression": None}), ctx
    )
    assert not r_req_none.success
    assert "missing required argument" in (r_req_none.error or "")


def test_calculator_math_and_dos_edge_cases() -> None:
    reg = ToolRegistry()
    reg.register(CalculatorTool())
    ctx = ToolContext(session_id="s_calc")

    # Complex result, float overflow, int-to-float overflow, and huge-int / 4300-digit DoS
    dangerous_exprs = [
        "(-2) ** 0.5",
        "10.0 ** 500",
        "10 ** 400 / 1.0",
        "pow(1000000, 1000)",
        "(10 ** 1000) ** 1000",
        "10 ** 1000 * 10 ** 1000 * 10 ** 1000 * 10 ** 1000 * 10 ** 1000",
    ]
    for idx, expr in enumerate(dangerous_exprs):
        res = reg.execute(
            ToolCall(id=f"dos_{idx}", name="calculator", arguments={"expression": expr}), ctx
        )
        assert not res.success, f"Expected failure for dangerous expression: {expr}"
        payload = json.loads(res.output)
        assert payload["ok"] is False
        assert payload["error_type"] == "ToolExecutionError"

    # Legitimate pow() within safe bounds still works
    ok_pow = reg.execute(ToolCall(id="ok_pow", name="calculator", arguments={"expression": "pow(2, 10)"}), ctx)
    assert ok_pow.success
    assert json.loads(ok_pow.output)["result"] == 1024

    # Tiny scientific-notation floats retain magnitude instead of rounding to 0.0
    tiny = reg.execute(ToolCall(id="tiny", name="calculator", arguments={"expression": "1e-12"}), ctx)
    assert tiny.success
    assert json.loads(tiny.output)["result"] == 1e-12

    # Standard float noise like 0.1 + 0.2 still cleans up nicely
    fp = reg.execute(ToolCall(id="fp", name="calculator", arguments={"expression": "0.1 + 0.2"}), ctx)
    assert fp.success
    assert json.loads(fp.output)["result"] == 0.3


def test_nullable_required_schema_field_validated_cleanly() -> None:
    from mini_agent.tools.base import normalize_arguments, validate_arguments

    schema = {
        "type": "object",
        "properties": {"note": {"type": ["string", "null"]}},
        "required": ["note"],
        "additionalProperties": False,
    }
    validate_arguments("custom_nullable", schema, {"note": None})
    assert normalize_arguments(schema, {"note": None}) == {"note": None}


def test_todo_prepopulated_ids_never_collide() -> None:
    ctx = ToolContext(
        session_id="s_prepop",
        session_state={"todos": [{"id": 5, "title": "Existing item", "priority": "low", "done": False}]},
    )
    tool = TodoTool()
    res = json.loads(tool.execute({"action": "add", "title": "New item"}, ctx))
    assert res["added"]["id"] == 6
    assert ctx.session_state["next_todo_id"] == 7
