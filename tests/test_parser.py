"""Unit tests for OutputParser covering native tool_calls, JSON fallback, ReAct, and errors."""

from __future__ import annotations

import json
import pytest

from mini_agent.exceptions import OutputParseError
from mini_agent.parser import OutputParser
from mini_agent.types import LLMResponse


@pytest.mark.parametrize("prefix", ["下面是一个示例。\n", "Final Answer: 示例\n", "Thought: done\nFinal Answer: 示例\n"])
def test_react_example_inside_an_answer_is_text(prefix: str) -> None:
    example = 'Action: todo\nAction Input: {"action":"add","title":"示例"}'
    parsed = OutputParser().parse(LLMResponse(content=prefix + example))
    assert not parsed.is_tool_call
    assert parsed.final_answer == prefix.split("Final Answer: ")[-1] + example


@pytest.mark.parametrize("content", ["Thought: still working", "Thought:", '{"thought":"draft"}'])
def test_thought_alone_is_incomplete(content: str) -> None:
    with pytest.raises(OutputParseError):
        OutputParser().parse(LLMResponse(content=content))


def test_parse_native_tool_call_with_reasoning_content() -> None:
    parser = OutputParser()
    resp = LLMResponse(
        content=None,
        reasoning_content="Need to compute 6 * 7 via calculator.",
        raw_tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "calculator", "arguments": '{"expression": "6 * 7"}'},
            }
        ],
    )
    parsed = parser.parse(resp)
    assert parsed.is_tool_call
    assert parsed.thought == "Need to compute 6 * 7 via calculator."
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].id == "call_1"
    assert parsed.tool_calls[0].name == "calculator"
    assert parsed.tool_calls[0].arguments == {"expression": "6 * 7"}
    assert parsed.final_answer is None


def test_parse_native_parallel_tool_calls_with_thought_tag() -> None:
    parser = OutputParser()
    resp = LLMResponse(
        content="<thought>Check weather and list todos together.</thought>",
        raw_tool_calls=[
            {"id": "c1", "function": {"name": "weather", "arguments": '{"city": "北京"}'}},
            {"id": "c2", "function": {"name": "todo", "arguments": '{"action": "list"}'}},
        ],
    )
    parsed = parser.parse(resp)
    assert parsed.thought == "Check weather and list todos together."
    assert [tc.name for tc in parsed.tool_calls] == ["weather", "todo"]
    assert parsed.tool_calls[0].arguments == {"city": "北京"}


def test_parse_native_tool_call_malformed_json_raises() -> None:
    parser = OutputParser()
    resp = LLMResponse(
        raw_tool_calls=[
            {"id": "c1", "function": {"name": "calculator", "arguments": "{bad json"}}
        ]
    )
    with pytest.raises(OutputParseError, match="Malformed JSON"):
        parser.parse(resp)


def test_parse_native_tool_call_non_object_arguments_raises() -> None:
    parser = OutputParser()
    resp = LLMResponse(
        raw_tool_calls=[
            {"id": "c1", "function": {"name": "calculator", "arguments": "[1, 2, 3]"}}
        ]
    )
    with pytest.raises(OutputParseError, match="JSON object"):
        parser.parse(resp)


def test_parse_fenced_json_action_protocol() -> None:
    parser = OutputParser()
    payload = json.dumps(
        {
            "thought": "Search for ReAct pattern.",
            "action": "search",
            "action_input": {"query": "ReAct"},
        }
    )
    resp = LLMResponse(content=f"```json\n{payload}\n```")
    parsed = parser.parse(resp)
    assert parsed.is_tool_call
    assert parsed.thought == "Search for ReAct pattern."
    assert parsed.tool_calls[0].name == "search"
    assert parsed.tool_calls[0].arguments == {"query": "ReAct"}


def test_parse_json_final_answer_protocol() -> None:
    parser = OutputParser()
    resp = LLMResponse(
        content='{"thought": "Already have the answer.", "final_answer": "42"}'
    )
    parsed = parser.parse(resp)
    assert not parsed.is_tool_call
    assert parsed.thought == "Already have the answer."
    assert parsed.final_answer == "42"


def test_parse_truncated_json_protocol_raises_instead_of_leaking() -> None:
    parser = OutputParser()
    resp = LLMResponse(content='{"thought": "calling tool", "tool_calls": [{"name": "weather"')
    with pytest.raises(OutputParseError):
        parser.parse(resp)


def test_parse_react_action_and_strip_hallucinated_observation() -> None:
    parser = OutputParser()
    resp = LLMResponse(
        content=(
            "Thought: I should check Shanghai weather first.\n"
            "Action: weather\n"
            'Action Input: {"city": "Shanghai"}\n'
            "Observation: hallucinated text that must be ignored"
        )
    )
    parsed = parser.parse(resp)
    assert parsed.is_tool_call
    assert parsed.thought == "I should check Shanghai weather first."
    assert parsed.tool_calls[0].name == "weather"
    assert parsed.tool_calls[0].arguments == {"city": "Shanghai"}


def test_parse_react_final_answer() -> None:
    parser = OutputParser()
    resp = LLMResponse(
        content="Thought: All facts verified.\nFinal Answer: Remember to bring an umbrella."
    )
    parsed = parser.parse(resp)
    assert not parsed.is_tool_call
    assert parsed.thought == "All facts verified."
    assert parsed.final_answer == "Remember to bring an umbrella."


def test_parse_plain_text_with_think_tags() -> None:
    parser = OutputParser()
    resp = LLMResponse(content="<think>Simple greeting.</think>你好！有什么我可以帮你的？")
    parsed = parser.parse(resp)
    assert not parsed.is_tool_call
    assert parsed.thought == "Simple greeting."
    assert parsed.final_answer == "你好！有什么我可以帮你的？"


def test_parse_empty_response_raises() -> None:
    parser = OutputParser()
    with pytest.raises(OutputParseError):
        parser.parse(LLMResponse(content="   "))


def test_prose_with_fenced_json_example_not_hijacked_as_tool_call() -> None:
    parser = OutputParser()
    content = (
        "Here is an example JSON payload:\n"
        "```json\n"
        '{"action": "search", "action_input": {"query": "example"}}\n'
        "```\n"
        "Use it as a reference."
    )
    parsed = parser.parse(LLMResponse(content=content))
    assert not parsed.is_tool_call
    assert parsed.final_answer == content


def test_raw_json_with_action_without_action_input_not_hijacked() -> None:
    parser = OutputParser()
    raw = '{"action": "restart", "status": "ok"}'
    parsed = parser.parse(LLMResponse(content=raw))
    assert not parsed.is_tool_call
    assert parsed.final_answer == raw


def test_truncated_fenced_json_raises_output_parse_error() -> None:
    parser = OutputParser()
    resp = LLMResponse(content='```json\n{"tool_calls": [{"name": "weather"')
    with pytest.raises(OutputParseError, match="truncated fenced JSON"):
        parser.parse(resp)


def test_prefilled_closing_think_tag_and_unclosed_think_tag() -> None:
    parser = OutputParser()
    # Prefilled opening tag (common with reasoning models) -> text before </think> is thought
    parsed = parser.parse(LLMResponse(content="step-by-step reasoning</think>Final concise answer."))
    assert not parsed.is_tool_call
    assert parsed.thought == "step-by-step reasoning"
    assert parsed.final_answer == "Final concise answer."

    # Unclosed <think> tag must NOT leak raw chain-of-thought as final_answer
    with pytest.raises(OutputParseError, match="unclosed"):
        parser.parse(LLMResponse(content="<think>internal reasoning cut off before closing"))


def test_react_missing_action_input_and_fenced_action_input() -> None:
    parser = OutputParser()
    # Action without Action Input must raise OutputParseError
    with pytest.raises(OutputParseError, match="Action Input"):
        parser.parse(LLMResponse(content="Thought: I need weather.\nAction: weather"))

    # ReAct Action Input wrapped in markdown code fences parses cleanly
    fenced_react = (
        "Thought: Check Beijing weather.\n"
        "Action: weather\n"
        "Action Input: ```json\n"
        '{"city": "北京"}\n'
        "```"
    )
    parsed = parser.parse(LLMResponse(content=fenced_react))
    assert parsed.is_tool_call
    assert parsed.tool_calls[0].name == "weather"
    assert parsed.tool_calls[0].arguments == {"city": "北京"}


def test_json_final_answer_null_rejected() -> None:
    parser = OutputParser()
    with pytest.raises(OutputParseError, match="final_answer"):
        parser.parse(LLMResponse(content='{"final_answer": null}'))


def test_unique_generated_tool_call_ids_across_parses() -> None:
    parser = OutputParser()
    j1 = parser.parse(LLMResponse(content='{"action": "weather", "action_input": {"city": "上海"}}'))
    j2 = parser.parse(LLMResponse(content='{"action": "weather", "action_input": {"city": "北京"}}'))
    assert j1.tool_calls[0].id != j2.tool_calls[0].id

    r1 = parser.parse(LLMResponse(content='Action: weather\nAction Input: {"city": "上海"}'))
    r2 = parser.parse(LLMResponse(content='Action: weather\nAction Input: {"city": "北京"}'))
    assert r1.tool_calls[0].id != r2.tool_calls[0].id

    n1 = parser.parse(LLMResponse(raw_tool_calls=[{"function": {"name": "weather", "arguments": '{"city": "上海"}'}}]))
    n2 = parser.parse(LLMResponse(raw_tool_calls=[{"function": {"name": "weather", "arguments": '{"city": "北京"}'}}]))
    assert n1.tool_calls[0].id != n2.tool_calls[0].id


def test_react_empty_final_answer_raises_and_prose_action_line_not_hijacked() -> None:
    parser = OutputParser()
    # Empty ReAct Final Answer must raise OutputParseError instead of leaking Thought:
    with pytest.raises(OutputParseError, match="Final Answer"):
        parser.parse(LLMResponse(content="Thought: secret internal reasoning\nFinal Answer:   "))

    # Standalone Action: without Action Input still raises
    with pytest.raises(OutputParseError, match="Action Input"):
        parser.parse(LLMResponse(content="Action: weather"))

    # Plain prose containing a mid-document "Action:" field is NOT rejected as malformed ReAct
    prose = "Weekly Summary:\nStatus: Green\nAction: Review\nOwner: Alice"
    parsed = parser.parse(LLMResponse(content=prose))
    assert not parsed.is_tool_call
    assert parsed.final_answer == prose


def test_multiple_fenced_blocks_and_leading_closed_fence_with_prose_not_rejected() -> None:
    parser = OutputParser()
    two_fences = (
        "```json\n"
        '{"a": 1}\n'
        "```\n"
        "Explanation text here.\n"
        "```json\n"
        '{"action": "weather", "action_input": {"city": "上海"}}\n'
        "```"
    )
    p1 = parser.parse(LLMResponse(content=two_fences))
    assert not p1.is_tool_call
    assert p1.final_answer == two_fences

    leading_fence = (
        "```json\n"
        '{"action": "search", "action_input": {"query": "example"}}\n'
        "```\n"
        "Above is an example of the JSON format."
    )
    p2 = parser.parse(LLMResponse(content=leading_fence))
    assert not p2.is_tool_call
    assert p2.final_answer == leading_fence

    two_raw = '{"a": 1}\nSome text\n{"action": "weather", "action_input": {"city": "北京"}}'
    p3 = parser.parse(LLMResponse(content=two_raw))
    assert not p3.is_tool_call
    assert p3.final_answer == two_raw

    # Closed single fenced block with malformed protocol JSON still raises OutputParseError
    with pytest.raises(OutputParseError, match="truncated fenced JSON"):
        parser.parse(LLMResponse(content='```json\n{"tool_calls": [{"name": "weather"\n```'))
