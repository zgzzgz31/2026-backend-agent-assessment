"""Robust LLM output parser extracting thought, tool calls, or final answer."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from .exceptions import OutputParseError
from .types import LLMResponse, ParsedLLMOutput, ToolCall

_THOUGHT_TAG_RE = re.compile(
    r"<(thought|think)>(.*?)</\1>", re.DOTALL | re.IGNORECASE
)
_OPEN_THOUGHT_TAG_RE = re.compile(r"<(?:thought|think)>", re.IGNORECASE)
_CLOSE_THOUGHT_TAG_RE = re.compile(r"</(?:thought|think)>", re.IGNORECASE)
_FENCED_JSON_FULL_RE = re.compile(
    r"^```(?:json)?\s*(\{(?:(?!```).)*\})\s*```$", re.DOTALL | re.IGNORECASE
)
_FENCED_JSON_START_RE = re.compile(r"^```(?:json)?\s*\{", re.DOTALL | re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"^```(?:[A-Za-z0-9_\-]+)?\s*(.*?)\s*```$", re.DOTALL)
_REACT_ACTION_RE = re.compile(
    r"Action\s*:\s*([A-Za-z0-9_\-]+)\s*\n\s*Action\s+Input\s*:\s*(.+)",
    re.DOTALL | re.IGNORECASE,
)
_REACT_ACTION_ONLY_RE = re.compile(r"Action\s*:", re.IGNORECASE)
_REACT_THOUGHT_RE = re.compile(
    r"Thought\s*:(.*?)(?=\n\s*(?:Action|Final\s+Answer)\s*:|$)",
    re.DOTALL | re.IGNORECASE,
)
_REACT_FINAL_RE = re.compile(r"Final\s+Answer\s*:(.*)", re.DOTALL | re.IGNORECASE)
_JSON_PROTOCOL_MARKERS = ('"thought"', '"tool_calls"', '"action"', '"action_input"', '"final_answer"')


class OutputParser:
    """Parses LLMResponse into a structured ParsedLLMOutput.

    Parsing priority:
    1. Extract thought from `reasoning_content` and/or `<thought>` / `<think>` XML tags.
    2. Parse native OpenAI-style `raw_tool_calls` if present.
    3. Fallback to structured JSON protocol (`tool_calls`, `action`+`action_input`, `final_answer`).
    4. Fallback to ReAct text format (`Thought:` / `Action:` / `Action Input:` / `Final Answer:`).
    5. Otherwise treat non-empty cleaned content as a direct `final_answer`.
    """

    def parse(self, response: LLMResponse) -> ParsedLLMOutput:
        thought_parts: list[str] = []
        if response.reasoning_content and response.reasoning_content.strip():
            thought_parts.append(response.reasoning_content.strip())

        raw_content = response.content or ""
        cleaned_content, tag_thoughts = self._extract_thought_tags(raw_content)
        thought_parts.extend(tag_thoughts)

        # Path A: Native structured tool calls from Chat Completions API
        if response.raw_tool_calls:
            tool_calls = self._parse_native_tool_calls(response.raw_tool_calls)
            # If the model put brief reasoning text alongside native tool_calls, capture as thought
            if cleaned_content and not thought_parts:
                thought_parts.append(cleaned_content)
            return ParsedLLMOutput(
                thought="\n".join(thought_parts) if thought_parts else None,
                tool_calls=tool_calls,
                final_answer=None,
            )

        if not cleaned_content:
            raise OutputParseError(
                "LLM returned empty content with no tool_calls; expected either a tool call or final answer."
            )

        # Path B: Structured JSON payload in content (raw JSON or ```json fenced)
        json_result = self._try_parse_json_protocol(cleaned_content, thought_parts)
        if json_result is not None:
            return json_result

        # Path C: ReAct text protocol
        react_result = self._try_parse_react(cleaned_content, thought_parts)
        if react_result is not None:
            return react_result

        # Path D: Plain text direct answer
        return ParsedLLMOutput(
            thought="\n".join(thought_parts) if thought_parts else None,
            tool_calls=[],
            final_answer=cleaned_content,
        )

    def _new_call_id(self, prefix: str = "call") -> str:
        return f"{prefix}_{uuid.uuid4().hex[:8]}"

    def _extract_thought_tags(self, content: str) -> tuple[str, list[str]]:
        thoughts: list[str] = []

        def _collect(match: re.Match[str]) -> str:
            inner = match.group(2).strip()
            if inner:
                thoughts.append(inner)
            return ""

        remaining = _THOUGHT_TAG_RE.sub(_collect, content).strip()

        # Handle prefilled closing </think> or </thought> without opening tag
        while True:
            close_match = _CLOSE_THOUGHT_TAG_RE.search(remaining)
            if close_match is None:
                break
            open_before = _OPEN_THOUGHT_TAG_RE.search(remaining, 0, close_match.start())
            if open_before is not None:
                break
            prefilled_thought = remaining[: close_match.start()].strip()
            if prefilled_thought:
                thoughts.append(prefilled_thought)
            remaining = remaining[close_match.end() :].strip()

        # Reject unclosed <think>/<thought> tags so raw chain-of-thought never leaks to users
        if _OPEN_THOUGHT_TAG_RE.search(remaining):
            raise OutputParseError("Detected unclosed <think>/<thought> tag in LLM output.")

        return remaining, thoughts

    def _parse_native_tool_calls(self, raw_tool_calls: list[dict[str, Any]]) -> list[ToolCall]:
        parsed: list[ToolCall] = []
        for idx, item in enumerate(raw_tool_calls):
            if not isinstance(item, dict):
                raise OutputParseError(f"Tool call entry #{idx} must be an object, got {type(item).__name__}")

            raw_id = item.get("id")
            call_id = str(raw_id).strip() if isinstance(raw_id, str) and raw_id.strip() else self._new_call_id("call")
            func = item.get("function")
            if isinstance(func, dict):
                name = func.get("name")
                raw_args = func.get("arguments", "{}")
            else:
                name = item.get("name")
                raw_args = item.get("arguments", "{}")

            if not isinstance(name, str) or not name.strip():
                raise OutputParseError(f"Tool call #{idx} is missing a valid tool name.")

            args = self._parse_arguments(raw_args, name)
            parsed.append(ToolCall(id=call_id, name=name.strip(), arguments=args))
        return parsed

    def _parse_arguments(self, raw_args: Any, tool_name: str) -> dict[str, Any]:
        if raw_args is None or raw_args == "":
            return {}
        if isinstance(raw_args, dict):
            return raw_args
        if isinstance(raw_args, str):
            try:
                loaded = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                raise OutputParseError(
                    f"Malformed JSON arguments for tool '{tool_name}': {exc}"
                ) from exc
            if not isinstance(loaded, dict):
                raise OutputParseError(
                    f"Tool '{tool_name}' arguments must decode to a JSON object, got {type(loaded).__name__}."
                )
            return loaded
        raise OutputParseError(
            f"Unsupported arguments type for tool '{tool_name}': {type(raw_args).__name__}."
        )

    def _try_parse_json_protocol(
        self, content: str, existing_thoughts: list[str]
    ) -> ParsedLLMOutput | None:
        candidate_str: str | None = None
        is_fenced = False
        fenced = _FENCED_JSON_FULL_RE.fullmatch(content)
        if fenced:
            candidate_str = fenced.group(1).strip()
            is_fenced = True
        elif (
            _FENCED_JSON_START_RE.match(content)
            and any(marker in content for marker in _JSON_PROTOCOL_MARKERS)
            and (
                content.count("```") == 1
                or (content.count("```") == 2 and content.endswith("```"))
            )
        ):
            # Looks like truncated/malformed fenced JSON protocol output -> fail fast for self-repair
            raise OutputParseError("Detected malformed or truncated fenced JSON output from LLM.")
        elif content.startswith("{") and content.endswith("}"):
            candidate_str = content
        elif content.startswith("{") and any(
            marker in content for marker in _JSON_PROTOCOL_MARKERS
        ):
            # Looks like truncated/malformed JSON protocol output -> fail fast for self-repair
            raise OutputParseError("Detected malformed or truncated JSON output from LLM.")

        if candidate_str is None:
            return None

        try:
            data = json.loads(candidate_str)
        except json.JSONDecodeError as exc:
            if not is_fenced:
                try:
                    _, end_idx = json.JSONDecoder().raw_decode(candidate_str)
                    if end_idx < len(candidate_str):
                        return None
                except json.JSONDecodeError:
                    pass
            if any(marker in candidate_str for marker in _JSON_PROTOCOL_MARKERS):
                raise OutputParseError(f"Failed to parse JSON protocol block: {exc}") from exc
            return None

        if not isinstance(data, dict):
            return None

        thoughts = list(existing_thoughts)
        if isinstance(data.get("thought"), str) and data["thought"].strip():
            thoughts.append(data["thought"].strip())
        thought = "\n".join(thoughts) if thoughts else None

        if "tool_calls" in data:
            raw_calls = data["tool_calls"]
            if not isinstance(raw_calls, list) or not raw_calls:
                raise OutputParseError("JSON 'tool_calls' field must be a non-empty list.")
            calls = self._parse_native_tool_calls(raw_calls)
            return ParsedLLMOutput(thought=thought, tool_calls=calls, final_answer=None)

        if "action" in data and "action_input" in data:
            action_name = data.get("action")
            if not isinstance(action_name, str) or not action_name.strip():
                raise OutputParseError("JSON 'action' field must be a non-empty string.")
            args = self._parse_arguments(data.get("action_input"), action_name)
            return ParsedLLMOutput(
                thought=thought,
                tool_calls=[
                    ToolCall(
                        id=self._new_call_id("call_json"),
                        name=action_name.strip(),
                        arguments=args,
                    )
                ],
                final_answer=None,
            )

        if "final_answer" in data:
            raw_final = data["final_answer"]
            if raw_final is None or not isinstance(raw_final, str):
                raise OutputParseError("JSON 'final_answer' field must be a non-empty string.")
            answer = raw_final.strip()
            if not answer:
                raise OutputParseError("JSON 'final_answer' field cannot be empty.")
            return ParsedLLMOutput(thought=thought, tool_calls=[], final_answer=answer)

        if "thought" in data:
            raise OutputParseError("JSON thought requires a tool call or final_answer.")
        return None

    def _try_parse_react(
        self, content: str, existing_thoughts: list[str]
    ) -> ParsedLLMOutput | None:
        thoughts = list(existing_thoughts)
        # Only an entire protocol response can request an action. Text inside an
        # explanation or a Final Answer is user-facing, even if it looks like ReAct.
        thought_match = _REACT_THOUGHT_RE.match(content)
        if thought_match:
            if thought_match.group(1).strip():
                thoughts.append(thought_match.group(1).strip())
            content = content[thought_match.end():].strip()
        thought = "\n".join(thoughts) if thoughts else None

        action_match = _REACT_ACTION_RE.fullmatch(content)
        if action_match:
            tool_name = action_match.group(1).strip()
            raw_input = action_match.group(2).strip()
            # Stop at a trailing Observation: line if the model hallucinated one
            obs_split = re.split(r"\n\s*Observation\s*:", raw_input, maxsplit=1, flags=re.IGNORECASE)
            raw_input = obs_split[0].strip()
            fence_match = _FENCED_BLOCK_RE.fullmatch(raw_input)
            if fence_match:
                raw_input = fence_match.group(1).strip()
            args = self._parse_arguments(raw_input, tool_name)
            return ParsedLLMOutput(
                thought=thought,
                tool_calls=[
                    ToolCall(
                        id=self._new_call_id("call_react"),
                        name=tool_name,
                        arguments=args,
                    )
                ],
                final_answer=None,
            )

        if _REACT_ACTION_ONLY_RE.match(content):
            raise OutputParseError("ReAct output requires a valid Action and Action Input.")

        final_match = _REACT_FINAL_RE.fullmatch(content)
        if final_match:
            answer = final_match.group(1).strip()
            if not answer:
                raise OutputParseError("ReAct 'Final Answer:' cannot be empty.")
            return ParsedLLMOutput(thought=thought, tool_calls=[], final_answer=answer)

        if thought_match:
            raise OutputParseError("ReAct Thought requires an Action or Final Answer.")
        return None
