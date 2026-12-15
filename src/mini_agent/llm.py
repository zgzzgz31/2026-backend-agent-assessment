"""LLM client abstraction, stdlib OpenAI-compatible HTTP client, and scripted test client."""

from __future__ import annotations

import copy
import http.client
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from .exceptions import ConfigurationError, LLMError
from .types import LLMResponse

_RETRYABLE_HTTP_CODES = frozenset({429, 502, 503, 504})


class LLMClient(ABC):
    """Abstract interface for calling a chat-completion LLM."""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Send chat messages and optional tool schemas to the LLM."""


class OpenAICompatibleClient(LLMClient):
    """Zero-dependency OpenAI-compatible Chat Completions client using urllib.request."""

    def __init__(
        self,
        api_key: str | None,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        timeout_seconds: float = 60.0,
        default_temperature: float = 0.2,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.25,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        parsed = urllib.parse.urlparse(cleaned_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ConfigurationError(
                f"Invalid LLM base_url {base_url!r}: must start with 'http://' or 'https://' and include a host."
            )
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ConfigurationError(
                f"timeout_seconds must be a finite number > 0, got {timeout_seconds}."
            )
        if not math.isfinite(default_temperature):
            raise ConfigurationError(
                f"default_temperature must be a finite number, got {default_temperature}."
            )
        if max_retries < 0:
            raise ConfigurationError(f"max_retries must be >= 0, got {max_retries}.")
        if not math.isfinite(retry_backoff_seconds) or retry_backoff_seconds < 0:
            raise ConfigurationError(
                f"retry_backoff_seconds must be a finite number >= 0, got {retry_backoff_seconds}."
            )

        self.api_key = api_key
        self.base_url = cleaned_url
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.default_temperature = default_temperature
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        if not self.api_key:
            raise ConfigurationError(
                "LLM_API_KEY is not configured. Set LLM_API_KEY in environment or .env."
            )

        endpoint = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.default_temperature if temperature is None else temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "MiniAgent/0.1 (Python urllib)",
        }

        raw_bytes: bytes | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    raw_bytes = resp.read()
                break
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    detail = str(exc)
                if exc.code in _RETRYABLE_HTTP_CODES and attempt < self.max_retries:
                    delay = self.retry_backoff_seconds * (2**attempt)
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise LLMError(f"LLM HTTP {exc.code}: {detail}") from exc
            except http.client.HTTPException as exc:
                raise LLMError(f"LLM HTTP protocol error: {exc}") from exc
            except urllib.error.URLError as exc:
                raise LLMError(f"LLM connection error: {exc.reason}") from exc
            except TimeoutError as exc:
                raise LLMError(f"LLM request timed out after {self.timeout_seconds}s") from exc
            except OSError as exc:
                raise LLMError(f"LLM network error: {exc}") from exc

        assert raw_bytes is not None
        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LLMError(f"Invalid JSON from LLM endpoint: {exc}") from exc

        if not isinstance(data, dict):
            raise LLMError(
                f"Malformed LLM response: expected top-level JSON object, got {type(data).__name__}."
            )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError(f"Malformed LLM response: missing 'choices' field in {list(data.keys())}")

        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise LLMError(
                f"Malformed LLM response: first choice must be an object, got {type(first_choice).__name__}."
            )

        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise LLMError("Malformed LLM response: missing 'message' object in first choice")

        raw_tool_calls = message.get("tool_calls")
        if raw_tool_calls is None:
            tool_calls_list: list[dict[str, Any]] = []
        elif isinstance(raw_tool_calls, list):
            tool_calls_list = list(raw_tool_calls)
        else:
            raise LLMError(
                f"Malformed LLM response: 'tool_calls' must be a list, got {type(raw_tool_calls).__name__}."
            )

        raw_usage = data.get("usage")
        if raw_usage is None:
            usage_dict: dict[str, int] = {}
        elif isinstance(raw_usage, dict):
            usage_dict = dict(raw_usage)
        else:
            raise LLMError(
                f"Malformed LLM response: 'usage' must be an object, got {type(raw_usage).__name__}."
            )

        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise LLMError(
                f"Malformed LLM response: 'content' must be a string or null, got {type(content).__name__}."
            )

        reasoning_content = message.get("reasoning_content")
        if reasoning_content is not None and not isinstance(reasoning_content, str):
            raise LLMError(
                "Malformed LLM response: 'reasoning_content' must be a string or null."
            )

        raw_model = data.get("model")
        model_name = (
            raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else self.model
        )

        return LLMResponse(
            content=content,
            reasoning_content=reasoning_content,
            raw_tool_calls=tool_calls_list,
            model=model_name,
            usage=usage_dict,
            raw_payload=data,
        )


ScriptItem = LLMResponse | Exception | Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], LLMResponse]


class ScriptedLLMClient(LLMClient):
    """Deterministic LLM client for automated testing and offline demos.

    Records deep copies of every (messages, tools) payload sent by the runtime
    so tests can make strict assertions on exact context construction.
    """

    def __init__(self, script: list[ScriptItem]) -> None:
        self._script: list[ScriptItem] = list(script)
        self._cursor: int = 0
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools),
                "temperature": temperature,
            }
        )
        if self._cursor >= len(self._script):
            raise LLMError("ScriptedLLMClient exhausted: no more scripted responses.")

        item = self._script[self._cursor]
        self._cursor += 1

        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(copy.deepcopy(messages), copy.deepcopy(tools))
        return item

    @property
    def remaining(self) -> int:
        return max(0, len(self._script) - self._cursor)
