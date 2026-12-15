"""Environment-based configuration loader (pure stdlib, zero hardcoded secrets)."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .exceptions import ConfigurationError

_INLINE_COMMENT_RE = re.compile(r"\s+#")


def _parse_env_value(raw_value: str) -> str:
    """Parse a .env value, handling single/double quotes, escapes, and inline comments."""
    value = raw_value.strip()
    if not value:
        return ""
    if value[0] == "'":
        end_idx = value.find("'", 1)
        return value[1:end_idx] if end_idx != -1 else value[1:]
    if value[0] == '"':
        chars: list[str] = []
        idx = 1
        while idx < len(value):
            ch = value[idx]
            if ch == "\\" and idx + 1 < len(value):
                nxt = value[idx + 1]
                if nxt in ('"', "\\"):
                    chars.append(nxt)
                    idx += 2
                    continue
                if nxt == "n":
                    chars.append("\n")
                    idx += 2
                    continue
            if ch == '"':
                break
            chars.append(ch)
            idx += 1
        return "".join(chars)
    if value.startswith("#"):
        return ""
    return _INLINE_COMMENT_RE.split(value, maxsplit=1)[0].strip()


def _parse_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"Invalid integer value for {name}: {raw!r}") from exc


def _parse_float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"Invalid float value for {name}: {raw!r}") from exc


def load_dotenv(env_path: str | Path = ".env") -> dict[str, str]:
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    path = Path(env_path)
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export ") and "=" in line[7:]:
            line = line[7:].strip()
        key, raw_value = line.split("=", 1)
        key = key.strip()
        value = _parse_env_value(raw_value)
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


@dataclass
class AgentConfig:
    """Runtime settings for MiniAgent."""

    api_key: str | None = None
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    timeout_seconds: float = 60.0
    temperature: float = 0.2
    max_iterations: int = 8
    max_parse_retries: int = 2
    max_context_tokens: int = 3000
    keep_recent_turns: int = 4
    max_tool_output_chars: int = 1500
    trace_log_path: str | None = None
    llm_max_retries: int = 2
    llm_retry_backoff_seconds: float = 0.25
    reserved_output_tokens: int = 256

    def __post_init__(self) -> None:
        if self.max_iterations < 1:
            raise ConfigurationError(
                f"max_iterations must be >= 1, got {self.max_iterations}."
            )
        if self.max_parse_retries < 0:
            raise ConfigurationError(
                f"max_parse_retries must be >= 0, got {self.max_parse_retries}."
            )
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ConfigurationError(
                f"timeout_seconds must be a finite number > 0, got {self.timeout_seconds}."
            )
        if not math.isfinite(self.temperature):
            raise ConfigurationError(
                f"temperature must be a finite number, got {self.temperature}."
            )
        if self.max_context_tokens <= 0:
            raise ConfigurationError(
                f"max_context_tokens must be > 0, got {self.max_context_tokens}."
            )
        if self.reserved_output_tokens < 0:
            raise ConfigurationError("reserved_output_tokens must be >= 0.")
        if self.keep_recent_turns < 1:
            raise ConfigurationError(
                f"keep_recent_turns must be >= 1, got {self.keep_recent_turns}."
            )
        if self.max_tool_output_chars < 1:
            raise ConfigurationError(
                f"max_tool_output_chars must be >= 1, got {self.max_tool_output_chars}."
            )
        if self.llm_max_retries < 0:
            raise ConfigurationError(
                f"llm_max_retries must be >= 0, got {self.llm_max_retries}."
            )
        if not math.isfinite(self.llm_retry_backoff_seconds) or self.llm_retry_backoff_seconds < 0:
            raise ConfigurationError(
                f"llm_retry_backoff_seconds must be a finite number >= 0, got {self.llm_retry_backoff_seconds}."
            )

    @classmethod
    def from_env(cls, env_path: str | Path = ".env") -> AgentConfig:
        load_dotenv(env_path)
        raw_api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        api_key = raw_api_key.strip() if raw_api_key else None
        if api_key in ("", "your_api_key_here"):
            api_key = None

        base_url = (os.environ.get("LLM_BASE_URL") or "").strip().rstrip("/") or "https://api.openai.com/v1"
        model = (os.environ.get("LLM_MODEL") or "").strip() or "gpt-4o-mini"

        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            timeout_seconds=_parse_float_env("LLM_TIMEOUT_SECONDS", 60.0),
            temperature=_parse_float_env("LLM_TEMPERATURE", 0.2),
            max_iterations=_parse_int_env("AGENT_MAX_ITERATIONS", 8),
            max_parse_retries=_parse_int_env("AGENT_MAX_PARSE_RETRIES", 2),
            max_context_tokens=_parse_int_env("AGENT_MAX_CONTEXT_TOKENS", 3000),
            reserved_output_tokens=_parse_int_env("AGENT_RESERVED_OUTPUT_TOKENS", 256),
            keep_recent_turns=_parse_int_env("AGENT_KEEP_RECENT_TURNS", 4),
            max_tool_output_chars=_parse_int_env("AGENT_MAX_TOOL_OUTPUT_CHARS", 1500),
            trace_log_path=(os.environ.get("AGENT_TRACE_LOG_PATH") or "").strip() or None,
            llm_max_retries=_parse_int_env("LLM_MAX_RETRIES", 2),
            llm_retry_backoff_seconds=_parse_float_env("LLM_RETRY_BACKOFF_SECONDS", 0.25),
        )
