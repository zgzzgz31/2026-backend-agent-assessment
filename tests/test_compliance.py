"""Compliance & infrastructure tests:
1. Zero agent-framework dependencies (pure Python stdlib inside src/mini_agent).
2. Zero hardcoded LLM API keys across source, tests, and docs.
3. OpenAICompatibleClient HTTP contract & error wrapping (mocked urlopen).
4. Multi-session CLI slash command smoke tests.
"""

from __future__ import annotations

import ast
import http.client
import io
import json
import re
import sys
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

from mini_agent import AgentConfig, LLMResponse, MiniAgent, ScriptedLLMClient, SessionManager
from mini_agent.cli import build_agent_from_env, handle_slash_command, main as cli_main
from mini_agent.config import load_dotenv
from mini_agent.exceptions import ConfigurationError, LLMError
from mini_agent.llm import OpenAICompatibleClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src" / "mini_agent"

BANNED_FRAMEWORKS = {
    "langchain",
    "langchain_core",
    "langchain_openai",
    "langgraph",
    "openhands",
    "openclaw",
    "pi",
    "pi_coding_agent",
    "autogen",
    "crewai",
    "llama_index",
    "smolagents",
    "pydantic_ai",
}

SECRET_PATTERNS = [
    re.compile(r"sk-proj-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"AIza[A-Za-z0-9_\-]{30,}"),
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9\-]{20,}"),
]

SCANNED_SECRET_EXTENSIONS = {".py", ".md", ".toml", ".txt", ".json", ".yaml", ".yml", ".sh", ".html", ".ini"}


def test_zero_agent_framework_imports_and_stdlib_only_runtime() -> None:
    py_files = list(SRC_ROOT.rglob("*.py"))
    assert len(py_files) >= 10
    for entrypoint in ("main.py", "demo.py"):
        ep = PROJECT_ROOT / entrypoint
        assert ep.exists(), f"Expected entrypoint {entrypoint} to exist"
        py_files.append(ep)

    stdlib_names = sys.stdlib_module_names
    for file_path in py_files:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in BANNED_FRAMEWORKS, f"Banned framework '{top}' in {file_path}"
                    assert top in stdlib_names or top == "mini_agent", (
                        f"Unexpected non-stdlib import '{top}' in {file_path}"
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue  # relative internal import
                if node.module:
                    top = node.module.split(".")[0]
                    assert top not in BANNED_FRAMEWORKS, f"Banned framework '{top}' in {file_path}"
                    assert top in stdlib_names or top == "mini_agent", (
                        f"Unexpected non-stdlib import '{top}' in {file_path}"
                    )


def test_no_hardcoded_api_keys_anywhere_in_repo() -> None:
    scan_paths: list[Path] = []
    for folder in ("src", "tests", "docs", "架构设计题"):
        p = PROJECT_ROOT / folder
        if p.exists():
            scan_paths.extend(
                f
                for f in p.rglob("*")
                if f.is_file()
                and f.suffix in SCANNED_SECRET_EXTENSIONS
                and "__pycache__" not in f.parts
                and ".pytest_cache" not in f.parts
            )
    for single in ("main.py", "demo.py", "README.md", ".env.example", "pyproject.toml"):
        p = PROJECT_ROOT / single
        if p.exists():
            scan_paths.append(p)
    for root_file in PROJECT_ROOT.iterdir():
        if root_file.is_file() and root_file.suffix in SCANNED_SECRET_EXTENSIONS and root_file not in scan_paths:
            scan_paths.append(root_file)

    for file_path in scan_paths:
        text = file_path.read_text(encoding="utf-8")
        for pattern in SECRET_PATTERNS:
            match = pattern.search(text)
            assert match is None, f"Potential leaked secret matched {pattern.pattern} in {file_path}"


def test_openai_compatible_client_contract_and_error_handling() -> None:
    # Missing API key must raise ConfigurationError before network call
    no_key_client = OpenAICompatibleClient(api_key=None)
    with pytest.raises(ConfigurationError):
        no_key_client.chat([{"role": "user", "content": "hi"}])

    # Mock successful HTTP 200 response
    captured_request: dict = {}

    class _FakeHTTPResponse:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeHTTPResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    fake_payload = {
        "model": "gpt-4o-mini",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Hi!",
                    "reasoning_content": "Greeting back.",
                    "tool_calls": [],
                }
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
    }

    def _fake_urlopen(req, timeout=None):  # noqa: ANN001, ANN202
        captured_request["url"] = req.full_url
        captured_request["auth"] = req.get_header("Authorization")
        captured_request["body"] = json.loads(req.data.decode("utf-8"))
        captured_request["timeout"] = timeout
        return _FakeHTTPResponse(json.dumps(fake_payload).encode("utf-8"))

    client = OpenAICompatibleClient(
        api_key="test-placeholder-key",
        base_url="https://example.invalid/v1",
        model="gpt-4o-mini",
        timeout_seconds=15.0,
        max_retries=0,
        retry_backoff_seconds=0.0,
    )
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        resp = client.chat(
            messages=[{"role": "user", "content": "hello"}],
            tools=[{"type": "function", "function": {"name": "calculator", "parameters": {}}}],
        )

    assert captured_request["url"] == "https://example.invalid/v1/chat/completions"
    assert captured_request["auth"] == "Bearer test-placeholder-key"
    assert captured_request["body"]["tool_choice"] == "auto"
    assert resp.content == "Hi!"
    assert resp.reasoning_content == "Greeting back."
    assert resp.usage["total_tokens"] == 17

    # Mock HTTP 429 error -> wrapped as LLMError
    http_err = urllib.error.HTTPError(
        url="https://example.invalid/v1/chat/completions",
        code=429,
        msg="Too Many Requests",
        hdrs=None,  # type: ignore[arg-type]
        fp=io.BytesIO(b'{"error": "rate limit"}'),
    )
    with patch("urllib.request.urlopen", side_effect=http_err):
        with pytest.raises(LLMError, match="HTTP 429"):
            client.chat([{"role": "user", "content": "hello"}])


def test_cli_slash_commands_multi_window_flow() -> None:
    llm = ScriptedLLMClient([LLMResponse(content="你好，窗口1已就绪。")])
    agent = MiniAgent(llm_client=llm)

    active = "win1"
    agent.session_manager.get_or_create("win1")
    agent.run("win1", "hello")

    active, out, quit_flag = handle_slash_command("/new win2 WeeklyReport", active, agent)
    assert active == "win2" and not quit_flag and "win2" in out

    active, out, _ = handle_slash_command("/sessions", active, agent)
    assert "win1" in out and "* win2" in out

    active, out, _ = handle_slash_command("/switch win1", active, agent)
    assert active == "win1" and "turns=1" in out

    _, out_trace, _ = handle_slash_command("/trace", active, agent)
    assert "session=win1" in out_trace

    _, out_tools, _ = handle_slash_command("/tools", active, agent)
    assert "calculator" in out_tools and "weather" in out_tools and "todo" in out_tools
    assert "schema:" in out_tools and "properties" in out_tools

    _, out_ctx, _ = handle_slash_command("/context", active, agent)
    assert "estimated_tokens" in out_ctx

    _, _, should_exit = handle_slash_command("/quit", active, agent)
    assert should_exit is True


def test_cli_handles_unwritable_storage_on_start_and_commands(tmp_path: Path, capsys) -> None:
    invalid = tmp_path / "file"
    invalid.touch()
    assert cli_main(["--storage-dir", str(invalid), "--env-file", str(tmp_path / "missing")]) == 1
    assert "ERROR" in capsys.readouterr().err
    mgr = SessionManager(tmp_path)
    agent = MiniAgent(ScriptedLLMClient([]), session_manager=mgr)
    session = mgr.create_session("s")
    session.add_turn("q", "a")
    session.add_turn("q2", "a2")
    mgr.save_session(session)
    before = session.to_dict()
    with patch.object(mgr, "save_session", side_effect=PermissionError("read-only")):
        for command in ("/new other", "/switch other", "/compact"):
            active, output, quit_flag = handle_slash_command(command, "s", agent)
            assert active == "s" and not quit_flag and "read-only" in output
            assert not mgr.has_session("other")
    assert session.to_dict() == SessionManager(tmp_path).get_session("s").to_dict() == before


def test_output_reserve_from_environment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AGENT_RESERVED_OUTPUT_TOKENS", "123")
    agent, config = build_agent_from_env(env_path=tmp_path / "missing")
    assert config.reserved_output_tokens == agent.context_manager.reserved_output_tokens == 123
    monkeypatch.setenv("AGENT_RESERVED_OUTPUT_TOKENS", "-1")
    with pytest.raises(ConfigurationError, match="reserved_output_tokens"):
        AgentConfig.from_env(tmp_path / "missing")


def test_openai_client_validation_retries_http_exception_and_malformed_payloads() -> None:
    # Invalid base_url schemes must fail fast with ConfigurationError
    for bad_url in ("ftp://example.invalid/v1", "file:///etc/passwd", "not-a-url", "https://"):
        with pytest.raises(ConfigurationError):
            OpenAICompatibleClient(api_key="test-key", base_url=bad_url)

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    # http.client.HTTPException wrapped cleanly into LLMError
    client = OpenAICompatibleClient(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        max_retries=0,
        retry_backoff_seconds=0.0,
    )
    with patch("urllib.request.urlopen", side_effect=http.client.RemoteDisconnected("closed")):
        with pytest.raises(LLMError, match="HTTP protocol error"):
            client.chat([{"role": "user", "content": "hi"}])

    # Malformed JSON payload structures must raise LLMError instead of AttributeError/TypeError
    bad_payloads = [
        b"[]",
        b'{"choices": ["not_a_dict"]}',
        b'{"choices": [{"message": {"content": "ok", "tool_calls": "not_a_list"}}]}',
        b'{"choices": [{"message": {"content": "ok"}}], "usage": [1, 2, 3]}',
        b'{"choices": [{"message": {"content": 12345}}]}',
    ]
    for raw in bad_payloads:
        with patch("urllib.request.urlopen", return_value=_FakeResp(raw)):
            with pytest.raises(LLMError, match="Malformed LLM response"):
                client.chat([{"role": "user", "content": "hi"}])

    # Bounded retry on transient 503 succeeds on 2nd attempt and includes User-Agent header
    attempts = 0
    seen_ua: list[str | None] = []

    def _flaky_urlopen(req, timeout=None):  # noqa: ANN001, ANN202
        nonlocal attempts
        attempts += 1
        seen_ua.append(req.get_header("User-agent"))
        if attempts == 1:
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=503,
                msg="Service Unavailable",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b"temporary overload"),
            )
        ok_body = json.dumps({"choices": [{"message": {"content": "recovered"}}]}).encode("utf-8")
        return _FakeResp(ok_body)

    retry_client = OpenAICompatibleClient(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        max_retries=2,
        retry_backoff_seconds=0.0,
    )
    with patch("urllib.request.urlopen", side_effect=_flaky_urlopen):
        resp = retry_client.chat([{"role": "user", "content": "hi"}])
    assert attempts == 2
    assert resp.content == "recovered"
    assert seen_ua[0] and "MiniAgent" in seen_ua[0]


def test_agent_config_validation_and_dotenv_inline_comments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ConfigurationError):
        AgentConfig(max_iterations=0)
    with pytest.raises(ConfigurationError):
        AgentConfig(max_parse_retries=-1)
    with pytest.raises(ConfigurationError):
        AgentConfig(timeout_seconds=0)
    with pytest.raises(ConfigurationError):
        AgentConfig(max_context_tokens=-10)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "LLM_MODEL='custom-model#v1' # trailing comment",
                "AGENT_MAX_ITERATIONS=5 # inline comment",
                "LLM_TIMEOUT_SECONDS=12.5   # float with comment",
            ]
        ),
        encoding="utf-8",
    )
    for k in ("LLM_MODEL", "AGENT_MAX_ITERATIONS", "LLM_TIMEOUT_SECONDS"):
        monkeypatch.delenv(k, raising=False)

    loaded = load_dotenv(env_file)
    assert loaded["LLM_MODEL"] == "custom-model#v1"
    assert loaded["AGENT_MAX_ITERATIONS"] == "5"
    assert loaded["LLM_TIMEOUT_SECONDS"] == "12.5"

    cfg = AgentConfig.from_env(env_path=env_file)
    assert cfg.model == "custom-model#v1"
    assert cfg.max_iterations == 5
    assert cfg.timeout_seconds == 12.5

    # Invalid numeric env var must raise ConfigurationError
    monkeypatch.setenv("AGENT_MAX_ITERATIONS", "not_a_number")
    with pytest.raises(ConfigurationError, match="AGENT_MAX_ITERATIONS"):
        AgentConfig.from_env(env_path=tmp_path / "missing.env")


def test_nan_inf_config_export_dotenv_null_model_and_cli_startup_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # NaN / Inf numeric configs must be rejected
    for bad_float in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ConfigurationError):
            AgentConfig(timeout_seconds=bad_float)
        with pytest.raises(ConfigurationError):
            AgentConfig(temperature=bad_float)
        with pytest.raises(ConfigurationError):
            OpenAICompatibleClient(api_key="k", timeout_seconds=bad_float)

    # export prefix, escaped double quotes, and blank LLM_BASE_URL/LLM_MODEL fallback
    env_file = tmp_path / ".env"
    env_file.write_text(
        'export CUSTOM_QUOTED="hello \\"world\\"" # comment\n'
        "LLM_BASE_URL=\n"
        "LLM_MODEL=\n",
        encoding="utf-8",
    )
    for k in ("CUSTOM_QUOTED", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)

    loaded = load_dotenv(env_file)
    assert loaded["CUSTOM_QUOTED"] == 'hello "world"'
    cfg = AgentConfig.from_env(env_path=env_file)
    assert cfg.base_url == "https://api.openai.com/v1"
    assert cfg.model == "gpt-4o-mini"

    # JSON response with "model": null falls back to client.model instead of "None"
    class _NullModelResp:
        def read(self) -> bytes:
            return b'{"model": null, "choices": [{"message": {"content": "ok"}}]}'

        def __enter__(self) -> _NullModelResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    cli = OpenAICompatibleClient(api_key="test-key", model="gpt-4o-mini", max_retries=0)
    with patch("urllib.request.urlopen", return_value=_NullModelResp()):
        resp = cli.chat([{"role": "user", "content": "hi"}])
    assert resp.model == "gpt-4o-mini"

    # CLI main() exits cleanly with code 1 on blank --session instead of raw traceback
    rc = cli_main(["--session", "   ", "--env-file", str(tmp_path / "missing.env")])
    assert rc == 1
    assert "ERROR:" in capsys.readouterr().err
