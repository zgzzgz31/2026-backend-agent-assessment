"""Interactive multi-session CLI for MiniAgent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import MiniAgent
from .config import AgentConfig
from .context import ContextManager, estimate_messages_tokens, estimate_tool_tokens
from .exceptions import ConfigurationError
from .llm import OpenAICompatibleClient
from .session import SessionManager
from .tools import create_default_registry
from .tracer import ExecutionTracer

HELP_TEXT = """Available commands:
  /new <id> [title]   Create and switch to a new isolated session window
  /switch <id>        Switch active window to an existing (or new) session
  /sessions           List all sessions (turn count, todos, summary status)
  /todos              Show the current session's isolated todos
  /trace              Print the latest execution trace in the current session
  /context            Inspect current session's recalled memory & token estimate
  /compact            Force context compaction on the current session
  /tools              List registered tools and their parameter schemas
  /help               Show this help text
  /quit               Exit CLI
"""


def build_agent_from_env(
    *,
    env_path: str | Path = ".env",
    storage_dir: str | Path | None = None,
    enable_llm_summarizer: bool = True,
) -> tuple[MiniAgent, AgentConfig]:
    """Instantiate MiniAgent wired to OpenAICompatibleClient via environment variables."""
    config = AgentConfig.from_env(env_path=env_path)
    llm_client = OpenAICompatibleClient(
        api_key=config.api_key,
        base_url=config.base_url,
        model=config.model,
        timeout_seconds=config.timeout_seconds,
        default_temperature=config.temperature,
        max_retries=config.llm_max_retries,
        retry_backoff_seconds=config.llm_retry_backoff_seconds,
    )
    session_manager = SessionManager(storage_dir=storage_dir)
    context_manager = ContextManager(
        max_context_tokens=config.max_context_tokens,
        reserved_output_tokens=config.reserved_output_tokens,
        keep_recent_turns=config.keep_recent_turns,
        max_tool_output_chars=config.max_tool_output_chars,
        summarizer_llm=llm_client if (enable_llm_summarizer and config.api_key) else None,
    )
    tracer = ExecutionTracer(log_path=config.trace_log_path)
    agent = MiniAgent(
        llm_client=llm_client,
        tool_registry=create_default_registry(),
        session_manager=session_manager,
        context_manager=context_manager,
        tracer=tracer,
        config=config,
    )
    return agent, config


def handle_slash_command(
    command_line: str,
    active_session: str,
    agent: MiniAgent,
) -> tuple[str, str | None, bool]:
    try:
        return _handle_slash_command(command_line, active_session, agent)
    except (OSError, ValueError, TypeError) as exc:
        return active_session, f"Session operation failed: {exc}", False


def _handle_slash_command(
    command_line: str,
    active_session: str,
    agent: MiniAgent,
) -> tuple[str, str | None, bool]:
    """Handle CLI slash command. Returns (new_active_session, output_text, should_exit)."""
    parts = command_line.strip().split()
    cmd = parts[0].lower()

    if cmd in ("/quit", "/exit"):
        return active_session, "Bye!", True

    if cmd == "/help":
        return active_session, HELP_TEXT, False

    if cmd == "/new":
        if len(parts) < 2:
            session = agent.session_manager.create_session()
        else:
            sid = parts[1]
            title = " ".join(parts[2:]) if len(parts) > 2 else ""
            if agent.session_manager.has_session(sid):
                return active_session, f"Session '{sid}' already exists. Use /switch {sid}.", False
            session = agent.session_manager.create_session(session_id=sid, title=title)
        return session.session_id, f"Created and switched to session '{session.session_id}'.", False

    if cmd == "/switch":
        if len(parts) < 2:
            return active_session, "Usage: /switch <session_id>", False
        sid = parts[1]
        session = agent.session_manager.get_or_create(sid)
        return (
            session.session_id,
            f"Switched to session '{session.session_id}' (turns={len(session.turns)}, todos={len(session.state.get('todos', []))}).",
            False,
        )

    if cmd == "/sessions":
        sessions = agent.session_manager.list_sessions()
        if not sessions:
            return active_session, "No sessions yet.", False
        lines = ["Sessions:"]
        for s in sessions:
            marker = "*" if s.session_id == active_session else " "
            todos_count = len(s.state.get("todos", []))
            has_summary = "yes" if s.summary else "no"
            title_part = f" ({s.title})" if s.title else ""
            lines.append(
                f"  {marker} {s.session_id}{title_part} | turns={len(s.turns)} | todos={todos_count} | summary={has_summary}"
            )
        return active_session, "\n".join(lines), False

    if cmd == "/todos":
        session = agent.session_manager.get_or_create(active_session)
        todos = session.state.get("todos", [])
        if not todos:
            return active_session, f"Session '{active_session}' has no todos.", False
        lines = [f"Todos for session '{active_session}':"]
        for t in todos:
            box = "x" if t.get("done") else " "
            lines.append(f"  [{box}] #{t['id']} ({t.get('priority', 'medium')}) {t['title']}")
        return active_session, "\n".join(lines), False

    if cmd == "/trace":
        traces = agent.tracer.get_session_traces(active_session)
        if not traces:
            return active_session, f"No trace recorded yet for session '{active_session}'.", False
        return active_session, agent.tracer.format_trace(traces[-1]), False

    if cmd == "/context":
        session = agent.session_manager.get_or_create(active_session)
        msgs = agent.context_manager.build_messages(session)
        schemas = estimate_tool_tokens(agent.tool_registry.get_openai_schemas())
        reserve = agent.context_manager.reserved_output_tokens
        tokens = estimate_messages_tokens(msgs) + schemas + reserve
        memory = agent.context_manager.recall_session_memory(session) or "(none)"
        info = (
            f"Session '{active_session}' context:\n"
            f"  turns_in_window: {len(session.turns)}\n"
            f"  messages_count:  {len(msgs)}\n"
            f"  estimated_tokens:{tokens} / {agent.context_manager.max_context_tokens}\n"
            f"  includes: {schemas} tool tokens, {reserve} reserved output tokens\n"
            f"  recalled_memory:\n{memory}"
        )
        return active_session, info, False

    if cmd == "/compact":
        session = agent.session_manager.get_or_create(active_session).draft()
        result = agent.context_manager.maybe_compact(session, force=True)
        if result is None:
            return active_session, "Nothing to compact (need at least 2 completed turns).", False
        agent.session_manager.commit_session(session)
        return active_session, f"Compacted session '{active_session}': {json.dumps(result)}", False

    if cmd == "/tools":
        lines = ["Registered tools:"]
        for tool in agent.tool_registry.list_tools():
            lines.append(f"  - {tool.name}: {tool.description}")
            lines.append(f"    schema: {json.dumps(tool.parameters, ensure_ascii=False)}")
        return active_session, "\n".join(lines), False

    return active_session, f"Unknown command '{cmd}'. Type /help for available commands.", False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MiniAgent multi-session CLI")
    parser.add_argument("--session", default="window_1", help="Initial session ID (default: window_1)")
    parser.add_argument("--storage-dir", default=None, help="Optional directory for JSON session persistence")
    parser.add_argument("--env-file", default=".env", help="Path to .env file (default: .env)")
    args = parser.parse_args(argv)

    try:
        agent, config = build_agent_from_env(env_path=args.env_file, storage_dir=args.storage_dir)
        active_session = agent.session_manager.get_or_create(args.session).session_id
    except (ConfigurationError, ValueError, OSError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("=== MiniAgent Multi-Session CLI ===")
    print(f"Model: {config.model} | Base URL: {config.base_url}")
    if not config.api_key:
        print("WARNING: LLM_API_KEY is not set. Set LLM_API_KEY in environment or .env to chat with a live LLM.")
        print("         (Or run `python demo.py` for an offline end-to-end scripted demonstration.)")
    print("Type /help for multi-window session commands, /quit to exit.\n")

    while True:
        try:
            user_input = input(f"[{active_session}] You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return 0

        if not user_input:
            continue

        if user_input.startswith("/"):
            active_session, output, should_exit = handle_slash_command(
                user_input, active_session, agent
            )
            if output:
                print(output)
            if should_exit:
                return 0
            continue

        result = agent.run(active_session, user_input)
        print(f"[{active_session}] Agent> {result.answer}")
        if result.compacted:
            print("  (context compacted automatically)")
        print(f"  [status={result.status} | steps={result.iterations_used} | trace={result.trace.trace_id}]")


if __name__ == "__main__":
    sys.exit(main())
