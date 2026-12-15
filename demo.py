"""Offline and live demonstrations of MiniAgent.

Run:
    python demo.py          # Offline deterministic demo covering all required capabilities
    python demo.py --live   # Uses real OpenAI-compatible API from LLM_API_KEY env var
    python demo.py --live-full  # Four turns, all tools, two history-dependent follow-ups
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mini_agent import (  # noqa: E402
    AgentConfig,
    ContextManager,
    ExecutionTracer,
    LLMResponse,
    MiniAgent,
    RunResult,
    ScriptedLLMClient,
    SessionManager,
    create_default_registry,
)
from mini_agent.cli import build_agent_from_env  # noqa: E402
from mini_agent.exceptions import ConfigurationError  # noqa: E402


def _tool_call_resp(thought: str, call_id: str, name: str, arguments: dict) -> LLMResponse:
    return LLMResponse(
        content=f"<thought>{thought}</thought>",
        raw_tool_calls=[
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        ],
    )


def run_offline_demo() -> None:
    print("=" * 72)
    print("MiniAgent Offline End-to-End Demo (ScriptedLLMClient, Zero API Key)")
    print("=" * 72)

    script = [
        # --- Window 1, Turn 1: Check Shanghai weather -> add rain todo -> reply ---
        _tool_call_resp(
            "用户想查上海天气并记待办，先调用 weather 工具查询上海天气。",
            "call_w1_1",
            "weather",
            {"city": "上海"},
        ),
        _tool_call_resp(
            "上海有小雨（16°C），需要调用 todo 工具在 window_1 中记下带伞待办。",
            "call_w1_2",
            "todo",
            {"action": "add", "title": "上海下雨，出门记得带折叠伞", "priority": "high"},
        ),
        LLMResponse(
            content=(
                "<thought>天气查询与待办记录都已完成，汇总结果给用户。</thought>"
                "上海当前小雨、16°C（湿度 82%），已为你在本窗口添加高优先级待办："
                "【#1 上海下雨，出门记得带折叠伞】。"
            )
        ),
        # --- Window 2, Turn 1: Search weekly report template -> add weekly report todo -> reply ---
        _tool_call_resp(
            "用户在 window_2 要写周报并记待办，先搜索周报模板。",
            "call_w2_1",
            "search",
            {"query": "周报 模板"},
        ),
        _tool_call_resp(
            "已拿到周报结构，在 window_2 记录提交周报待办。",
            "call_w2_2",
            "todo",
            {"action": "add", "title": "周五 17:00 前提交本周研发周报", "priority": "high"},
        ),
        LLMResponse(
            content=(
                "<thought>模板和待办都准备好了，给出周报大纲。</thought>"
                "已为你起草周报结构（1.本周完成与指标 2.进行中与阻塞 3.下周计划 4.风险与支持），"
                "并在当前窗口记录待办：【#1 周五 17:00 前提交本周研发周报】。"
            )
        ),
        # --- Window 1, Turn 2: Tool follow-up (calculate rainy commute time + verify isolated todos) ---
        _tool_call_resp(
            "用户追问平时通勤 35 分钟加上雨天多留 20 分钟总共多久，用 calculator 精确计算。",
            "call_w1_3",
            "calculator",
            {"expression": "35 + 20"},
        ),
        LLMResponse(
            content=(
                "<thought>35 + 20 = 55 分钟，且 session memory 中显示当前窗口仅有带伞待办。</thought>"
                "加上雨天预留的 20 分钟，预计总通勤时间为 55 分钟。你当前窗口的待办仍然是：#1 上海下雨，出门记得带折叠伞。"
            )
        ),
        # --- Window 2, Turn 2: Pure conversational follow-up (no tool needed) ---
        LLMResponse(
            content=(
                "<thought>纯对话追问，直接基于 window_2 历史上下文精简周报。</thought>"
                "精简版周报（3 行）：\n1. 完成：从零实现 MiniAgent 运行时并通过测试。\n"
                "2. 进行中：补充文档与边界异常测试。\n3. 下周：接入真实模型做端到端压测。"
            )
        ),
    ]

    llm = ScriptedLLMClient(script)
    config = AgentConfig(max_iterations=6, max_context_tokens=2000, keep_recent_turns=3)
    agent = MiniAgent(
        llm_client=llm,
        tool_registry=create_default_registry(),
        session_manager=SessionManager(),
        context_manager=ContextManager(
            max_context_tokens=config.max_context_tokens,
            keep_recent_turns=config.keep_recent_turns,
        ),
        tracer=ExecutionTracer(),
        config=config,
    )

    interactions = [
        ("window_1", "帮我查一下上海天气，如果下雨就帮我记个带伞的待办"),
        ("window_2", "帮我搜一下周报模板写周报，再记个周五交周报的待办"),
        ("window_1", "我平时通勤 35 分钟，雨天多留 20 分钟总共要多久？顺便确认下我这边记了什么待办"),
        ("window_2", "把刚才的周报精简成 3 行，别调工具直接给我就行"),
    ]

    for sid, prompt in interactions:
        print(f"\n>>> [{sid}] User: {prompt}")
        res = agent.run(sid, prompt)
        print(f"<<< [{sid}] Agent: {res.answer}")
        print(agent.tracer.format_trace(res.trace))

    # Verify & print hard isolation between window_1 and window_2
    s1 = agent.session_manager.get_session("window_1")
    s2 = agent.session_manager.get_session("window_2")
    print("\n" + "=" * 72)
    print("Session Isolation Summary:")
    print(f"  window_1 todos: {[t['title'] for t in s1.state.get('todos', [])]}")
    print(f"  window_2 todos: {[t['title'] for t in s2.state.get('todos', [])]}")
    print("=" * 72)


_FULL_PROMPTS = [
    ("window_1", "我在上海，平时单程通勤 35 分钟，雨天每程多预留 20 分钟。"
                 "请先查上海天气，如果有雨就只添加一条带伞待办。简短答复，暂时不用计算。"),
    ("window_2", "请搜索本地知识库中的“周报 模板”，参考模板为云帆项目写一个简短周报大纲。"
                 "本周完成登录改版，下周计划灰度发布。另记一条周五交周报的待办。"),
    ("window_1", "逐字复述这个窗口刚才添加的待办标题。按之前说的雨天通勤安排，"
                 "用计算器算一算往返一共要预留多少分钟（含正常通勤时间），用阿拉伯数字回答。"),
    ("window_2", "把刚才的周报改写成一句话，保留项目名称、本周完成的功能和下周计划。"
                 "沿用原文关键词，直接回答，不调用工具。"),
]


def _check_live_turn(
    agent: MiniAgent, result: RunResult, turn: int, titles: dict[str, str], *, full: bool = False
) -> str | None:
    """Check actual tool events and committed state, independent of model phrasing."""
    if result.status != "completed":
        return f"run status={result.status}"
    calls = [step for step in result.trace.steps if step.event_type == "tool_call"]
    if any(not step.success for step in calls):
        return "a tool call failed"
    if turn == 1 and not any(
        step.tool_name == "weather"
        and (step.tool_args or {}).get("city", "").strip().lower() in {"上海", "上海市", "shanghai"}
        for step in calls
    ):
        return "missing successful Shanghai weather lookup"

    if turn in (1, 2):
        added = [
            step.tool_args["title"].strip() for step in calls
            if step.tool_name == "todo" and (step.tool_args or {}).get("action") == "add"
        ]
        if len(added) != 1:
            return "expected exactly one todo addition"
        titles[result.session_id] = added[0]
        if len(set(titles.values())) != len(titles):
            return "the two windows must have distinct todos"
        if full and ("伞" if turn == 1 else "周报") not in added[0]:
            return "the todo does not match this window's task"
        if full and turn == 2 and not any(
            step.tool_name == "search" and json.loads(step.tool_output)["count"] > 0
            for step in calls
        ):
            return "missing knowledge base search with results"

    for sid, expected in titles.items():
        todos = agent.session_manager.get_session(sid).state.get("todos", [])
        if [item["title"] for item in todos] != [expected]:
            return f"unexpected todo state in {sid}"

    if turn == 3:
        calculations = [
            json.loads(step.tool_output)["result"] for step in calls
            if step.tool_name == "calculator"
        ]
        if not calculations or calculations[-1] != 110:
            return "calculator did not produce 110"
        if not re.search(r"(?<![\d.\-])110(?:\.0+)?(?!\d|\.\d)", result.answer):
            return "final answer does not contain the result 110"
        if titles["window_1"] not in result.answer or titles["window_2"] in result.answer:
            return "follow-up did not recall only the first window's todo"
    if full and turn == 4:
        if calls:
            return "the writing follow-up should not require a tool"
        if not all(word in result.answer for word in ("云帆", "登录", "灰度")):
            return "the rewrite lost details from the earlier report"
        if titles["window_1"] in result.answer:
            return "the writing window recalled the commute todo"
    return None


def _print_live_turn(result: RunResult) -> None:
    """Show the model's answer and tool activity without dumping raw reasoning or HTTP errors."""
    trace = result.trace
    for step in trace.steps:
        if step.event_type == "tool_call":
            args = json.dumps(step.tool_args, ensure_ascii=False)
            print(f"  第 {step.step} 步  {step.tool_name} {args}  [{'OK' if step.success else 'ERR'}]")
    if result.status == "completed":
        print(f"  Agent  {result.answer}")
    else:
        error = next((s.error for s in reversed(trace.steps) if s.error), "")
        code = re.search(r"HTTP \d{3}", error)
        print(f"  运行失败  {code.group() if code else result.status}")
    usage = str(trace.total_tokens) if trace.total_tokens else "未返回"
    print(f"  {trace.trace_id}  |  {result.iterations_used} 次模型决策  |  "
          f"{trace.total_latency_ms / 1000:.2f} 秒  |  Token {usage}")


def run_live_demo(*, full: bool = False) -> int:
    try:
        agent, config = build_agent_from_env()
    except (ConfigurationError, OSError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    if not config.api_key:
        print("FAIL: Set LLM_API_KEY in environment or .env before running --live mode.", file=sys.stderr)
        return 1

    prompts = _FULL_PROMPTS if full else [
        ("window_1", "请帮我查一下上海天气，并记一条相关的待办事项。"),
        ("window_2", "请帮我记录一条待办：周五前提交本周工作周报，并给我一个简短的周报大纲。"),
        ("window_1", "请逐字复述本窗口刚才的待办标题，再用计算器算一下 (35 + 20) * 2，结果用阿拉伯数字。"),
    ]
    print(f"MiniAgent 实机演示  |  模型 {config.model}  |  {len(prompts)} 轮")
    print("模型通过 API 实时决策。天气使用样例数据，搜索使用本地知识库。")
    titles: dict[str, str] = {}
    total_tokens = 0
    elapsed_ms = 0.0
    for turn, (sid, prompt) in enumerate(prompts, start=1):
        print(f"\n[{turn}/{len(prompts)} · {sid}]  {prompt}", flush=True)
        res = agent.run(sid, prompt)
        _print_live_turn(res)
        total_tokens += res.trace.total_tokens
        elapsed_ms += res.trace.total_latency_ms
        error = _check_live_turn(agent, res, turn, titles, full=full)
        if error:
            print(f"FAIL [turn {turn}, {sid}]: {error}", file=sys.stderr)
            return 1
    print("\n各窗口独立保存的待办")
    for sid, title in titles.items():
        print(f"  {sid}  {title}")
    print(f"PASS  {len(prompts)}/{len(prompts)} 轮通过  |  {elapsed_ms / 1000:.2f} 秒  |  "
          f"已报告 Token 合计 {total_tokens or '未知'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MiniAgent demo")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true", help="Run the three-turn live API smoke test")
    modes.add_argument("--live-full", action="store_true", help="Run all four tools and both follow-ups via the live API")
    args = parser.parse_args()
    if args.live or args.live_full:
        return run_live_demo(full=args.live_full)
    run_offline_demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
