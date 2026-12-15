"""Built-in tools: calculator (AST-safe), search (mock KB), weather, and session-scoped todo."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from collections.abc import Callable
from typing import Any

from ..exceptions import ToolExecutionError
from ..types import utc_now_iso
from .base import Tool, ToolContext

_SAFE_BINARY_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "ceil": math.ceil,
    "floor": math.floor,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


class CalculatorTool(Tool):
    """Safe arithmetic & math expression evaluator using Python AST (never uses eval)."""

    name = "calculator"
    description = (
        "Safely evaluate mathematical expressions (supports +, -, *, /, //, %, **, parentheses, "
        "constants pi/e, and functions sqrt, abs, round, min, max, pow, sin, cos, log, ceil, floor)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Mathematical expression to evaluate, e.g. '(12 + 8) * 3.5 / 2'.",
            }
        },
        "required": ["expression"],
        "additionalProperties": False,
    }

    MAX_EXPONENT = 1000
    MAX_INT_BITS = 4096

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        expr = args["expression"].strip()
        if not expr or len(expr) > 200:
            raise ToolExecutionError("Expression must be between 1 and 200 characters.")

        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            raise ToolExecutionError(f"Invalid math syntax: {exc.msg}") from exc

        try:
            result = self._check_number(self._eval_node(tree.body))
        except RecursionError as exc:
            raise ToolExecutionError("Expression nesting depth exceeds safe limit.") from exc

        if isinstance(result, float):
            if result.is_integer() and abs(result) < 1e16:
                display_val: int | float = int(result)
            elif result == 0.0:
                display_val = 0.0
            elif abs(result) >= 1e-6:
                display_val = round(result, 10)
            else:
                display_val = float(f"{result:.10g}")
        else:
            display_val = result

        try:
            return json.dumps(
                {"ok": True, "expression": expr, "result": display_val},
                ensure_ascii=False,
            )
        except (ValueError, OverflowError, TypeError) as exc:
            raise ToolExecutionError(f"Calculation result cannot be serialized safely: {exc}") from exc

    def _check_number(self, value: Any) -> int | float:
        if isinstance(value, bool):
            raise ToolExecutionError("Boolean values are not supported in calculator.")
        if isinstance(value, complex):
            raise ToolExecutionError("Complex numbers are not supported in calculator.")
        if isinstance(value, float):
            if math.isnan(value) or math.isinf(value):
                raise ToolExecutionError("Calculation resulted in non-finite value (NaN/Inf).")
            return value
        if isinstance(value, int):
            if value.bit_length() > self.MAX_INT_BITS:
                raise ToolExecutionError(
                    f"Integer result exceeds safe bit limit ({self.MAX_INT_BITS} bits)."
                )
            return value
        raise ToolExecutionError(f"Unsupported calculation result type: {type(value).__name__}")

    def _check_pow_bounds(self, base: int | float, exp: int | float) -> None:
        if abs(exp) > self.MAX_EXPONENT:
            raise ToolExecutionError(f"Exponent magnitude exceeds safe limit ({self.MAX_EXPONENT}).")
        if exp <= 0:
            return
        if isinstance(base, int) and isinstance(exp, int):
            abs_base = abs(base)
            if abs_base >= 2 and (abs_base.bit_length() - 1) * exp > self.MAX_INT_BITS:
                raise ToolExecutionError(
                    f"Exponentiation result exceeds safe bit limit ({self.MAX_INT_BITS} bits)."
                )
        else:
            abs_base_f = abs(base)
            if abs_base_f > 1:
                try:
                    est_bits = math.log2(abs_base_f) * float(exp)
                except (OverflowError, ValueError) as exc:
                    raise ToolExecutionError("Exponentiation exceeds safe numeric range.") from exc
                if est_bits > 1023:
                    raise ToolExecutionError("Exponentiation would overflow floating-point range.")

    def _eval_node(self, node: ast.AST) -> int | float:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return self._check_number(node.value)
            raise ToolExecutionError(f"Unsupported constant type: {type(node.value).__name__}")

        if isinstance(node, ast.Name):
            if node.id in _SAFE_CONSTANTS:
                return _SAFE_CONSTANTS[node.id]
            raise ToolExecutionError(f"Unknown identifier '{node.id}' in expression.")

        if isinstance(node, ast.UnaryOp):
            op = _SAFE_UNARY_OPS.get(type(node.op))
            if op is None:
                raise ToolExecutionError(f"Unsupported unary operator: {type(node.op).__name__}")
            return self._check_number(op(self._eval_node(node.operand)))

        if isinstance(node, ast.BinOp):
            op = _SAFE_BINARY_OPS.get(type(node.op))
            if op is None:
                raise ToolExecutionError(f"Unsupported binary operator: {type(node.op).__name__}")
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            if isinstance(node.op, ast.Pow):
                self._check_pow_bounds(left, right)
            try:
                res = op(left, right)
            except ZeroDivisionError as exc:
                raise ToolExecutionError("Division by zero is not allowed.") from exc
            except (OverflowError, ValueError, TypeError) as exc:
                raise ToolExecutionError(f"Math operation error: {exc}") from exc
            return self._check_number(res)

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                raise ToolExecutionError("Only allowlisted math functions may be called.")
            if node.keywords:
                raise ToolExecutionError("Keyword arguments are not supported in calculator.")
            func = _SAFE_FUNCS[node.func.id]
            evaluated_args = [self._eval_node(arg) for arg in node.args]
            if node.func.id == "pow" and len(evaluated_args) >= 2:
                if len(evaluated_args) == 2:
                    self._check_pow_bounds(evaluated_args[0], evaluated_args[1])
                elif abs(evaluated_args[1]) > self.MAX_EXPONENT:
                    raise ToolExecutionError(
                        f"Exponent magnitude exceeds safe limit ({self.MAX_EXPONENT})."
                    )
            try:
                res = func(*evaluated_args)
            except ZeroDivisionError as exc:
                raise ToolExecutionError("Division by zero is not allowed.") from exc
            except (ValueError, TypeError, OverflowError) as exc:
                raise ToolExecutionError(f"Math function error: {exc}") from exc
            return self._check_number(res)

        raise ToolExecutionError(f"Disallowed expression construct: {type(node).__name__}")


DEFAULT_SEARCH_DOCS: list[dict[str, str]] = [
    {
        "title": "ReAct Agent Loop Pattern",
        "snippet": (
            "ReAct interleaves Reasoning (Thought) and Acting (Tool Call -> Observation) in a bounded loop "
            "until the model produces a Final Answer or reaches max_iterations."
        ),
        "tags": "agent react loop tool thought observation",
    },
    {
        "title": "Context Compaction Best Practices",
        "snippet": (
            "When conversation context grows beyond a token budget, summarize older completed turns into a "
            "compact session summary while keeping recent turns intact, never splitting tool_call/tool_result pairs."
        ),
        "tags": "context compaction memory summary sliding window token",
    },
    {
        "title": "Weekly Engineering Report Template",
        "snippet": (
            "A clear weekly report includes: 1) Completed milestones with metrics, 2) In-progress tasks & blockers, "
            "3) Next week priorities, and 4) Key risks or support needed."
        ),
        "tags": "周报 weekly report 模板 工作总结 progress blockers",
    },
    {
        "title": "Rainy Weather Commute Checklist",
        "snippet": (
            "On rainy days, pack a foldable umbrella, wear waterproof shoes, allow 15-20 extra minutes for commute, "
            "and check metro/traffic advisories."
        ),
        "tags": "雨天 出行 天气 雨伞 rainy weather commute umbrella",
    },
    {
        "title": "Python AST Safe Expression Parsing",
        "snippet": (
            "Using Python's ast.parse with an explicit node allowlist prevents arbitrary code execution compared "
            "to eval(), safely supporting arithmetic and allowlisted math functions."
        ),
        "tags": "python ast eval security calculator",
    },
]


class SearchTool(Tool):
    """Mockable knowledge search tool supporting keyword scoring or custom search backend."""

    name = "search"
    description = (
        "Search the local knowledge base (or configured search provider) by query keywords "
        "and return top matching snippets."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query keywords.",
            },
            "top_k": {
                "type": "integer",
                "description": "Maximum number of results to return (default 3, max 5).",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        documents: list[dict[str, str]] | None = None,
        search_fn: Callable[[str, int], list[dict[str, str]]] | None = None,
    ) -> None:
        self._documents = list(DEFAULT_SEARCH_DOCS if documents is None else documents)
        self._search_fn = search_fn

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        query = args["query"].strip()
        if not query:
            raise ToolExecutionError("Search query cannot be empty.")
        raw_top_k = args.get("top_k")
        if raw_top_k is None:
            top_k = 3
        elif isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int):
            raise ToolExecutionError(f"Argument 'top_k' must be an integer, got {type(raw_top_k).__name__}.")
        else:
            top_k = raw_top_k
        top_k = max(1, min(top_k, 5))

        if self._search_fn is not None:
            results = self._search_fn(query, top_k)
        else:
            results = self._local_search(query, top_k)

        return json.dumps(
            {"ok": True, "query": query, "count": len(results), "results": results},
            ensure_ascii=False,
        )

    def _local_search(self, query: str, top_k: int) -> list[dict[str, str]]:
        # Tokenize both Latin words and individual CJK bigrams/chars for Chinese+English queries
        q_lower = query.lower()
        latin_tokens = re.findall(r"[a-z0-9_]+", q_lower)
        cjk_chars = re.findall(r"[\u4e00-\u9fff]", q_lower)
        cjk_bigrams = [cjk_chars[i] + cjk_chars[i + 1] for i in range(len(cjk_chars) - 1)]
        tokens = set(latin_tokens + cjk_bigrams + cjk_chars)

        scored: list[tuple[int, dict[str, str]]] = []
        for doc in self._documents:
            haystack = f"{doc['title']} {doc['snippet']} {doc.get('tags', '')}".lower()
            score = 0
            if q_lower in haystack:
                score += 5
            for tok in tokens:
                if tok in haystack:
                    score += 2 if len(tok) > 1 else 1
            if score > 0:
                scored.append((score, {"title": doc["title"], "snippet": doc["snippet"]}))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in scored[:top_k]]


DEFAULT_WEATHER_DB: dict[str, dict[str, Any]] = {
    "beijing": {
        "city": "Beijing (北京)",
        "condition": "Sunny",
        "temperature_c": 18,
        "humidity_pct": 38,
        "wind": "NW 12 km/h",
        "advice": "Clear and mild; great for outdoor errands.",
    },
    "shanghai": {
        "city": "Shanghai (上海)",
        "condition": "Light Rain",
        "temperature_c": 16,
        "humidity_pct": 82,
        "wind": "E 15 km/h",
        "advice": "Bring an umbrella and allow extra commute time.",
    },
    "shenzhen": {
        "city": "Shenzhen (深圳)",
        "condition": "Cloudy",
        "temperature_c": 24,
        "humidity_pct": 70,
        "wind": "SE 10 km/h",
        "advice": "Warm and humid; light clothing recommended.",
    },
    "hangzhou": {
        "city": "Hangzhou (杭州)",
        "condition": "Overcast",
        "temperature_c": 17,
        "humidity_pct": 74,
        "wind": "NE 9 km/h",
        "advice": "Cool breeze; consider a light jacket.",
    },
    "tokyo": {
        "city": "Tokyo (东京)",
        "condition": "Partly Cloudy",
        "temperature_c": 15,
        "humidity_pct": 55,
        "wind": "N 11 km/h",
        "advice": "Comfortable walking weather.",
    },
}

_CITY_ALIASES: dict[str, str] = {
    "北京": "beijing",
    "北京市": "beijing",
    "上海": "shanghai",
    "上海市": "shanghai",
    "深圳": "shenzhen",
    "深圳市": "shenzhen",
    "杭州": "hangzhou",
    "杭州市": "hangzhou",
    "东京": "tokyo",
}


class WeatherTool(Tool):
    """Mockable weather query tool supporting English and Chinese city names."""

    name = "weather"
    description = (
        "Query current weather conditions (condition, temperature, humidity, advice) for a given city."
    )
    parameters = {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "City name in Chinese or English, e.g. '上海' or 'Shanghai'.",
            }
        },
        "required": ["city"],
        "additionalProperties": False,
    }

    def __init__(self, weather_db: dict[str, dict[str, Any]] | None = None) -> None:
        self._db = dict(DEFAULT_WEATHER_DB if weather_db is None else weather_db)

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        raw_city = args["city"].strip()
        if not raw_city:
            raise ToolExecutionError("City name cannot be empty.")

        normalized = _CITY_ALIASES.get(raw_city, raw_city.lower())
        data = self._db.get(normalized)
        if data is None:
            raise ToolExecutionError(
                f"No weather data found for '{raw_city}'. Supported mock cities: {', '.join(sorted(self._db))}."
            )
        return json.dumps({"ok": True, **data}, ensure_ascii=False)


class TodoTool(Tool):
    """Session-isolated todo list manager stored strictly inside ctx.session_state."""

    name = "todo"
    description = (
        "Manage the current session's isolated todo list. Actions: 'add' (requires title), "
        "'list', 'complete' (requires todo_id), 'delete' (requires todo_id)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["add", "list", "complete", "delete"],
                "description": "Operation to perform on the current session's todos.",
            },
            "title": {
                "type": "string",
                "description": "Todo item text (required when action='add').",
            },
            "priority": {
                "type": "string",
                "enum": ["low", "medium", "high"],
                "description": "Optional priority level when adding a todo (default 'medium').",
            },
            "todo_id": {
                "type": "integer",
                "description": "Todo numeric ID (required for 'complete' or 'delete').",
            },
        },
        "required": ["action"],
        "additionalProperties": False,
    }

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        action = args["action"]
        todos: list[dict[str, Any]] = ctx.session_state.setdefault("todos", [])

        if action == "add":
            title = str(args.get("title") or "").strip()
            if not title:
                raise ToolExecutionError("Action 'add' requires a non-empty 'title'.")
            raw_priority = args.get("priority")
            priority = "medium" if raw_priority is None else raw_priority
            if priority not in ("low", "medium", "high"):
                raise ToolExecutionError(
                    f"Invalid priority {priority!r}. Must be one of: low, medium, high."
                )
            max_existing_id = max(
                (
                    int(existing["id"])
                    for existing in todos
                    if isinstance(existing, dict)
                    and isinstance(existing.get("id"), int)
                    and not isinstance(existing.get("id"), bool)
                ),
                default=0,
            )
            next_id = max(int(ctx.session_state.get("next_todo_id", 1)), max_existing_id + 1)
            item = {
                "id": next_id,
                "title": title,
                "priority": priority,
                "done": False,
                "created_at": utc_now_iso(),
            }
            todos.append(item)
            ctx.session_state["next_todo_id"] = next_id + 1
            return json.dumps(
                {"ok": True, "session_id": ctx.session_id, "added": item, "total": len(todos)},
                ensure_ascii=False,
            )

        if action == "list":
            return json.dumps(
                {"ok": True, "session_id": ctx.session_id, "todos": todos, "total": len(todos)},
                ensure_ascii=False,
            )

        if action in ("complete", "delete"):
            todo_id = args.get("todo_id")
            if todo_id is None:
                raise ToolExecutionError(f"Action '{action}' requires 'todo_id'.")
            for idx, item in enumerate(todos):
                if isinstance(item, dict) and item.get("id") == todo_id:
                    if action == "complete":
                        item["done"] = True
                        return json.dumps(
                            {"ok": True, "session_id": ctx.session_id, "completed": item},
                            ensure_ascii=False,
                        )
                    removed = todos.pop(idx)
                    return json.dumps(
                        {"ok": True, "session_id": ctx.session_id, "deleted": removed},
                        ensure_ascii=False,
                    )
            raise ToolExecutionError(
                f"Todo id={todo_id} not found in session '{ctx.session_id}'."
            )

        raise ToolExecutionError(f"Unsupported todo action: {action}")
