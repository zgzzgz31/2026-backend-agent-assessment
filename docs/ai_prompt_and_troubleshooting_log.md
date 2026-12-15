# AI Prompt 与问题解决记录（Vibe Coding Log）

本文档记录在完成「从零实现最小可用 Agent」任务过程中，与 AI 助手协作的关键 Prompt 策略、需求对齐过程、工程门禁校验以及实际遇到并解决的技术问题。

---

## 一、协作流程与关键 Prompt 演进

### 阶段 1：目标对齐与问题拆解（避免盲目开工）
- **使用的 Prompt**：
  > 给出完整题目要求后，要求 AI：*“用你自己的话重述你认为我的目标是什么，以及试图解决的问题是什么”*。
- **达成的效果**：
  - 在写任何一行代码之前，把模糊的“写一个 Agent”拆解成 6 个可独立验证的工程子问题：推理行动闭环、解耦工具注册表、多窗口会话隔离、有限窗口上下文与记忆管理、健壮性与 Trace 可观测性、安全交付与可测试性。
  - 提前锁定核心交付红线：零 Agent 框架、零硬编码 API Key、带 Memory 召回时机与放置说明的 README、完备测试用例。

### 阶段 2：先定工程方法与验证门禁，杜绝“靠猜写代码”
- **使用的 Prompt**：
  > *“我要 100% 完成这个任务，严格执行目标任务之前，先回答几个问题：1、你思考一下会用什么具体的工具或者方法；2、怎么去证明这样做是正确的，不要乱猜；3、找出正确的方案之前，要么合规测试要么推翻重来。”*
- **AI 的核验动作与决策**：
  - **拒绝猜测运行环境**：第一时间通过命令行实测本地工作区与工具链（确认工作区为空，`Python 3.13.12`、`pytest 9.1.1`、`Node v24.15.0`、`git 2.54.0` 就绪）。
  - **建立 3 道门禁（Gate & Rollback Protocol）**：
    1. 架构设计先过反例拷问，反例闭环不了直接推翻重画；
    2. 每个核心模块配套确定性测试（`ScriptedLLMClient` 抓取并断言每次发给 LLM 的精确 Context Payload）；
    3. 全量 `pytest` + AST 零框架静态审计 + 密钥正则扫描 + 实测 README 运行命令全部通过才交付。

### 阶段 3：模块化实现、反例复审与精修
- **使用的 Prompt**：
  > *“继续我的任务”*
- **执行策略**：
  - 按 `types/exceptions/config -> llm/parser/tracer -> tools -> session/context -> agent -> cli/demo -> tests -> docs` 的依赖拓扑自底向上实现。
  - 核心运行时坚持 0 第三方依赖（连 OpenAI 兼容 HTTP 客户端也用 `urllib.request` 实现），彻底杜绝隐式框架依赖或环境安装失败。

### 阶段 4：深度合规复审与 15 项边界缺陷系统清零（`/boost` 专项加固）
- **使用的 Prompt**：
  > *“/boost 重新审视问题，严格符合要求，挖掘优化空间，通过截图或者别的形式回答我。”*
- **审计与修复成果**：
  - **P0 阻断清零**：合规测试第一时间捕获 `.env.example` 中误入的密钥，立即恢复安全占位符；同时把合规扫描扩展至 `main.py`、`demo.py`、`"pi"`/`"pi_coding_agent"` 禁用项及更多密钥正则模式（含 `sk-proj-`/`sk-ant-` 等）。
  - **15 项可复现边界 Bug 全量修复 + 回归锁定**：覆盖可选 `None` 参数崩溃、计算器复数/浮点溢出/4096-bit 大整数 DoS、解析器正文示例误劫持/未闭合 `<think>`/截断 fenced JSON/`final_answer: null`/ID 碰撞、压缩后仍超预算与半行截断、Session 中文/大小写文件名碰撞与原子写盘、轮内中途失败回滚、自修复重试连续 `user` 角色、HTTP 协议异常与畸形载荷校验、Trace 写盘容错及配置边界校验。
  - **高价值工程优化**：并行工具调用按 `step_index` 成组回放（兼容旧版持久化 JSON）、待办召回 `open` 优先于 `done`、支持 `merge_system_messages=True`、Trace 汇总 Token 用量并展示请求工具、`/tools` 展示完整参数 Schema、`max_iterations` 兜底回复附带近期工具输出预览。

### 阶段 5：真实远端模型端到端冒烟验证（`python demo.py --live`）
- **使用的 Prompt**：
  > 在本地 `.env` 配置远端模型后，要求在不读取/不打印 `.env` 明文的前提下直接运行 `python demo.py --live` 做真实远端端到端验证。
- **验证成果**：
  - 全程未读取 `.env` 内容，`python demo.py --live` 10s 内 3/3 轮一次通过（退出码 0）。
  - 真实验证了纯标准库 `OpenAICompatibleClient` HTTPS 通信、原生 `tool_calls`、原生 `reasoning_content` 提取、Token 统计汇总、多 `system` 消息兼容、单步并行双工具调用（`['todo', 'calculator']`）以及双窗口 Session 硬隔离与 Turn-Start Memory 召回。

---

## 二、关键工程问题与解决记录

### 问题 1：Context 压缩如果按扁平消息切片，会破坏 `tool_call` / `tool_result` 配对
- **问题分析**：
  - 常见简易实现把对话存为 `messages: list[dict]`，超过长度时直接 `messages = [system] + messages[-6:]`。
  - 如果切片恰好落在 `assistant(tool_calls=[...])` 和 `tool(tool_call_id=...)` 中间，产生孤立的 `role="tool"` 消息，调用真实 OpenAI 兼容 API 会直接报 **HTTP 400 Bad Request**。
- **解决方案**：
  - 在 `src/mini_agent/types.py` 和 `src/mini_agent/session.py` 中，将对话历史建模为原子 **`Turn`**（每轮包含 `user_input`、`tool_interactions` 配对列表、`final_answer`）。
  - `ContextManager.maybe_compact()` 始终按完整 `Turn` 淘汰并折叠进 `session.summary`，绝不拆散单轮内的工具调用与结果。
  - 在 `tests/test_context.py` 中编写不变量断言 `_assert_no_orphaned_tool_messages()`，证明压缩后任意消息序列中不存在孤立 `tool` 消息。

### 问题 2：窗口 1 与窗口 2 的“待办工具”存在隐性状态串扰风险
- **问题分析**：
  - 即使对话历史按 `session_id` 分开了，如果 `todo` 工具使用模块级全局变量或共享文件列表，用户在窗口 1 记“带雨伞”、窗口 2 记“交周报”时，双方调用 `todo(action="list")` 会互相看到对方待办，违反多 Session 隔离要求。
- **解决方案**：
  - 定义 `ToolContext(session_id, session_state)` 并在每次 `ToolRegistry.execute()` 时注入当前 `Session.state`。
  - `TodoTool` 严格读写 `ctx.session_state["todos"]`，使工具业务状态与会话历史实现双维度硬隔离。
  - 在 `tests/test_agent_loop.py::test_window1_and_window2_strict_session_isolation_and_followups` 中交替执行双窗口对话，直接断言发给 LLM 的完整 Payload 互不包含对方的关键词与待办。

### 问题 3：单轮多步工具调用中途动态改写头部 `[Session Memory]` 会破坏 Prompt Prefix 稳定性
- **问题发现（代码自查）**：
  - 初版实现中，`MiniAgent.run()` 在单轮 `for iteration` 循环的每一次迭代都调用 `build_messages()` 重新拼接 `recall_session_memory(session)`。
  - 当第 1 步调用 `todo(add)` 改变 `session.state` 后，第 2 步不仅在尾部收到了 `role="tool"` observation，还同时修改了头部第 2 条 `system` 消息，导致轮内 Prompt 前缀变化（不利于 LLM 服务端 KV Cache 复用，且信息重复）。
- **解决方案**：
  - 初版在每轮开始时固定 Memory 前缀。当前实现为工具复制独立状态，按轮首快照组装记忆区。预算充足时前缀保持稳定，超限时允许压缩并更新摘要。
  - 新增测试 `test_intra_turn_prefix_stability_on_state_mutation` 验证轮内前缀不变且下轮成功召回。

### 问题 4：Python 中 `isinstance(True, int)` 为 `True`，导致 JSON Schema 校验漏网
- **问题分析**：
  - 在 Python 中 `bool` 是 `int` 的子类，如果 JSON Schema 校验只写 `isinstance(value, int)`，模型误传 `{"top_k": true}` 会绕过 `integer` 类型检查。
- **解决方案**：
  - 在 `src/mini_agent/tools/base.py` 的 `_matches_json_type()` 中，对 `integer` 和 `number` 显式追加 `and not isinstance(value, bool)`，并在 `tests/test_tools.py` 中增加针对性用例锁定该边界行为。

### 问题 5：`calculator` 工具安全风险与 LLM 输出格式漂移
- **问题分析**：
  - 直接用 Python `eval()` 实现计算器存在严重任意代码执行风险（如 `__import__('os').system(...)` 或 `2 ** 1000000` 引发 CPU/内存卡死）。
  - 不同 LLM 在输出工具调用时表现不一（原生 `tool_calls`、`reasoning_content`、`<thought>` 标签、Markdown JSON 块、ReAct 文本或偶发截断 JSON）。
- **解决方案**：
  - `CalculatorTool` 使用 `ast.parse(..., mode="eval")` 白名单节点求值器 + 指数大小上限（`abs(exp) <= 1000`）+ 表达式长度上限，并在 `tests/test_tools.py` 验证 5 类恶意/异常表达式全部被拦截。
  - `OutputParser` 实现 4 级解析策略，并在检测到截断 JSON / 空输出时抛出 `OutputParseError` 触发 `MiniAgent` 的有限次数自修复循环（`test_parse_error_self_repair_and_tool_error_recovery` 验证自修复后能顺利完成任务）。

### 问题 6：无安装直接运行体验（`src/` 布局下的 CLI 启动摩擦）
- **问题分析**：
  - `pyproject.toml` 使用标准 `src/` 布局，`pytest` 可通过 `pythonpath = ["src"]` 直接运行，但如果评审者克隆后直接执行 `python -m mini_agent` 而未先 `pip install -e .`，会报 `No module named mini_agent`。
- **解决方案**：
  - 在仓库根目录补充极简入口 `main.py`（自动注入 `src/` 到 `sys.path` 并调用 `mini_agent.cli.main()`），确保评审者在零安装步骤下即可直接运行 `python -m pytest`、`python demo.py` 和 `python main.py`。

### 问题 7：深度审计挖掘的 6 类高危边界缺陷与系统性加固
- **计算器 DoS 与数学边界崩溃**：原 AST 计算器仅检查 `abs(exp) <= 1000`，无法拦截 `(-2)**0.5`（返回复数导致 `json.dumps` 崩溃）、`10.0**500` / `10**400 / 1.0`（`OverflowError`）以及 `pow(1000000, 1000)` / `(10**1000)**1000`（超 Python 4300 位整数序列化上限）。通过在 `_eval_node` 内增加指数前位宽预估与运算后 `MAX_INT_BITS = 4096` 守卫、拒绝 `complex` 并捕获 `OverflowError`/`ValueError` 彻底消除。
- **解析器误劫持与思维链泄漏**：原 `_FENCED_JSON_RE.search()` 会把正文中的 JSON 示例劫持为工具调用，`"action" in data` 会误判普通业务 JSON，且未闭合 `<think>` 会把原始思维链暴露给用户。改为 `fullmatch` + 必填 `action_input` + 截断 fenced JSON 拦截 + 前置 `</think>` 提取 + 未闭合 `<think>` 报错 + UUID 唯一 `call_id`。
- **中途中止造成待办残留**：最初使用状态快照回滚，随后改成在草稿中完成整轮操作。模型、解析、预算或持久化失败时丢弃草稿。解析重试仍会先补入失败的 `assistant` 消息，再发纠错请求。
- **Context 压缩未严格达标与半行截断**：原 `maybe_compact` 仅做一次切片可能仍超 `max_context_tokens`，且 `combined[-N:]` 会截断半行。改为迭代缩减 `keep_count`（含 `working_messages` 时可降到 `0`）、按整行淘汰最早摘要行、剥离 LLM 摘要中的 `<think>` 标签并补充工具输出预览。
- **Windows/非 ASCII Session 文件碰撞与非原子写盘**：原 `_SAFE_ID_RE.sub("_", sid)` 使 `"天气"` 与 `"周报"` 均映射为 `__.json`，`"Win1"` 与 `"win1"` 在 Windows 上互相覆盖。改为 `<safe_prefix>_<sha256_12>.json` + 临时文件 `os.replace` 原子落盘，并统一规范化 `session_id`。
- **HTTP 客户端异常与载荷容错**：补充 `http`/`https` Scheme 校验、`http.client.HTTPException` 包装、响应体结构强校验及 429/502/503/504 有限指数退避重试。

---

## 三、初版验证结果快照

- `python -m pytest -v`：**65 passed, 0 failed**（含零框架 AST 审计、零 API Key 扫描、双窗口隔离、全量边界 Bug 回归、压缩不变量、中途中止回滚、HTTP 协议契约、配置边界/NaN 校验与 CLI 命令测试）。
- `python demo.py`：离线端到端运行通过，完整输出窗口 1 与窗口 2 的工具调用 Trace 及隔离汇总。
- `python demo.py --live`：真实远端模型端到端冒烟通过（3/3 轮 `completed`，含链式多步调用、单步并行双工具调用、Turn-Start Memory 召回与真实 Token 汇总）。
- `python main.py --help`：CLI 入口免安装启动验证通过。

---

## 四、代码审查后的五项修复

> 帮我修复以上五个问题，并补充相应的测试用例，确保全部测试通过。

先为审查中发现的五个问题编写了 25 个回归用例。在修改运行时代码前，原有 65 项通过，新增 25 项均复现了问题。后续又补充了 10 项配置、命令行和边界测试。

| 问题 | 修复方式 | 回归验证 |
| --- | --- | --- |
| 示例中的 Action 被执行 | 仅解析整段 ReAct 协议，拒绝只有思考字段的输出 | 讲解示例不会新增待办，最终答案内的 Action 仍是正文 |
| 单轮工具请求累积超限 | 每次请求检查消息、工具定义和回复预留量。必要时压缩历史、缩短工具结果或返回预算错误 | 连续多批调用保留工具配对。超长首轮、重试和摘要请求不再越过估算预算 |
| 天气无数据仍显示成功 | 抛出 `ToolExecutionError`，由注册表统一生成失败结果 | Observation、会话历史和 Trace 一致记录失败 |
| 会话保存失败造成状态不同步 | 先保存草稿，文件替换成功后再提交到内存 | 模拟新建和替换失败，检查轮次编号、待办、历史、Trace 及后续重试 |
| 在线演示失败仍返回成功 | 检查每轮状态、工具执行、两份待办、追问及计算结果 | 模拟 HTTP 响应走完脚本入口，检查成功时退出码 0，失败时退出码 1 |

旧测试中为触发压缩而设置的极小窗口无法容纳完整请求，现改用可容纳工具定义的窗口或显式触发压缩，并保留对压缩、模型调用和失败回滚的检查。

本次运行 `python -m pytest`，结果为 **100 passed, 0 failed**。离线演示四轮均完成。在线验收使用模拟响应，未调用收费远端模型。

## 五、使用真实 LLM API 演示跨窗口追问

> 新增真实的通过我的LLM api 的演示

保留三轮 `--live` 快速验证，新增 `python demo.py --live-full`。通勤数字和项目资料只在各窗口的第一轮提供。切回窗口后，模型需要根据该窗口历史生成计算表达式或改写周报。终端展示工具参数、回答和用量，省略模型推理字段与原始 HTTP 错误正文。

2026 年 12 月 15 日，使用本地配置的 `deepseek-flash` 真实运行四轮，全部通过。模型根据窗口 1 的历史计算出 110 分钟，在窗口 2 直接改写了云帆项目周报。共 8 次模型决策、5 次工具调用，耗时 6.08 秒，API 报告 10,173 Token。详见 [README 的四轮运行记录](../README.md#live-full)。

另加 6 个离线回归用例，覆盖成功路径、未搜索、未命中、待办内容错误、改写时多余的工具调用和报告细节丢失。常规测试不消耗 API 额度。
