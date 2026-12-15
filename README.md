# MiniAgent — 从零实现的最小可用 AI Agent Runtime（含架构设计题与原型）

一个**零 Agent 框架依赖**（核心运行时 100% 基于 Python 标准库实现）的最小可用 Agent 运行时。项目完整实现了 4 步 Agent Loop、工具注册与 JSON Schema 参数校验、多协议 LLM 输出解析、多窗口 Session 硬隔离、Turn 原子级 Context 压缩、异常处理自修复以及结构化执行 Trace。

本仓库同时同步收录了两份配套**架构设计题解答**（其中第 7 题附带独立可运行 FastAPI / WebSocket 语音网关验证原型与浏览器可视化演示台）。

### 仓库内容导航

| 模块 | 内容简介 | 核心入口 / 文档 | 验证状态 |
| :--- | :--- | :--- | :---: |
| **核心实现：MiniAgent** | 零框架依赖的最小可用 AI Agent Runtime（4 步 Loop、4 个内置工具、多窗口硬隔离、Turn 原子压缩、离线/真实 API 演示） | [main.py](main.py) / [demo.py](demo.py) / [src/mini_agent/](src/mini_agent/) | `106 passed` + 真实 API 4/4 通过 |
| **架构设计题 1（第 7 题）** | 硬件主板语音流接入与 ASR 会话设计（设备鉴权、40B 二进制帧乱序补缺、`rwnd` 背压、断网重连防重、`device_slot` 互斥 + **独立可运行原型与演示台**） | [设计文档](架构设计题/第7题_语音流接入与ASR会话/第7题_硬件主板语音流接入与ASR会话设计.md) · [原型说明](架构设计题/第7题_语音流接入与ASR会话/prototype/README.md) | `21 passed`（本地 HTTP/WS 原型） |
| **架构设计题 2（附加题）** | Agent Harness 架构设计笔试题作答（覆盖 Context 压缩、Memory 召回、长程 Task、Busy 状态 Runtime、Claude Code vs OpenAI-compatible 对比五大模块） | [附加：Agent harness架构设计题解答.md](架构设计题/附加：Agent%20harness架构设计题解答.md) | 5 大模块完整作答 |
| **AI 协作与排障日志** | Vibe Coding Prompt 演化、反例审查、边界加固与真实模型演示记录 | [ai_prompt_and_troubleshooting_log.md](docs/ai_prompt_and_troubleshooting_log.md) | 同步更新 |

---

## 1. 快速开始与运行方式

### 环境要求
- Python `>= 3.11`（已于 Python `3.13.12` + `pytest 9.1.1` 实测通过）
- 核心运行时 **0 第三方依赖**；仅运行测试需要 `pytest`

### 方式 A：运行全量自动化测试（无需 API Key）
```bash
python -m pip install -e ".[dev]"  # 首次安装测试依赖
python -m pytest -v
```

### 方式 B：运行端到端离线演示（无需 API Key）
演示同一用户交替在 `window_1`（查天气 + 记带伞待办 + 通勤计算追问）与 `window_2`（搜周报模板 + 记周报待办 + 纯对话追问）中并行交互与严格隔离，并打印完整 Trace：
```bash
python demo.py
```

### 方式 C：配置真实 LLM 运行多窗口交互 CLI
> **安全红线**：严禁在任何代码或提交物中硬编码 API Key。项目仅从环境变量或本地 `.env`（已被 `.gitignore` 忽略）读取密钥。

1. 复制环境变量模板并填入你自己的 OpenAI 兼容 API Key（支持 OpenAI / DeepSeek / 通义千问 / OpenRouter 等标准 `/v1/chat/completions` 接口）：
   ```bash
   cp .env.example .env
   # 编辑 .env，设置 LLM_API_KEY、LLM_BASE_URL、LLM_MODEL
   ```
2. 启动多窗口 CLI（可选开启 `--storage-dir .sessions` 持久化各窗口会话）：
   ```bash
   python main.py --storage-dir .sessions
   ```
   （或安装后运行 `python -m mini_agent`）
3. CLI 常用命令：
   - `/new window_2 周报窗口`：新建并切换到独立会话窗口
   - `/switch window_1`：随时切换回窗口 1 续聊（历史与待办完全独立）
   - `/sessions`：查看所有会话窗口、轮次数、待办数与摘要状态
   - `/todos`：查看当前窗口专属待办列表
   - `/trace`：打印当前窗口最近一轮的完整推理与工具调用 Trace
   - `/context`：查看当前窗口的 Context Token 估算与召回的 Memory 内容
   - `/compact`：手动触发当前窗口的 Context 压缩
   - `/tools`：查看已注册工具列表及其 JSON Schema 参数定义
   - `/quit`：退出

4. **使用自己的 LLM API 演示全部四个工具**。在项目根目录运行以下命令。
   ```bash
   python demo.py --live-full
   ```
   四轮对话交替使用两个窗口。第一轮提供通勤时长，第二轮提供项目资料，后两轮只追问，不重复提供原始数据。终端会显示每轮工具调用、模型回复、耗时、Token 用量和两份独立待办。详见[真实运行记录](#live-full)。

5. 如需快速检查天气、待办和计算器，可运行原有的三轮演示。
   ```bash
   python demo.py --live
   ```
   两种在线模式都会请求已配置的远端模型并消耗 API 额度。全部通过时打印 `PASS`，退出码为 0。任一轮验收失败时打印 `FAIL` 并以退出码 1 结束。缺少密钥时不会切换到离线模式。

---

## 2. 项目目录结构

```text
.
├── .env.example                           # 环境变量模板（无真实密钥）
├── .gitignore                             # 忽略 .env、缓存、日志与本地会话文件
├── pyproject.toml                         # 项目元信息与 pytest 配置
├── main.py                                # 免安装 CLI 启动入口
├── demo.py                                # 离线 / 在线端到端演示脚本
├── docs/
│   └── ai_prompt_and_troubleshooting_log.md  # Vibe Coding Prompt 与排障记录
├── src/mini_agent/
│   ├── config.py                          # 纯标准库 .env 与环境变量加载器
│   ├── types.py                           # 核心数据结构（Turn / ToolCall / TraceRun 等）
│   ├── exceptions.py                      # 分层异常体系
│   ├── llm.py                             # LLMClient 抽象、urllib OpenAI 兼容客户端、ScriptedLLMClient
│   ├── parser.py                          # 多格式 LLM 输出解析器（思考 / 工具调用 / 最终回答）
│   ├── session.py                         # 多窗口 Session 隔离管理与可选 JSON 持久化
│   ├── context.py                         # Context 组装、Memory 召回放置与 Turn 原子压缩
│   ├── tracer.py                          # 执行追踪与 JSONL 落盘
│   ├── agent.py                           # MiniAgent 核心 4 步 Loop 运行时
│   ├── cli.py                             # 多窗口交互式终端
│   └── tools/
│       ├── base.py                        # Tool 抽象、ToolContext、JSON Schema 校验器
│       ├── registry.py                    # ToolRegistry 注册与安全执行封装
│       └── builtin.py                     # 4 个内置工具：calculator / search / weather / todo
├── tests/                                 # MiniAgent 自动化单元测试、集成测试、边界回归与合规审计测试（106 项）
└── 架构设计题/                             # 同步收录的系统与 Agent 架构设计题解答及原型
    ├── 附加：Agent harness架构设计题解答.md  # Agent Harness 五大模块架构设计笔试题解答
    └── 第7题_语音流接入与ASR会话/
        ├── 第7题_硬件主板语音流接入与ASR会话设计.md  # 完整方案文档（含架构图、复杂度与时序图）
        ├── images/                        # 架构设计配图（系统架构 / 乱序重组 / 断网重连分区）
        └── prototype/                     # 独立单机可运行语音网关验证原型 + 浏览器实时演示台（21 项测试）
```

---

## 3. 系统架构设计

```mermaid
flowchart TD
    U["用户输入 + session_id"] --> SM["SessionManager (会话隔离与持久化)"]
    SM --> CM["ContextManager (会话快照 / 历史压缩 / 请求预算检查)"]
    CM --> LOOP["MiniAgent 4-Step Loop (max_iterations 保护)"]
    LOOP --> LLM["LLMClient (OpenAI-Compatible HTTP / Scripted Mock)"]
    LLM --> PARSER["OutputParser (提取 thought / tool_calls / final_answer)"]
    PARSER -->|格式异常| REPAIR["注入纠错提示自修复 (bounded retries)"]
    REPAIR --> CM
    PARSER -->|tool_calls| REG["ToolRegistry (JSON Schema 校验 + 安全执行)"]
    REG --> TOOLS["Built-in Tools (calculator / search / weather / session-scoped todo)"]
    TOOLS -->|ToolResult Observation| CM
    PARSER -->|final_answer| SAVE["保存原子 Turn & Session 状态"]
    LOOP -.每步事件.-> TRACE["ExecutionTracer (内存追踪 + JSONL 日志)"]
    SAVE --> OUT["RunResult 返回给用户"]
```

### 3.1 核心 4 步 Loop（`src/mini_agent/agent.py`）
1. **Step 1（准备会话）** 校验输入，获取或创建独立的 `Session`。本轮在草稿中编辑历史和摘要，工具在单独复制的状态上执行。保存时先原子写入文件，成功后才更新内存中的会话。模型调用、解析、预算检查或保存失败时丢弃草稿，保留原来的待办、历史、摘要、轮次编号和更新时间，并结束 Trace。
2. **Step 2（LLM 决策与输出解析）**：组装 `messages` 并附带 `ToolRegistry` 导出的 OpenAI JSON Schema 列表调用 `LLMClient.chat()`（支持 `http`/`https` URL 校验、响应结构强校验、瞬态 429/502/503/504 有限指数退避重试与 `HTTPException` 包装），经 `OutputParser` 解析出 `thought`、`tool_calls` 或 `final_answer`。
3. **Step 3（工具校验与执行）** `ToolRegistry.execute()` 查找工具、校验参数并执行。同一批工具调用按 `step_index` 成组记录。工具执行异常统一转换为 `ok=false` 的 JSON 结果，历史和 Trace 都会记录 `success=false`。模型可以根据失败原因重试或说明限制。
4. **Step 4（结果回传与继续/终止判断）**：将截断保护后的工具结果作为 `role="tool"` observation 追加进本轮 `working_messages`，继续下一轮推理；直到产出 `final_answer` 或达到 `max_iterations` 硬上限（返回带近期工具输出预览的兜底总结，防止死循环）。

### 3.2 多协议输出解析器（`src/mini_agent/parser.py`）
`OutputParser.parse()` 按优先级统一提取 `thought`、`tool_calls` 和 `final_answer`：
1. **思考提取**：支持原生 `reasoning_content`、成对 `<thought>` / `<think>` 标签以及推理模型常见的前置缺省开标签（`...</think>`）；若检测到未闭合的 `<think>` / `<thought>` 标签则直接抛出 `OutputParseError`，严防原始思维链泄漏给用户。
2. **原生 Function Calling 优先**：解析标准 `tool_calls` 数组，校验 `arguments` 必须解码为合法 JSON Object，并为缺失 ID 的调用生成 UUID 唯一标识避免跨轮冲突。
3. **严格文本协议回退**：
   - Fenced JSON 仅在整段内容完整匹配时解析（防止正文里的 JSON 示例被误劫持），且单动作协议严格要求同时包含 `action` 与 `action_input`；拒绝 `{"final_answer": null}`；主动拦截截断的 fenced/raw JSON 协议块。
   - ReAct 只识别整段符合协议的回复。普通说明或 `Final Answer:` 内的 `Action:` 示例保留为正文。单独的 `Thought:`、只有 `thought` 的协议 JSON 和缺少 `Action Input:` 的动作会触发解析纠错。
4. **格式异常自修复**：遇到截断 JSON、未闭合思维标签或空输出时抛出 `OutputParseError`，由 `MiniAgent` 先追加失败的 `assistant` 占位消息再注入纠错 `user` 提示（严格维持交替角色，兼容严格 Chat Template），引导模型在 `max_parse_retries` 次内自修复。

### 3.3 工具注册表与内置工具（`src/mini_agent/tools/`）
所有工具遵循统一的 `Tool` 契约（`name`、`description`、`parameters` JSON Schema、`execute(args, ctx)`），由 `ToolRegistry` 统一注册、校验（必填项、严格类型校验含排除 Python `bool` 伪装为 `integer`/`number`、枚举校验、`additionalProperties: false` 检查）并在执行前对可选 `None` 参数做安全归一化：
- **`calculator`**：基于 Python `ast.parse` 白名单的安全数学求值器（严禁 `eval`），内建指数上限（`<=1000`）、整数位宽上限（`<=4096 bits`，防 `pow(1000000, 1000)` / `(10**1000)**1000` / 4300 位序列化 DoS）、拒绝复数/NaN/Inf/溢出与代码注入。
- **`search`**：支持中英文分词打分的本地知识检索工具，安全处理 `top_k=None` 缺省回退，并支持注入自定义 `search_fn` Mock。
- **`weather`** 支持中英文城市名和别名，默认提供上海、北京、深圳、杭州和东京的模拟数据。城市无数据时抛出 `ToolExecutionError`，由注册表统一处理。
- **`todo`**：支持 `add` / `list` / `complete` / `delete` 的待办管理工具，**状态严格写入 `ctx.session_state["todos"]`**，自动按 `max(next_todo_id, max_existing_id + 1)` 分配不碰撞 ID，安全回退 `priority=None`，天然按 `session_id` 隔离。

### 3.4 多窗口 Session 硬隔离（`src/mini_agent/session.py`）
每个窗口对应独立 `Session` 实例，所有接口统一规范化 `session_id`（去首尾空白并拒绝空 ID），包含四块独立数据：
- `turns`（完整交互轮次历史，支持并行工具调用按 `step_index` 成组回放并向后兼容旧版 JSON）
- `summary`（该会话专属的压缩摘要）
- `state`（该会话专属的工具业务状态，如 `todos`、`next_todo_id`）
- 可选原子落盘持久化文件（`<storage_dir>/<safe_prefix>_<sha256_12>.json`，通过临时文件 + `os.replace` 原子替换，彻底消除非 ASCII 如 `"天气"`/`"周报"` 与 Windows 大小写变体如 `"Win1"`/`"win1"` 的文件名碰撞）

当用户 A 在 `window_1` 查上海天气记带伞待办、在 `window_2` 写周报记提交待办并来回切换续聊时，双方的上下文、记忆摘要和待办状态均实现零串扰。

---

## 4. Context 管理与 Memory 召回时机及放置方式

### 4.1 哪些信息放进 Context，哪些不放？

| 信息类型 | 是否进入跨轮 Context | 具体处理策略与设计原因 |
| :--- | :---: | :--- |
| Static System Prompt | 是（始终置顶） | 定义角色与工具规范，保持前缀稳定 |
| 历史压缩摘要 (`session.summary`) | 是（压缩后召回） | 替代被淘汰的早期轮次，保留关键事实与背景 |
| 会话结构化状态 (`session.state["todos"]`) | 是（有数据时召回） | 以紧凑列表注入，减少跨轮追问时的冗余工具查询 |
| 用户输入 (`user_input`) | 是 | 完整保留于对应 `Turn` 中，支持纯对话与带工具追问 |
| 工具入参与结果 (`tool_call` / `tool_result`) | 是（受长度上限保护） | 成对保留于对应 `Turn` 中，单条结果超 `max_tool_output_chars` 时截断保护 |
| Agent 思考过程 (`thought`) | 否 | 在 `ExecutionTracer` 与 `Turn.thoughts` 中记录供排障使用，后续轮次不再发送给模型。开启持久化后，日志和会话文件都可能含有对话内容，请妥善保管。 |

### 4.2 三层 Memory 模型与召回时机（When）
1. **Working Memory（当前轮工作区 `working_messages`）**：存放本轮用户输入、本轮多步 `assistant(tool_calls)` 与 `tool` observation，以及解析纠错提示。仅在本轮推理期间活跃。
2. **Short-Term Episodic Memory（近期完整轮次 `session.turns`）** 在预算内回放完整历史。压缩时优先保留最近 `keep_recent_turns` 轮，空间不足时进一步减少，以支持纯对话和带工具的追问。
3. **Long-Term Session Memory（`session.summary` + `session.state`）**：
   - **召回时机** 每轮开始时固定当前会话的待办快照。每次模型请求前，`ContextManager.prepare_request()` 根据本轮工作消息检查预算，`build_messages()` 将摘要和该快照放在系统指令之后。若触发历史压缩，本次请求会使用更新后的摘要。
     - 当 `session.summary` 非空时，自动召回压缩摘要；
     - 当 `session.state["todos"]` 非空时，自动召回当前会话的活跃待办快照（**优先排列 `open` 未完成待办于 `done` 已完成待办之前**，上限 20 条，严格绑定 `session_id`，避免大量已完成任务遮蔽未完成待办）。
   - **单轮内的状态变化**
     - 在单轮内部，工具执行结果已经作为最新的 `role="tool"` observation 紧跟在消息尾部，模型天然可见；
     - 预算充足时，前缀保持稳定。预算紧张时会调整历史或缩短记忆展示，以优先保留当前问题及工具调用与返回结果的配对。
     - 下一轮开始时再重新召回，即可将本轮新产生的待办与摘要准确带入新回合。

### 4.3 Memory 放置方式（Where & Why）
`ContextManager.build_messages()` 严格按以下顺序组装发送给 LLM 的 `messages` 数组：

```text
[0]      role="system"     -> Static System Prompt（固定指令，最大化前缀复用）
[1]      role="system"     -> [Session Memory | session_id=...]（可选：仅在存在摘要或待办时插入）
                              ├── Conversation Summary (earlier turns)
                              └── Current Session Todos
[2..k]   user / assistant(tool_calls) / tool / assistant
                           -> 最近 N 个完整 Turn（短期情景记忆）
[tail]   user / assistant(tool_calls) / tool ...
                           -> 当前活跃 Turn 的 Working Memory（最高近因注意力）
```

- **为什么放在静态 System Prompt 之后、近期对话之前？**
  - 静态规则置顶保证系统约束优先级与缓存前缀稳定；
  - 长期摘要与会话状态紧随其后作为背景锚点（若目标模型服务仅允许单条 `system` 消息，可开启 `ContextManager(merge_system_messages=True)` 自动合并至首条 `system`）；
  - 近期轮次与当前工具观测位于尾部，顺应 Transformer 的近因注意力（Recency Bias），避免背景记忆喧宾夺主。

### 4.4 Turn 原子级基础压缩机制（`ContextManager.maybe_compact`）
- **每次请求前复核预算** 包括首轮、工具返回后的下一步以及解析重试。默认总窗口为 `AGENT_MAX_CONTEXT_TOKENS=3000`，其中 `AGENT_RESERVED_OUTPUT_TOKENS=256` 用于预留回复空间。消息可用预算等于总窗口减去工具 Schema、工具选择设置和回复预留量。CLI 的 `/context` 可查看估算明细。
- **超出预算时的处理** 先按整轮压缩历史，必要时缩短摘要。若仍超出预算，在发送给模型的副本中按从旧到新的顺序缩短工具结果，再缩短记忆展示。工具调用 ID、参数、配对关系和本轮用户原文保持完整。无法容纳必要内容时返回 `error` 并丢弃本轮更改，避免发送超预算请求。摘要请求本身超出预算时直接使用本地摘要。
- **估算范围** 中文字符约按 1 Token 计，其他字符约按每 4 个字符 1 Token 计。不同模型的实际分词结果可能有差异。预留量只用于本地检查，模型输出的实际长度由服务端决定。
- **关键工程不变量——按完整 Turn 切分与并行分组回放**：
  - 若把消息存为扁平数组并按索引硬切（如 `messages[-6:]`），极易切在 `assistant(tool_calls)` 和 `tool(result)` 之间，产生孤立 `tool` 消息导致真实 OpenAI 协议直接返回 HTTP 400 报错。
  - 本项目将历史建模为原子 `Turn` 列表，压缩时始终整轮淘汰较早的完整 `Turn`，从数据结构层面保证**绝对不会出现孤立 `tool` 消息**；同一步的并行工具调用在回放时还原为单条 `assistant(tool_calls=[...])` + 多条 `tool` 消息。
- **双模式摘要** 配置 `summarizer_llm` 时优先调用模型生成摘要，过滤推理标签。未配置、请求过长或摘要调用失败时使用本地摘要器，保留用户意图、工具入参、简短结果和结论，优先保留较新的完整记录。

---

## 5. 测试覆盖与合规验收矩阵

运行 `python -m pytest -v` 可执行 **106 项自动化测试**。测试使用脚本模型和模拟 HTTP 响应，无需真实密钥。

| 题目要求 | 对应测试文件与验证点 |
| :--- | :--- |
| 零 Agent 框架依赖（从零实现） | `tests/test_compliance.py::test_zero_agent_framework_imports_and_stdlib_only_runtime`（AST 扫描 `src/mini_agent`、`main.py`、`demo.py` 全仓 `import`，禁用 `langgraph`/`openhands`/`openclaw`/`pi` 等框架，证明仅用 Python 标准库） |
| 严禁硬编码 API Key | `tests/test_compliance.py::test_no_hardcoded_api_keys_anywhere_in_repo`（多模式正则扫描代码、文档、配置文件及 `.env.example`，覆盖 `sk-`/`sk-proj-`/`sk-ant-`/`AIza`/`ghp_`/`xox*-`） |
| 4 步 Agent Loop（直接回复 + 单/多步工具） | `tests/test_agent_loop.py::test_direct_reply_without_tools`, `test_multi_step_tool_loop_weather_and_todo` |
| 至少 3 个工具 + 注册机制 + Schema 校验 | `tests/test_tools.py`（4 个工具注册、Schema 校验、可选 `None` 参数安全归一、AST 计算器防注入与复数/溢出/4096-bit 防 DoS、Mock 搜索、天气、待办隔离与预填充 ID 防碰撞） |
| LLM 输出解析（思考 / 工具 / 答案） | `tests/test_parser.py`（原生 `tool_calls`、`reasoning_content`、`<thought>`/前置 `</think>`/未闭合 `<think>` 拦截、严格 fenced JSON 防正文误劫持、ReAct 缺 `Action Input` 拦截与代码块剥离、`final_answer: null` 拦截、UUID 防 ID 碰撞） |
| 多窗口 Session 隔离（窗口 1 vs 窗口 2） | `tests/test_agent_loop.py::test_window1_and_window2_strict_session_isolation_and_followups`, `tests/test_session.py`（`session_id` 规范化、非 ASCII/大小写变体哈希防文件名碰撞、原子写盘） |
| 纯对话追问 & 带工具追问 & 状态记忆 | `tests/test_agent_loop.py::test_window1_and_window2_strict_session_isolation_and_followups`, `test_intra_turn_prefix_stability_on_state_mutation` |
| 最大轮次限制 | `tests/test_agent_loop.py::test_max_iterations_guard_prevents_infinite_loop`, `test_max_iterations_fallback_includes_tool_output_preview` |
| Context 过长压缩 + 不破坏工具对 | `tests/test_context.py`（迭代缩减 `keep_count` 至预算达标、整行裁剪、工具结果预览、open 待办优先、`merge_system_messages`、并行工具成组回放）、`tests/test_agent_loop.py::test_automatic_compaction_and_jsonl_trace_logging` |
| 基本异常处理 & 回滚 & 解析自修复 & Trace 日志 | `tests/test_agent_loop.py::test_parse_error_self_repair_and_tool_error_recovery`, `test_mid_turn_failure_rolls_back_state_and_compaction`, `test_parse_error_retry_preserves_alternating_roles`, `test_normalized_session_id_matches_trace_and_unwritable_trace_log_safe` |
| OpenAI HTTP 协议、配置校验与 CLI 命令 | `tests/test_compliance.py::test_openai_compatible_client_contract_and_error_handling`, `test_openai_client_validation_retries_http_exception_and_malformed_payloads`, `test_agent_config_validation_and_dotenv_inline_comments`, `test_cli_slash_commands_multi_window_flow` |
| 正文中的工具示例及不完整协议 | `tests/test_parser.py`、`tests/test_agent_loop.py::test_explaining_an_action_does_not_mutate_todos` |
| 上下文预算及超限回滚 | `tests/test_context.py`、`tests/test_agent_loop.py`，覆盖首轮长输入、连续多工具、解析重试、超长待办和摘要降级 |
| 天气错误及保存失败 | `tests/test_agent_loop.py`、`tests/test_compliance.py`，验证错误记录、文件替换失败、重试及 CLI 命令 |
| 在线模式自动验收 | `tests/test_demo.py`，覆盖工具缺失、错误答案、窗口串扰以及脚本退出码 |

<a id="live-full"></a>

### 5.1 四轮真实模型演示（`python demo.py --live-full`）

2026 年 12 月 15 日通过本地配置的 `deepseek-flash` API 实测，**4/4 轮通过**。脚本只提供用户问题，工具选择、调用参数和回答均由远端模型生成。天气使用内置样例，搜索使用本地知识库，待办和计算器在本机执行。每次启动演示都会创建新的内存会话。

| 轮次 | 窗口与任务 | 实际工具调用 | 验收结果 | 耗时 | Token |
| --- | --- | --- | --- | ---: | ---: |
| 1 | 窗口 1，查上海天气，下雨时记带伞待办 | 先执行 `weather`，再执行 `todo(add)` | 查询到小雨，新增「带伞出门」 | 1.89 秒 | 3,232 |
| 2 | 窗口 2，搜索模板，写云帆项目周报 | 同一步请求 `search` 和 `todo(add)` | 找到周报模板，新增「周五交周报」 | 2.31 秒 | 2,485 |
| 3 | 窗口 1，追问雨天往返通勤时间 | `calculator` | 复述「带伞出门」，用第一轮的数字算出 `(35 + 20) * 2 = 110` 分钟 | 1.31 秒 | 2,950 |
| 4 | 窗口 2，将上一轮周报压缩成一句话 | 无 | 保留项目名称、登录改版和灰度发布计划 | 0.57 秒 | 1,506 |

第四轮模型原文为「云帆项目本周完成登录改版，下周计划推进灰度发布。」

本次共 8 次模型决策，5 次工具调用，合计 6.08 秒。API 报告输入 9,378 Token，输出 795 Token，共 10,173 Token。模型生成的措辞、调用次数和用量可能随运行变化。四轮验收会检查待办标题、搜索是否命中、计算结果、周报关键词以及最后一轮是否直接回复。

### 5.2 三轮快速验证（`python demo.py --live`）

当前脚本检查每轮是否完成、上海天气查询是否成功、两个窗口是否各自保存一条不同的待办，以及最后一轮是否只复述窗口 1 的待办标题。计算器输出和最终答案均须包含正确结果 `110`。

以下为增加自动验收前保留的三轮真实远端运行记录。

| 轮次 / 窗口 | 状态 | 总耗时 | 真实 Token 消耗 | 实测验证点 |
| :--- | :---: | :---: | :---: | :--- |
| `window_1` 第 1 轮 | `completed` | `2977.8ms` | `3482 (in=3147, out=335)` | 自主多步链式推理：先调 `weather("上海")` → 依据小雨结果调 `todo(add)` → 汇总回复；成功提取原生 `reasoning_content` |
| `window_2` 第 1 轮 | `completed` | `2802.1ms` | `2209 (in=1925, out=284)` | 独立窗口写入 `window_2` 专属待办 `#1` 并生成周报大纲，与 `window_1` 完全隔离 |
| `window_1` 第 2 轮 | `completed` | `1548.3ms` | `3120 (in=2947, out=173)` | Turn-Start Memory 召回命中 + **单步并行双工具调用** `['todo', 'calculator']`（仅返回 `window_1` 待办，计算 `(35 + 20) * 2 = 110`） |

> **真实与 Mock 边界说明**：`demo.py --live` 与 `main.py` 中的 **LLM 推理决策、`calculator` 计算、`todo` 与多 Session 状态隔离**均为真实运行；`weather` 与 `search` 使用内置可控 Mock 数据（题目允许 `search（可 mock）` 且可注入自定义外部数据源），避免因第三方免费天气/搜索接口波动影响演示稳定性。

---

## 6. 架构设计题（同步收录）

本仓库除核心代码 `MiniAgent` 外，还同步收录了 [`架构设计题/`](架构设计题/) 目录下的两份架构设计方案及可运行验证原型，方便在一处集中审阅。

### 6.1 第 7 题：硬件主板语音流接入与 ASR 会话设计（含可运行原型）

- **完整方案文档**：[第7题_硬件主板语音流接入与ASR会话设计.md](架构设计题/第7题_语音流接入与ASR会话/第7题_硬件主板语音流接入与ASR会话设计.md)
- **核心配图**：[系统架构图](架构设计题/第7题_语音流接入与ASR会话/images/01_architecture.png) · [音频帧与乱序重组](架构设计题/第7题_语音流接入与ASR会话/images/02_frame_reordering.jpg) · [断网重连重传分区](架构设计题/第7题_语音流接入与ASR会话/images/03_reconnect_zones.png)
- **可运行验证原型**：[prototype/README.md](架构设计题/第7题_语音流接入与ASR会话/prototype/README.md)

**方案核心要点**：
1. **数据流与控制面分离**：音频流仅在内存定长缓冲中流转、不逐帧写库；设备鉴权、单设备占槽、最终识别文本与播报投递记录落库保证一致性。
2. **安全鉴权与无感续期**：HMAC-SHA256 开机换取短期 JWT（支持无电池主板 `CLOCK_SKEW` 校时与 `(deviceId, nonce)` 防重放），WebSocket 长连接支持 `AUTH_REFRESH` 原地续期、说话中途不踢断。
3. **40 字节二进制音频帧与有序重组**：以 `Pending[W]` 定长乱序窗 + `RingBuffer[B]` 有界环形队列实现均摊 $O(1)$ 排序入队、`missingRanges` 精准催补与 `rwnd` 背压限速。
4. **断网重连防重复识别与单设备互斥**：重连后由原节点递增 `epoch` 拦截旧连接幽灵包，按服务端 `nextSeq` 续传绝不重复送 ASR；数据库 `device_slot` 槽位表配合 `owner_version` 与 `(device_id, request_id)` 唯一索引保证同一设备并发互斥与重试幂等。
5. **端到端止损与单机原型验证**：针对已有对话服务是否支持幂等键明确给出重试 / `UNKNOWN` 止损边界；配套 FastAPI / WebSocket 原型与零依赖三栏可视化演示台可通过以下命令独立运行（**21 项本地 HTTP/WS 自动化测试全部通过**）：

```bash
cd "架构设计题/第7题_语音流接入与ASR会话/prototype"
python -m pip install -r requirements.txt
python -m pytest                                                      # 运行 21 项原型验收测试
python -m uvicorn voice_gateway.app:app --host 127.0.0.1 --port 8000  # 启动演示台：http://127.0.0.1:8000
```

> 说明：第 7 题原型独立隔离于 `架构设计题/第7题_语音流接入与ASR会话/prototype/`（含独立 `pytest.ini` 与 `requirements.txt`），不影响根目录 `MiniAgent` 核心运行时的零第三方依赖约束。

### 6.2 附加题：Agent Harness 架构设计笔试题解答（5 大模块）

- **完整作答文档**：[附加：Agent harness架构设计题解答.md](架构设计题/附加：Agent%20harness架构设计题解答.md)

| 模块 | 选题方向 | 核心设计要点 |
| :--- | :--- | :--- |
| **模块一：Context / Performance** | 200 轮长会话 Context 压缩与流畅度保障 | 前置纯代码瘦身（工具输出外置 + 版本差异保留）→ 三段式结构化摘要 → 双水位触发保 Prefix/KV Cache → Turn 原子切分 + 历史原文检索兜底 |
| **模块二：Memory** | 熟悉半个月后重问问题的 Memory 召回 | 检索前意图与记忆类型判别 → 多路召回 + 时间衰减 + 同条件范围去冲突（用户当前条件优先）→ 分场景自然融入回复 |
| **模块三：Task** | 长程任务防忘目标方案对比与落地 | 对比动态 Todo 清单、规划执行分离、主从多 Agent 上下文隔离、客观校验纠偏四类方案，并给出带目标版本号与完成证据的组合落地框架 |
| **模块四：Tool / Session Runtime** | `busy` 状态下新消息与异步工具事件处理 | 单会话唯一状态写入者 + 高优取消通道 + 按 `runId + toolCallId` 去重并区分“已取消”与“结果待核实” + 安全节点配对校验与用户意图分流 |
| **模块五：Agent Runtime 架构对比** | Claude Code 工具输出 vs 国内 GLM/豆包 OpenAI 兼容接口 | 明确拆分「底层模型接口协议（Anthropic Messages 内容块 vs OpenAI `tool_calls`/`role="tool"`）」与「客户端运行时加工」两层并对比优缺点 |

---

## 7. AI 协作记录

完整的 Vibe Coding Prompt 演化过程、关键设计反例审查与问题解决记录详见：[docs/ai_prompt_and_troubleshooting_log.md](docs/ai_prompt_and_troubleshooting_log.md)。
