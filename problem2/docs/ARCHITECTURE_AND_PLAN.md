# Mini Code Agent 架构设计与 5 层实施路线图

> 本文档是 `problem2`（Mini Code Agent）的权威架构设计书与分阶段实施指南，可直接交给编码助手（如 Codex）按层逐步实现与提交。
> 题目原始需求参见 [Written test.md](../../Written%20test.md)。

---

## 1. 硬性约束与工程红线

1. **技术栈**：Python 3.10+，必须使用 `uv` 管理依赖与虚拟环境（配置文件见 `problem2/pyproject.toml`），使用 **Pydantic v2** 做数据建模与参数校验，使用 `pytest` + `pytest-asyncio` 做自动化测试。
2. **框架限制**：
   - 允许使用厂商官方 SDK（`openai`、`anthropic`、`google-genai`）或 `httpx`，以及通用库（`typer`/`rich`/`pydantic`/`pytest`）。
   - **严禁**使用现成 Agent 框架（LangChain、LangGraph、PI Agent 等）实现 Agent 循环或工具调度。
   - **严禁**复制开源 Code Agent 核心代码（aider、OpenHands、OpenCode、Cline 等）。
   - Agent 双层循环、内部消息抽象、多协议翻译、Retry 与容错逻辑必须从零手写。
3. **安全与脱敏**：API Key 必须通过环境变量或配置文件加载，**严禁硬编码**，且**严禁出现在终端输出或本地日志文件中**。
4. **可测性**：评审会在**无 API Key** 的环境下执行 `uv run pytest`，所有核心测试必须通过 `MockProvider` 一键通过。
5. **Git 提交规范**：
   - 严禁直接提交到 `main` 分支（在当前候选人分支开发）。
   - 按本路线图的 5 层演进顺序分批提交，**保留完整 commit 历史，严禁 squash 成单个 commit**。

---

## 2. 已拍板的核心架构决策（ADR）

实施过程中**必须严格遵守**以下 5 项已确定的设计决策，不得擅自更改策略：

### ADR-1：中断取消（Ctrl+C）与会话历史合法性 —— **补全占位策略（方案 A）**
- **多工具执行中途取消**：若模型单次发出 $N$ 个 `tool_use`，执行完 $k$ 个后被用户按下 `Ctrl+C`（或进程异常中断），必须**保留前 $k$ 个已执行的真实 `ToolResultBlock`**（确保模型感知真实的磁盘/命令副作用），并为剩余未执行的 $N - k$ 个调用自动补齐占位结果：`ToolResultBlock(status="cancelled", is_error=True, content="Cancelled by user before execution.")`。
- **流式输出中途取消**：若在流式输出 `assistant` 文本阶段收到取消信号，保留已输出的部分文本并追加 `[cancelled by user]` 标记（`Message.status = "interrupted"`），同时丢弃未拼接完整的半截 `tool_use` 分片，防止产生没有对应 `tool_result` 的孤立调用。
- **双段退出交互**：执行期间第 1 次 `Ctrl+C` 仅取消当前轮次并回到输入提示符，不退出程序；在空闲输入提示符下，或短时间（如 1.5 秒内）连按 2 次 `Ctrl+C` 才退出程序。

### ADR-2：模型把工具调用写进纯文本 —— **兜底解析 + 正常校验与确认（方案 B）**
- 当模型未走原生 Tool Calling 通道，但在普通文本中输出了结构化的工具调用 JSON（例如 fenced ` ```json ` 块或独立 JSON 对象，包含已知已注册工具名 `name` 与 `arguments`/`input`）时：
  1. 触发兜底解析器提取调用，并赋予唯一 `call_id`；
  2. 为防止误把普通示例 JSON 当命令执行，必须要求 `name` 命中已注册工具名且具备明确工具调用结构；
  3. 解析成功后，规范化写入该条 `assistant` 消息的 `ToolUseBlock`（标记 `source="text_fallback"`），然后走与原生调用**完全一致**的流程：**Pydantic 参数校验 → 危险操作 `y/n` 确认 → 沙箱执行 → 回填 `ToolResultBlock`**；
  4. 规范化写入 `ToolUseBlock` 可保证后续回填的 `ToolResultBlock` 在 OpenAI / Anthropic 协议翻译时严格 1:1 配对，不触发 API 400 错误。

### ADR-3：上下文溢出与压缩 —— **两级混合压缩 + 优先保留最新 3 轮对话（方案 A 强化版）**
- **源头截断**：单次工具输出超过上限（默认如 200 行或 12KB，可配置）时自动截断，并附带明确提示：`[输出已截断，共 N 行，可使用 read_file 指定行号范围继续读取]`。
- **两级压缩触发**：每次请求 LLM 前估算 token 数，超过上下文窗口阈值（默认 80%）时按以下两级执行：
  1. **Level 1（轻量工具结果折叠，零额外 LLM 成本）**：优先折叠较早轮次中体积过大的 `ToolResultBlock` 正文（保留工具名、关键参数摘要、执行状态与截断提示），且**必须在折叠后的 `content` 文本中显式写入模型可见的压缩标记与重新读取提示**（`[<tool_name> <status> | compacted]` 与 `[Earlier tool output compacted; re-run tool if full content is needed]`），不能仅设置内部布尔字段 `compacted=True`（Provider 翻译时不透传内部元数据，否则模型会误以为原文只有折叠后的预览片段），同时不破坏 `tool_use` / `tool_result` 配对。
  2. **Level 2（调用 LLM 生成结构化摘要，优先保留最新 3 轮完整对话）**：
     - 若 Level 1 后仍超出阈值，按「用户对话轮次（User Turn，每轮包含该轮内全部完整的 `AtomicUnit`）」切分历史；
     - **先保留最新 3 轮完整对话**。每次压缩后复算 token。若仍超阈值，复用 Level 1 折叠最近 3 轮的工具结果，再复用 Level 2 精简摘要。若最近 3 轮本身超出整个窗口，可原位总结已结束轮次的纯文本回复，保留用户原文和当前轮，不删除轮次或拆分工具组。每次请求最多额外精简 3 次，只有 token 数下降才接受结果。
     - 将更早的完整轮次交由当前 Provider（测试时可由 `MockProvider` 返回预设摘要，或提供确定性兜底摘要）压缩为结构化摘要消息，摘要中必须保留三类关键信息：
       - 用户原始任务目标；
       - 已经创建/修改过的文件列表及主要改动；
       - 尚未完成的事项与关键错误线索。
- **原子组不变量与协议合法性校验**：
  - 所有截断/压缩边界只能落在完整的 `AtomicUnit`（`[assistant(含 N 个 tool_use), tool_results(对应 N 个 tool_result)]` 或纯文本问答）之间，**绝不允许从一组工具调用与结果中间切断**；
  - 每次发往 Provider 前必须经过 `sanitize_history()` 校验，确保每个 `tool_use` 都有对应 `tool_result`、无孤立 `tool_result`、且满足 Anthropic 严格的 role 交替规范。

### ADR-4：并发与取消模型 —— **全 `asyncio` 异步架构（方案 A）**
- 核心主循环、Provider 流式接口（`AsyncIterator[StreamEvent]`）、Retry 退避等待、`run_shell` 子进程执行（`asyncio.create_subprocess_shell`）与 `Ctrl+C` 信号取消（`asyncio.Event`）统一构建在 `asyncio` 上。
- 终端阻塞式输入与 `y/n` 确认通过 `asyncio.to_thread` 或异步安全封装接入，避免阻塞事件循环与信号回调。

### ADR-5：第 3.1 节“暗题”处理 —— **当前暂不做额外干预**
- 单轮任务循环当前仅以默认最大步数（`max_steps = 30`，可配置）作为步数上限，超限后停止并告知用户；第 4.3 节明确要求的**死循环检测**正常实现。
- 题目 3.1 节提到的“还有另外一种情形”暂不引入额外的自动干预逻辑（如 Token 硬预算熔断等），仅在架构中保留扩展挂点，留待后续迭代。

---

## 3. 核心架构设计

### 3.1 核心控制流：双层嵌套循环 + 3 个生产挂点

Mini Code Agent 的本质是一个「**外层无限多轮 REPL + 内层有界工具调用循环 + 统一内部消息列表**」，所有生产级能力均挂载在固定扩展点上：

```text
[外层循环: async while True (多轮 REPL)]
  ├── 读取用户输入（空闲按 Ctrl+C 退出；/exit /model 等斜杠命令）
  ├── 追加 UserMessage 到 history（并增量落盘）
  └── [内层循环: for step in range(1, max_steps + 1)]
        ├── 【挂点 1: Pre-LLM】
        │     └── ContextManager.prepare(history)
        │           ├── 估算 Token -> 超阈值执行 Level 1 折叠 / Level 2 LLM 压缩（保留最新 3 轮）
        │           └── sanitize_history() 保证协议合法性
        ├── 调用 Provider.stream(messages, tools, cancel_event)
        │     ├── 429/5xx/Timeout 指数退避重试；400/401 直接报错
        │     ├── 流式打印 TextDelta + 拼接分片 tool_calls
        │     └── 响应 `cancel_event`（半途取消保留文本 + [cancelled by user]）
        ├── 若无原生 tool_calls -> 执行 ADR-2 纯文本工具调用兜底解析
        ├── 若仍无工具调用 -> 追加 AssistantMessage，跳出内层循环（本轮完成）
        ├── 【挂点 2: Pre-Tool】
        │     ├── LoopDetector 检测同参重复 / 乒乓循环（A->B->A->B）-> 注入纠偏或询问用户
        │     └── 逐个执行 tool_calls（捕获 cancel_event，按 ADR-1 为剩余调用补 cancelled）
        │           ├── JSON 解析（兼容 max_tokens 截断报错）
        │           ├── ToolRegistry 查找 + Pydantic 参数校验（失败转为 ToolResult(is_error=True)）
        │           ├── 危险操作（write_file/edit_file/run_shell）展示 diff/命令并 y/n 确认（--yes 跳过，拒绝回填 rejected）
        │           ├── 沙箱路径校验 / run_shell 超时与进程树清理
        │           └── 单工具输出超长截断 + 行号提示
        └── 追加 ToolResultsMessage 到 history（每步增量落盘 JSONL）
  └── 【挂点 3: Post-Turn】
        ├── 展示本轮 input/output token 用量
        └── 持久化会话元数据 & 写脱敏日志
```

### 3.2 目标目录结构

```text
problem2/
├── pyproject.toml
├── README.md
├── .env.example
├── docs/
│   └── ARCHITECTURE_AND_PLAN.md      # 本文档
├── src/mini_agent/
│   ├── __init__.py
│   ├── cli.py                        # Typer 入口、外层 REPL、双次 Ctrl+C 信号调度、/model /exit 命令
│   ├── config.py                     # Pydantic Settings 配置加载与模型 Profile 管理
│   ├── schema/
│   │   ├── __init__.py
│   │   ├── message.py                # Canonical Message / ContentBlock / TokenUsage / AtomicUnit
│   │   └── events.py                 # StreamEvent（TextDelta / ToolCallDelta / ToolCallReady / MessageDone）
│   ├── providers/
│   │   ├── __init__.py
│   │   ├── base.py                   # BaseProvider Protocol + 异常层级（Retryable / NonRetryable）
│   │   ├── retry.py                  # 指数退避 + Jitter 异步重试包装器
│   │   ├── openai_provider.py        # OpenAI Chat Completions 兼容协议适配器
│   │   ├── anthropic_provider.py     # Anthropic Messages API 协议适配器
│   │   └── mock_provider.py          # 脚本化回放 MockProvider（无 API Key 测试核心）
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── base.py                   # BaseTool（绑定 Pydantic InputModel）+ ToolRegistry
│   │   ├── sandbox.py                # 严格工作目录沙箱（realpath/symlink 逃逸防护）
│   │   ├── fs_tools.py               # list_files / read_file / write_file / edit_file / grep
│   │   └── shell_tool.py             # run_shell（超时 + 跨平台进程树清理）
│   ├── context/
│   │   ├── __init__.py
│   │   ├── compactor.py              # Token 估算 + 两级压缩（二级保留最新 3 轮）+ sanitize_history
│   │   └── session.py                # JSONL 追加持久化 + --resume + reconcile_session 崩溃修复
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── loop.py                   # AgentRunner 异步内层循环、取消协调、确认回调
│   │   ├── parser.py                 # 异常输出容错（截断 JSON、Pydantic 校验报错、ADR-2 文本工具提取）
│   │   └── guardrails.py             # LoopDetector（同参重复 + 周期 2/3 乒乓循环检测）
│   └── observability/
│       ├── __init__.py
│       ├── logger.py                 # SecretMasker 脱敏器 + 本地全量请求/响应 JSONL 日志
│       └── renderer.py               # Rich 终端流式输出、工具调用/结果摘要、Diff 与 Token 统计展示
└── tests/
    ├── test_kernel_loop.py           # Layer 1: 内部消息、MockProvider、双层循环、多工具回填、max_steps
    ├── test_providers.py             # Layer 2: OpenAI/Anthropic 协议翻译、流式分片拼接、重试、日志脱敏
    ├── test_tools_and_sandbox.py     # Layer 3: 沙箱逃逸（../、绝对路径、symlink）、6 工具、edit_file 边界、确认拒绝
    ├── test_context_compaction.py    # Layer 4A: 工具输出截断、两级压缩、最新 3 轮保留、工具组中间切断合法性
    ├── test_interrupt_and_resume.py  # Layer 4B: Ctrl+C 中途取消（3 选 1 补 2）、进程树强杀、崩溃 JSONL 修复恢复
    ├── test_fault_tolerance.py       # Layer 4C: 截断 JSON、幻觉工具、Pydantic 校验、纯文本兜底解析、死循环与乒乓检测
    └── test_bonus_features.py        # Layer 5: /model 跨协议切换、CRLF/BOM/非 UTF-8 edit_file、Prompt Injection 防护
```

### 3.3 核心内部数据模型约定（`schema/message.py`）

采用**结构化 ContentBlock 模型**作为唯一内部真相源（Single Source of Truth），便于向 OpenAI 与 Anthropic 双向无损翻译：

- `TextBlock`: `type="text"`, `text: str`
- `ToolUseBlock`: `type="tool_use"`, `call_id: str`, `name: str`, `raw_arguments: str`, `parsed_args: dict[str, Any] | None = None`, `source: Literal["native", "text_fallback"] = "native"`
- `ToolResultBlock`: `type="tool_result"`, `call_id: str`, `name: str`, `content: str`, `is_error: bool = False`, `status: Literal["ok", "error", "rejected", "cancelled"] = "ok"`, `truncated: bool = False`, `compacted: bool = False`
- `Message`:
  - `id: str`
  - `role: Literal["system", "user", "assistant"]`
  - `blocks: list[TextBlock | ToolUseBlock | ToolResultBlock]`
  - `status: Literal["complete", "interrupted", "truncated"] = "complete"`
  - `finish_reason: str | None = None`
  - `usage: TokenUsage | None = None`
  - `timestamp: datetime`
- **结构约定**：
  - `ToolUseBlock` 仅出现在 `role="assistant"` 消息中；
  - 对应的 `ToolResultBlock` 集合放在紧随其后的 `role="user"`（或内部标记 `is_tool_result_turn=True` 的 `user`）消息中；
  - **OpenAI 翻译**：将 `assistant.ToolUseBlock` 映射为 `tool_calls`，将紧随消息中的每个 `ToolResultBlock` 展开为独立的 `{"role": "tool", "tool_call_id": ..., "content": ...}`；
  - **Anthropic 翻译**：直接映射为 `tool_use` / `tool_result` content blocks，并合并相邻同 `role` 消息以保证严格 `user`/`assistant` 交替。

---

## 4. 5 层演进实施路线

> **执行原则**：严格按 Layer 1 → Layer 5 顺序逐层开发。每完成一层，必须先运行 `uv run pytest` 确保全部测试通过，再创建一个语义清晰的 Git Commit，然后进入下一层。

---

### Layer 1：最小可跑内核（MVP Kernel）

- **目标**：不依赖任何真实 API Key，跑通「用户输入 → 模型调用工具（支持单轮多个）→ 回填结果 → 最终回复 → 多轮连续对话」的完整异步内核。
- **新建/修改文件**：
  - `src/mini_agent/schema/message.py`
  - `src/mini_agent/schema/events.py`
  - `src/mini_agent/providers/base.py`
  - `src/mini_agent/providers/mock_provider.py`
  - `src/mini_agent/tools/base.py`
  - `src/mini_agent/agent/loop.py`
  - `src/mini_agent/cli.py`（最小可启动 REPL 骨架）
  - `tests/test_kernel_loop.py`
- **实现要点**：
  1. 定义 Pydantic v2 的内部消息模型与流式事件模型（`TextDelta`、`ToolCallDelta`、`ToolCallReady`、`MessageDone`）。
  2. 定义异步 `BaseProvider` 接口：`async def stream(self, messages, tools, cancel_event) -> AsyncIterator[StreamEvent]`，以及 `ProviderError` / `RetryableProviderError` / `NonRetryableProviderError`。
  3. 实现 `MockProvider`，支持按脚本预设多步响应（纯文本流、分片工具调用、单轮多工具调用、自定义 `finish_reason`、注入异常）。
  4. 定义 `BaseTool`（通过 `args_model: type[BaseModel]` 自动导出 OpenAI/Anthropic 通用 `ToolSpec` JSON Schema）与 `ToolRegistry`。
  5. 实现异步 `AgentRunner` 内层循环，预留 Pre-LLM / Pre-Tool / Post-Turn 挂点；默认 `max_steps=30`（可配置）。
- **验收标准**：`uv run pytest tests/test_kernel_loop.py` 全绿，覆盖单轮文本、单轮多工具调用回填、多轮对话上下文保持、超过 `max_steps` 正常停止并提示用户。
- **建议 Commit**：`feat(kernel): implement canonical message schema, async agent loop, and mock provider`

---

### Layer 2：双协议模型接入、流式拼接、错误重试与脱敏可观测性

- **目标**：接入 OpenAI Chat Completions 兼容协议与 Anthropic Messages API 两种不同协议，打通配置化、流式分片拼接、指数退避重试、Rich 终端回显与脱敏本地日志。
- **新建/修改文件**：
  - `src/mini_agent/config.py`
  - `src/mini_agent/providers/retry.py`
  - `src/mini_agent/providers/openai_provider.py`
  - `src/mini_agent/providers/anthropic_provider.py`
  - `src/mini_agent/observability/logger.py`
  - `src/mini_agent/observability/renderer.py`
  - `tests/test_providers.py`
- **实现要点**：
  1. `config.py`：支持环境变量（`.env`）和配置文件加载 `provider`、`model`、`api_key`、`base_url`、`max_steps`、`context_window` 等；禁止硬编码密钥。
  2. `openai_provider.py`：基于 `openai.AsyncOpenAI` 实现流式读取，正确按 `index` 累加拼接分片的 `tool_calls` 参数 JSON，兼容 DeepSeek/Qwen/Kimi/Ollama（通过 `base_url`）。
  3. `anthropic_provider.py`：基于 `anthropic.AsyncAnthropic` 实现 Messages API 流式读取，处理 `content_block_start` / `input_json_delta` / `content_block_stop` 分片拼接，以及 `system` 提取和同 role 合并。
  4. `retry.py`：统一包装 Provider 调用，对 `429`、`5xx`、超时及网络错误执行指数退避重试（含最大重试次数与 jitter）；对 `400`、`401`、`403` 立即抛出清晰可读的错误，不重试。
  5. `observability/logger.py`：每次完整请求和响应落盘到本地 JSONL 日志文件，所有日志文本在写入前必须经过 `SecretMasker` 替换掉配置中的所有 API Key（含环境变量值及常见 `sk-`/`sk-ant-` 前缀）。
  6. `observability/renderer.py`：终端区分打印流式文本、工具调用（工具名+主要参数）、工具结果摘要，以及每轮结束后的 `input/output` token 用量。
- **验收标准**：`uv run pytest tests/test_providers.py` 全绿，覆盖 OpenAI/Anthropic 双向消息翻译、流式分片拼接、429/5xx 指数退避重试、400/401 不重试直接报错、日志 API Key 脱敏校验。
- **建议 Commit**：`feat(providers): add OpenAI/Anthropic streaming adapters, retry policy, and masked logging`

---

### Layer 3：6 大工具集、严格沙箱与危险操作确认

- **目标**：实现全部 6 个必备本地工具、不可逃逸的工作目录沙箱，以及危险操作 `y/n` 交互确认（含拒绝回填机制）。
- **新建/修改文件**：
  - `src/mini_agent/tools/sandbox.py`
  - `src/mini_agent/tools/fs_tools.py`
  - `src/mini_agent/tools/shell_tool.py`
  - `tests/test_tools_and_sandbox.py`
- **实现要点**：
  1. `sandbox.py`：所有路径操作统一通过 `WorkspaceSandbox.resolve_path(user_path)` 校验：
     - 拒绝 `../` 越界、拒绝工作目录外的绝对路径；
     - 使用 `os.path.realpath` / `Path.resolve()` 防护**符号链接（symlink）逃逸**，包括新建文件时父目录链中包含指向工作区外 symlink 的场景。
  2. 6 个工具（均使用 Pydantic 定义严格参数模型）：
     - `list_files`：列目录或按 glob 匹配，默认忽略 `.git`、`node_modules`、`__pycache__`、`.venv` 等。
     - `read_file`：支持 `start_line` / `end_line` 范围读取，输出带行号；集成单工具输出长度上限与截断提示。
     - `write_file`：创建或覆盖文件，父目录不存在自动创建。
     - `edit_file`：`old_string` → `new_string` 精确唯一替换；`old_string` 未找到或匹配到多处时返回明确错误说明原因，不修改原文件。
     - `grep`：工作目录内正则搜索，忽略 `.git`/`node_modules` 等，返回 `filepath:line_no: line`。
     - `run_shell`：异步执行命令，默认超时 60s，返回 `exit_code`、`stdout`、`stderr`（受输出长度截断保护）。
  3. 危险操作确认：`write_file`、`edit_file`、`run_shell` 执行前通过确认回调在终端展示即将执行的命令或 unified diff，提示 `y/n`；支持 CLI `--yes` 跳过确认；用户拒绝时回填 `ToolResultBlock(status="rejected", is_error=True, content="User rejected this operation.")`，**不中断会话**。
- **验收标准**：`uv run pytest tests/test_tools_and_sandbox.py` 全绿，重点覆盖沙箱逃逸（`../`、绝对路径、symlink 文件、symlink 父目录）、`edit_file` 全边界（0 匹配、多匹配、成功替换）、用户拒绝确认后模型继续对话。
- **建议 Commit**：`feat(tools): implement sandboxed workspace tools and dangerous-action confirmation`

---

### Layer 4：生产级三大核心模块（4A / 4B / 4C）

建议拆分为 **3 个独立 Commit**（4A、4B、4C 各一个），使提交历史清晰映射题目第 4 节的三道必做题：

#### Layer 4A：上下文溢出与压缩后消息序列合法性
- **新建/修改文件**：
  - `src/mini_agent/context/compactor.py`
  - 挂接到 `src/mini_agent/agent/loop.py`（Pre-LLM 挂点）
  - `tests/test_context_compaction.py`
- **实现要点**：
  1. 实现统一单工具输出截断器（含总行数统计与“可用行号范围继续读取”提示）。
  2. 实现 Token 估算器与两级压缩管道（严格落实 **ADR-3**）：
     - 超 80% 窗口先做 Level 1 早期工具结果折叠，并在 `content` 中显式注入模型可见的压缩告知（`| compacted` + `[Earlier tool output compacted; re-run tool if full content is needed]`），保证 OpenAI / Anthropic 两条协议的模型都能感知结果已被压缩；
     - 仍超限时做 Level 2 LLM 结构化摘要压缩（保留原始任务、已改文件、待办事项），并**优先保留最新的 3 轮完整对话，超限时按 ADR-3 复算和精简**。
  3. 实现 `split_into_atomic_units()` 与 `sanitize_history()`，确保任何切分点都不会把 `tool_use` 与对应的 `tool_result` 分开，并满足 OpenAI / Anthropic 双协议合法性。
- **验收标准**：`uv run pytest tests/test_context_compaction.py` 全绿，必须包含专项单测：**“预算截断点刚好落在包含多个 `tool_use`/`tool_result` 的工具调用组中间”**、**“二级压缩后优先保留最新 3 轮，复算超限时精简且关键信息留存”**、以及压缩结果同时通过 OpenAI 与 Anthropic 协议翻译校验。
- **建议 Commit**：`feat(context): add two-level context compaction preserving last 3 turns and tool-call atomicity`

#### Layer 4B：中断取消（Ctrl+C）、进程树清理与会话崩溃恢复
- **新建/修改文件**：
  - `src/mini_agent/context/session.py`
  - 更新 `src/mini_agent/tools/shell_tool.py`、`src/mini_agent/agent/loop.py`、`src/mini_agent/cli.py`
  - `tests/test_interrupt_and_resume.py`
- **实现要点**：
  1. 双段 `Ctrl+C` 信号调度：运行中按第 1 次触发 `cancel_event` 取消当前轮次并回到输入提示符；空闲时或短时间内连按 2 次退出程序。
  2. 跨平台子进程树强杀（支持 macOS/Linux 与 Windows，并在 README 中说明）：
     - POSIX（macOS/Linux）：`start_new_session=True` 创建独立进程组，超时或取消时通过 `os.killpg(pgid, SIGTERM)` → 宽限期后 `SIGKILL` 杀死整个进程树，不留孤儿进程；
     - Windows：`CREATE_NEW_PROCESS_GROUP`，终止时执行 `taskkill /T /F /PID <pid>`。
  3. 严格落实 **ADR-1**：3 个工具调用执行完 1 个被取消时，保留第 1 个结果并为剩余 2 个补写 `cancelled` 结果；流式文本输出半途取消保留已输出片段并打 `[cancelled by user]` 标记。
  4. `session.py`：每步/每轮增量写入 JSONL 到 `.sessions/<session_id>.jsonl`，支持 `--resume <session_id>`；加载时执行 `reconcile_session()` 自动修补因进程崩溃遗留的未配对 `tool_use`（补写中断结果）和非法末尾状态。
- **验收标准**：`uv run pytest tests/test_interrupt_and_resume.py` 全绿，覆盖：3 工具调用执行 1 个后取消、流式输出半途取消、`run_shell` 启动带子进程的长耗时命令被取消/超时后确认无残留孤儿进程、模拟工具执行中途崩溃的 JSONL 恢复后继续对话不报错。
- **建议 Commit**：`feat(runtime): add Ctrl+C cancellation, process-tree cleanup, and crash-safe JSONL session resume`

#### Layer 4C：Pydantic 模型异常输出容错与死循环检测
- **新建/修改文件**：
  - `src/mini_agent/agent/parser.py`
  - `src/mini_agent/agent/guardrails.py`
  - 挂接到 `src/mini_agent/agent/loop.py`（Pre-Tool 挂点）
  - `tests/test_fault_tolerance.py`
- **实现要点**：
  1. 非法 JSON 参数处理：识别 `json.JSONDecodeError`，结合 `finish_reason == "length"` / `stop_reason == "max_tokens"` 给出针对性错误回填（告知模型输出被截断，要求拆分参数或减少单次写入内容重试），程序绝不崩溃。
  2. 不存在工具与参数校验失败：检查 `ToolRegistry`，使用 Pydantic `args_model.model_validate` 捕获 `ValidationError`，格式化清晰错误原因作为 `ToolResultBlock(is_error=True)` 回填给模型自纠。
  3. 严格落实 **ADR-2**：`parser.py` 检测纯文本中的工具调用 JSON，严格匹配已注册工具名后规范化提取为 `ToolUseBlock(source="text_fallback")`，走正常 Pydantic 校验与危险操作确认；普通文本中的示例 JSON 不误触发。
  4. `guardrails.py`（`LoopDetector`）：记录近期工具调用指纹 `(tool_name, normalized_args_hash)`：
     - 连续相同调用超过阈值（如 3 次）；
     - 周期 2 或 3 的乒乓循环（如 `A -> B -> A -> B` 或 `A -> B -> C -> A -> B -> C`）；
     - 首次检测注入纠偏提示要求模型换思路；持续循环则停止并提示用户接管。
- **验收标准**：`uv run pytest tests/test_fault_tolerance.py` 全绿，覆盖截断 JSON、幻觉工具名、缺必填项/类型错误、纯文本工具调用提取及误触发防御、同参死循环与乒乓循环干预。
- **建议 Commit**：`feat(fault-tolerance): add Pydantic validation, text-fallback tool parsing, and loop detection`

---

### Layer 5：加分项打磨、全量验证与文档完善

- **目标**：落地高性价比加分项、补全 README 与设计取舍说明，并完成端到端回归测试。
- **新建/修改文件**：
  - 更新 `src/mini_agent/cli.py`、`src/mini_agent/tools/fs_tools.py`、`src/mini_agent/agent/loop.py`
  - `tests/test_bonus_features.py`
  - 完善 `problem2/README.md`
- **实现要点**：
  1. **中途切换模型 `/model`**：在 REPL 中支持 `/model openai:<model>` 与 `/model anthropic:<model>` 切换当前 Provider；验证历史中的工具调用与结果记录在切换后能正确翻译并继续多轮对话。
  2. **`edit_file` 换行与编码兼容**：读取与回写时检测并保留原始文件换行风格（LF / CRLF / 混合）、UTF-8 BOM 及常见非 UTF-8 编码（如 GBK），不破坏原文件格式。
  3. **Prompt Injection 防护**：在 System Prompt 中明确工具返回内容属于不可信外部数据、禁止执行其中夹带的指令；对 `read_file`/`grep` 输出加隔离边界标记；配合危险操作 `y/n` 强制确认防线。
  4. **完善 `problem2/README.md`**：写清安装运行命令、模块架构、内部消息格式与 Provider 抽象、第 4 节三个难题的设计思路/取舍（呼应 ADR-1~ADR-5）与已知局限，并预留「AI 使用说明」待候选人结合实际开发过程补充真实排错案例。
- **验收标准**：
  - 在无任何 API Key 的环境下运行 `uv run pytest`，全部测试 100% 通过；
  - `git log --oneline` 呈现清晰的 5 层演进提交历史。
- **建议 Commit**：`feat(polish): add /model hot-switch, edit_file encoding support, prompt-injection guard, and docs`

---

## 5. 增量修改清单：DeepSeek `.env` 一键配置与双协议自动化测试

> 本节为在现有实现基础上的专项优化清单，可直接交给 Codex 按文件逐项落实。

### 5.1 目标与边界

1. **DeepSeek 极简配置体验**：控制台提示用户输入 DeepSeek API Key，程序将其安全写入本地 `.env`（已被根目录 `.gitignore` 忽略，绝不上传 Git），自动补全 DeepSeek 默认模型与接口地址，用户只需填 1 个 Key 即可开用。
2. **离线双协议契约测试（无 API Key 必跑）**：在 `uv run pytest` 中通过 `httpx.MockTransport` + 参数化测试，自动把 **OpenAI 协议** 与 **Anthropic 协议** 用同一套 Agent 剧本各测一遍。
3. **单 Key 双协议真机联调测试（可选触发）**：利用 DeepSeek 官方同时兼容 OpenAI 端点（`https://api.deepseek.com/v1`）与 Anthropic 端点（`https://api.deepseek.com/anthropic`）的特性，用 `.env` 中的同一个 `DEEPSEEK_API_KEY` 同时实测两套协议；默认 `uv run pytest` 自动跳过，绝不影响无 Key 评审环境。
4. **测试防污染隔离**：保证本地生成真实 `problem2/.env` 后，离线 `uv run pytest` 依然完全不受本地 `.env` 影响，100% 确定性通过。

### 5.2 逐文件修改清单

#### 1. `problem2/src/mini_agent/config.py`
- **新增 DeepSeek Provider Preset**：
  - 将 `Settings.provider` 扩展为 `Literal["mock", "openai", "anthropic", "deepseek"] = "mock"`。
  - 当 `provider == "deepseek"` 时，在校验阶段自动补全未显式指定的默认值：
    - `model`: 默认 `"deepseek-chat"`（允许用户通过环境变量/`.env` 覆盖，如 `"deepseek-reasoner"`）
    - `base_url`: 默认 `"https://api.deepseek.com/v1"`（允许自定义覆盖）
    - `api_key`: 支持从 `MINI_AGENT_API_KEY` 或 `DEEPSEEK_API_KEY` 读取（与现有 `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` 逻辑一致）。
- **新增 `.env` 安全读写辅助函数**：
  - `save_deepseek_env(api_key: str, env_path: Path = Path(".env"), model: str | None = None) -> Path`：
    - 严禁写入 `.env.example` 等模板文件；
    - 对目标 `.env` 采用**按 Key 局部更新（upsert）**而非整文件覆写，保留用户已有的注释和其他环境变量；
    - 写入/更新：`MINI_AGENT_PROVIDER=deepseek`、`MINI_AGENT_BASE_URL=https://api.deepseek.com/v1`、`DEEPSEEK_API_KEY=<stripped_key>`；若原 `.env` 中未指定 `MINI_AGENT_MODEL`（或显式传入 `model`）则写入 `MINI_AGENT_MODEL=deepseek-chat`；若原 `.env` 中存在冲突的 `MINI_AGENT_API_KEY` 则同步清理或更新，避免旧 Key 覆盖新 Key；
    - 使用 `0o600` 权限 + 同目录临时文件 + `os.replace` 原子落盘（与 `logger.py` 安全标准一致）。
  - `needs_deepseek_setup(config_path: Path | None, env_path: Path = Path(".env")) -> bool`：
    - 当未传 `--config`、且环境变量和 `.env` 中均未显式配置 `MINI_AGENT_PROVIDER` 以及任何真实 API Key（`MINI_AGENT_API_KEY`/`OPENAI_API_KEY`/`ANTHROPIC_API_KEY`/`DEEPSEEK_API_KEY`）时返回 `True`。
  - `mask_key_preview(api_key: str) -> str`：返回安全脱敏预览（如 `sk-12...abcd`），仅用于控制台保存成功反馈。

#### 2. `problem2/src/mini_agent/cli.py`
- **Provider 路由**：
  - `open_provider(settings)` 中将 `settings.provider in ("openai", "deepseek")` 统一路由至 `OpenAIProvider`，复用现有 OpenAI 协议实现；
  - 启动提示映射新增 `"deepseek": "DeepSeek"`（展示 `DeepSeek provider ready. Enter /exit to quit.`）。
- **控制台交互式配置流程**（保持单命令模式，不破坏现有 `mini-agent --workdir ...` 调用方式）：
  - 在 `run(...)` 中新增 CLI 选项：
    - `--setup-deepseek`（`bool = False`）：强制触发 DeepSeek API Key 交互配置；
    - `--env-file`（`Path = Path(".env")`）：指定 `.env` 读写路径（默认当前目录 `.env`）。
  - **自动/手动触发逻辑**：
    - 当 `setup_deepseek=True`，或 `(sys.stdin.isatty() and needs_deepseek_setup(config, env_file))` 时，在控制台输出提示：
      `请输入 DeepSeek API Key（直接回车跳过并使用 Mock 模式）:`
    - 使用 `typer.prompt(..., hide_input=True, default="", show_default=False)` 隐藏明文输入（避免录屏/终端历史泄露）；
    - 用户输入非空 Key 后，调用 `save_deepseek_env(...)` 写入 `.env`，回显脱敏保存信息（含提示“`.env` 已在 `.gitignore` 中忽略，不会上传 Git”），然后加载新 `Settings` 进入 REPL；
    - 用户直接回车或按 Ctrl+C 则跳过保存，按原默认流程运行；
    - **非交互环境保护**：当 `not sys.stdin.isatty()`（如 `pytest`、CI、管道）且未显式要求交互时，绝不阻塞等待输入。
- **401 鉴权失败提示优化**：
  - 在 `repl()` 捕获 `ProviderError` 时，若当前为 `deepseek` 且属于认证失败，额外提示用户可运行 `uv run mini-agent --setup-deepseek` 重新输入 API Key。

#### 3. `problem2/.env.example` 与根目录 `.gitignore`
- 确认根目录 `.gitignore` 保留 `.env`、`.env.*` 与 `!.env.example` 规则（不误修改）。
- 在 `problem2/.env.example` 中补充 DeepSeek 示例（注明 OpenAI 协议默认端点 `https://api.deepseek.com/v1` 与 Anthropic 协议端点 `https://api.deepseek.com/anthropic`）。

#### 4. `problem2/pyproject.toml`
- 在 `[tool.pytest.ini_options]` 中新增 `markers` 配置：
  ```toml
  markers = [
      "live: live integration tests against real DeepSeek OpenAI & Anthropic endpoints (skipped unless RUN_LIVE_TESTS=1)",
  ]
  ```

#### 5. `problem2/tests/conftest.py`（新建：隔离本地 `.env`）
- 新增 `autouse=True` fixture，对所有**未标记 `@pytest.mark.live`** 的单元测试生效：
  - 清理进程环境变量中的 `MINI_AGENT_*`、`OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`DEEPSEEK_API_KEY`；
  - 将默认 `.env` 解析隔离到空的临时目录（或隔离 `Settings` 的 `env_file`），确保开发人员在 `problem2/.env` 保存真实 DeepSeek Key 后，运行 `uv run pytest` 时不会污染任何“缺 Key 报错 / 默认 Mock”类单元测试。

#### 6. `problem2/tests/test_providers.py`（补齐 DeepSeek 配置测试 + 离线双协议契约测试）
- **DeepSeek 配置与 `.env` 持久化单测**：
  - `provider="deepseek"` 自动补全 `model="deepseek-chat"`、`base_url="https://api.deepseek.com/v1"` 并读取 `DEEPSEEK_API_KEY`；
  - `save_deepseek_env` 能正确 upsert `.env`（保留原有无关配置项）、文件权限为 `0o600`、且保存的 Key 在日志和终端输出中被 `SecretMasker` 完整脱敏；
  - CLI `--setup-deepseek` 在模拟输入下正确落盘到临时 `.env`，以及非 TTY 场景下启动不阻塞。
- **双协议参数化契约测试**（`@pytest.mark.parametrize("protocol", ["openai", "anthropic"])`）：
  - 使用同一套 `AgentRunner` + 同一套测试剧本（通过 `httpx.MockTransport` 构造对应协议的 SSE 流），自动把 `OpenAIProvider` 和 `AnthropicProvider` 都跑一遍，覆盖：
    1. 流式文本 + 单轮多工具调用与结果回填；
    2. 压缩后历史在两种协议下的合法发送；
    3. `429`/`5xx` 指数退避重试成功，与 `401`/`400` 立即失败不重试。

#### 7. `problem2/tests/test_live_protocols.py`（新建：单 DeepSeek Key 双协议真机冒烟测试）
- 整体标记 `@pytest.mark.live`；仅当 `os.environ.get("RUN_LIVE_TESTS") == "1"` 且能读到真实 `DEEPSEEK_API_KEY`（环境变量或 `problem2/.env`）时执行，否则 `pytest.skip(...)`。
- 使用 `@pytest.mark.parametrize` 用**同一个 `DEEPSEEK_API_KEY`** 自动实测两条协议：
  1. `openai` 协议：`OpenAIProvider` + `base_url="https://api.deepseek.com/v1"` + `model="deepseek-chat"`；
  2. `anthropic` 协议：`AnthropicProvider` + `base_url="https://api.deepseek.com/anthropic"` + `model="deepseek-chat"`。
- 两条协议均验证：真实流式文本回复 + 至少 1 次工具调用（如 `EchoTool`）与结果回填闭环。

### 5.3 验收命令与建议提交粒度

- **离线必跑（无论本地是否有 `.env` 均须全绿）**：
  ```bash
  uv run pytest
  ```
- **真机双协议联调（配好 `.env` 中的 DeepSeek Key 后按需执行）**：
  ```bash
  RUN_LIVE_TESTS=1 uv run pytest -m live -s
  ```
- **建议拆分为 2 个独立 Commit**：
  1. `feat(config): add DeepSeek preset and interactive .env setup`
  2. `test(providers): isolate .env in unit tests and add dual-protocol contract and live smoke tests`



