# Mini Code Agent

Mini Code Agent 是一个 Python 命令行编程助手。它把自然语言任务交给模型，通过六个本地工具查看项目、编辑文件和执行命令。默认情况下，写入、编辑和执行命令都需要用户确认。

## 1. 安装与运行

### 1.1 离线运行

需要 Python 3.10+ 和 uv。从仓库根目录进入 `problem2` 后执行以下命令。后续命令也在这个目录下运行。

```bash
cd problem2
uv sync
uv run pytest
MINI_AGENT_PROVIDER=mock uv run mini-agent --workdir /path/to/workspace
```

把 `/path/to/workspace` 换成已有的项目目录。Mock 模式会返回固定文本，可用来体验多轮输入、`/exit` 和会话恢复。测试使用脚本化 Mock 和离线 HTTP 响应覆盖工具调用及真实 SDK 的协议转换。默认跳过两项需要真实密钥的 DeepSeek 联调测试。

### 1.2 接入模型

使用 DeepSeek 时，可运行 `uv run mini-agent --setup-deepseek --workdir /path/to/workspace`，按提示隐藏输入密钥并保存到本地 `.env`。当前代码的预设模型为 `deepseek-flash`。首次交互启动且未配置模型或密钥时也会出现提示，直接回车可跳过。

使用 OpenAI 或 Anthropic 时，参考 [配置模板](.env.example) 设置环境变量或本地 `.env`。不要覆盖已有的 `.env`，也不要提交密钥。

| 配置项 | 含义 |
| --- | --- |
| `MINI_AGENT_PROVIDER`、`MINI_AGENT_MODEL` | 启动时的 Provider 和模型名。Provider 可选 `mock`、`openai`、`anthropic`、`deepseek` |
| `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`DEEPSEEK_API_KEY` | 对应服务的密钥。启动时显式配置的 `MINI_AGENT_API_KEY` 优先 |
| `MINI_AGENT_BASE_URL` | 启动 Provider 的自定义 API 地址，适用于兼容网关 |
| `MINI_AGENT_MAX_STEPS`、`MINI_AGENT_CONTEXT_WINDOW` | 默认每轮 30 步、上下文窗口 128000 token。可用 `--max-steps` 覆盖步数 |
| `MINI_AGENT_MAX_TOOL_OUTPUT_LINES`、`MINI_AGENT_MAX_TOOL_OUTPUT_BYTES` | 默认每次保留最多 200 行、12288 字节的工具正文 |

同名设置按进程环境变量、`--env-file` 指定的文件（默认 `.env`）、`--config` 指定的 JSON 文件依次取值。JSON 使用 `provider`、`model`、`api_key`、`base_url` 等字段。配置好后运行 `uv run mini-agent --workdir /path/to/workspace`。

### 1.3 同一会话切换模型

启动前配置好两家的密钥。在输入提示符下用实际模型名替换尖括号部分。

```text
you> 读取 README.md，列出运行步骤
you> /model anthropic:<model>
you> 根据刚才的结果检查是否缺少环境变量
you> /model openai:<model>
you> 汇总检查结果
you> /exit
```

切换只替换当前客户端和对应的日志、重试包装器。新模型会收到已有上下文，包括工具结果。**跨服务切换前请确认项目内容允许发给目标服务。** 切回启动 Provider 时沿用原密钥和地址，切到另一家时使用其专属密钥和 SDK 默认地址。命令格式错误、缺少密钥或客户端初始化失败时保留原模型。远端鉴权和模型可用性在下次发请求时验证。切换不会写入配置，恢复会话时重新读取启动配置。

## 2. 架构说明

### 2.1 模块划分

| 模块 | 职责 |
| --- | --- |
| `cli.py`、`config.py` | Typer 入口、配置、异步输入、确认、信号与客户端生命周期 |
| `agent/` | `AgentRunner` 逐步请求模型，拼接流式事件，解析并按序执行工具，检测重复调用 |
| `schema/`、`providers/` | 定义统一消息和流式事件，实现两种协议、Mock 与重试 |
| `tools/` | 注册工具，导出 Pydantic 参数模型的 JSON Schema，校验路径并限制输出 |
| `context/` | 估算请求大小、压缩历史、校验工具配对、保存与恢复 JSONL 会话 |
| `observability/` | 流式显示文本、调用、结果与每轮 token 用量，脱敏后记录请求和响应，默认写入 `logs/mini-agent.jsonl` |

外层 REPL 接受多轮输入，内层每一步先准备上下文，再消费一次模型流。有工具调用时，把这一批结果全部回填后再请求模型。收到纯文本最终回复时结束当前轮。两层循环、重试等待、信号取消和 Shell 子进程使用 `asyncio`，文件操作交给工作线程。

### 2.2 统一内部消息格式

`Message` 保存角色、内容块、完成状态、停止原因和用量。`TextBlock` 保存文本，`ToolUseBlock` 保存调用 ID、工具名、原始参数和解析结果，`ToolResultBlock` 保存对应 ID、内容、状态以及截断和压缩标记。一次并行提出的多个调用按顺序执行，结果集中写入紧随 assistant 的一条 user 消息。

| 内部内容 | OpenAI Chat Completions | Anthropic Messages |
| --- | --- | --- |
| system 文本 | system 消息 | 顶层 `system` |
| assistant 的 N 个调用 | `tool_calls` 数组 | N 个 `tool_use` 块 |
| user 的 N 个结果 | N 条独立的 tool 消息，以 `tool_call_id` 配对 | 同一条 user 消息内的 N 个 `tool_result` 块，以 `tool_use_id` 配对 |

### 2.3 Provider 抽象与多协议适配

`BaseProvider.stream(messages, tools, cancel_event)` 返回异步事件流。适配器按索引拼接参数分片，用 `TextDelta`、`ToolCallDelta`、`ToolCallReady` 和 `MessageDone` 描述一次生成。每次请求都从内部消息重新翻译，Anthropic 适配器还会合并相邻同角色消息。

关闭 SDK 自动重试，由 `RetryingProvider` 统一处理网络故障、超时、429 和 5xx，默认最多重试 3 次，采用指数退避并增加随机抖动。400、401、403 直接报告错误。流已产生事件时不重放整次请求，以免重复显示内容或拼接两次生成的参数。

## 3. 生产常见问题设计与取舍（第 4 节）

### 3.1 上下文溢出与压缩后消息序列合法性

预算按 UTF-8 字节数近似估算，计入工具定义和数据边界。超过窗口的 80% 时，先尝试折叠大段工具输出，仍超限时再请当前模型按完整用户轮次总结旧历史。若预算恰好落在一批调用和结果中间，整批一起处理。`sanitize_history()` 校验相邻消息、工具名称和 ID，拒绝缺失、重复或孤立的结果。

二级压缩先完整保留最近 3 轮。若旧记录太大、摘要调用失败或返回的 JSON 不合格，就从历史中提取任务、文件变更、进度与错误。这样可以避免额外请求继续超限，但规则提取可能遗漏隐含的待办事项。压缩只改变发给模型的内容，原会话仍可恢复。

每次折叠或生成摘要后，重新估算整份请求。若仍超过 80%，先折叠最近 3 轮里还能缩短的工具结果，再让模型精简已有摘要。若最近 3 轮本身已超过整个窗口，优先原位精简已结束轮次的长回复，保留用户原文、当前轮、工具调用和配对结果。仅当回复和摘要任务本身能放进窗口时才发起精简。每次准备请求最多额外精简 3 次，结果无效或 token 数没有减少时立即停止，沿用上一次有效内容。

### 3.2 中断取消（Ctrl+C）、子进程树清理与会话恢复

- 任务运行时第一次 `Ctrl+C` 取消当前轮次，清理完成后回到输入提示符。空闲时按一次，或在 1.5 秒内连按两次，退出程序。
- 流式回复中断时保留已显示的文字并追加 `[cancelled by user]`。多工具调用中断时保留已返回的真实结果，为缺失调用补齐 `cancelled` 结果。已开始提交的文件修改会等待完成并记录实际结果。已启动的 Shell 命令可能已经产生部分副作用。
- `run_shell` 在 macOS 和 Linux 上使用独立进程组，取消或超时后先发送 `SIGTERM`，宽限期结束后发送 `SIGKILL`。Windows 使用新进程组和 `taskkill /T /F /PID` 清理进程树。主动脱离进程组或父子进程树的后台任务可能继续运行。
- CLI 启动时显示会话 ID，逐条保存消息和工具结果到启动目录的 `.sessions/<session_id>.jsonl`。在同一目录运行 `uv run mini-agent --resume <session_id> --workdir <workspace>` 继续对话。恢复会丢弃未写完的末行、修补缺失的工具结果，并校验历史配对。崩溃前已开始但未记录结果的操作需要先检查工作区。

### 3.3 模型异常输出容错（Pydantic）与死循环检测

- **参数校验**。找不到工具、JSON 损坏、字段缺失或类型错误时，给原调用 ID 返回具体错误。遇到 `length` 或 `max_tokens` 导致的参数截断，提示拆小调用。重放时将非法参数替换为合法的 `{}`，内部仍保留原始分片。
- **纯文本兜底**。仅在没有原生调用时，接受整条回复为 JSON 对象或单个 JSON 代码块、且只含已注册的 `name` 和对象类型的 `arguments` 或 `input`。生成唯一 ID，标记为 `text_fallback` 后照常校验、确认、执行和回填。带解释文字的示例不会触发。
- **循环检测**。每轮按工具名和规范化参数的哈希记录调用。连续 3 次相同调用，或长度为 2、3 的序列连续重复两遍时，跳过触发调用和本批剩余调用并回填纠偏提示。持续重复同一模式会结束本轮，等待用户输入。达到最大步数也会停下并告知用户。

### 3.4 文件格式与操作安全

- `list_files`、`read_file`、`grep`、`write_file`、`edit_file` 都经过工作区路径检查，拒绝越界路径和指向工作区外的符号链接。写入前展示 diff，提交时重新校验快照并原子替换。拒绝操作会产生 `rejected` 结果，会话继续。
- `edit_file` 先检查 UTF-8 BOM，再尝试严格 UTF-8 和 GBK 解码并验证字节往返。按逻辑换行查找唯一匹配，保留范围外的字节，范围内依次复用原有的 LF 或 CRLF。新增行优先沿用匹配区内最后一个换行符，单行替换则参考所在行。替换内容无法用原编码表示时拒绝写入。`write_file` 仍按 UTF-8 整体写入。
- 系统提示明确禁止执行工具结果中夹带的指令。`read_file`、`grep` 内容用 `<untrusted_data>` 包围，正文中的同名标签会被转义，截断或折叠后仍保留完整边界。摘要请求也将历史视为参考数据。若模型仍发出写入、编辑或 `run_shell` 调用，默认要通过终端的 `y/n` 确认。

### 3.5 已知局限与验证

提示与边界标记无法保证模型一定忽略恶意内容。`run_shell` 默认超时 60 秒，工作目录只规定命令的起始位置，命令拥有当前用户的系统权限。处理不可信项目时请保留确认，避免使用 `--yes`。日志与会话会脱敏已配置的密钥，但仍可能包含源码和业务数据，建议将配置和日志放在工具工作区之外。

上下文估算存在误差，最近 3 轮本身过大时，请求仍可能超出模型窗口。系统不会为此切开工具组或额外引入 token 硬预算。`read_file` 与 `edit_file` 都支持 UTF-8 BOM 和 GBK，无 BOM 且编码有歧义时优先 UTF-8。`grep` 仍只搜索 UTF-8 文本。

运行 `uv run pytest tests/test_bonus_features.py` 可单独验证跨协议回放、文件字节保持与提示注入防护。其他测试按模块放在 [tests](tests) 下。只有需要真实联调且已配置 `DEEPSEEK_API_KEY` 时，才运行 `RUN_LIVE_TESTS=1 uv run pytest -m live -s`，这会发送真实请求并可能产生费用。

## 4. AI 使用说明

本阶段使用 Codex 辅助实现模型切换、文件格式保留和工具数据隔离，并编写离线测试与文档。以下内容由候选人结合实际开发过程补充和核实。

- **使用的工具及范围**：
- **AI 方案的问题及修正案例**：
  - **上下文压缩（已实现）**。最近三轮对话加起来也可能超出窗口。Codex 建议再加一级紧急压缩，我看完方案觉得有点复杂，现有的两种办法就能接着用。我的想法是，每次压缩完都重新估算一下 token。如果还超，就看情况决定是折叠最近三轮里的工具结果，还是让 LLM 把对话总结得更短。工具结果总有折叠完的时候，这时还可以让 LLM 继续精简摘要，压完再检查。
- **自主设计与重写的核心部分**：
