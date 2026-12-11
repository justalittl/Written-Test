# Mini Code Agent

命令行形式的 Mini Code Agent，支持多协议大模型接入、本地工作目录沙箱工具调用、上下文压缩、安全中断恢复与异常容错。

## 1. 安装与运行

```bash
# 使用 uv 安装依赖
uv sync

# 复制环境变量模板并填入 API Key（请勿提交 .env）
cp .env.example .env

# 运行 Agent
uv run mini-agent --workdir /path/to/workspace

# 运行自动化测试（不依赖真实 API Key）
uv run pytest
```

## 2. 架构说明

### 2.1 模块划分

<!-- 待补充：CLI、Agent Loop、内部消息模型、Provider 抽象、工具与沙箱、上下文管理、会话持久化 -->

### 2.2 统一内部消息格式

### 2.3 Provider 抽象与多协议适配

## 3. 生产常见问题设计与取舍（第 4 节）

### 3.1 上下文溢出与压缩后消息序列合法性

### 3.2 中断取消（Ctrl+C）、子进程树清理与会话恢复

- 任务运行时第一次 `Ctrl+C` 取消当前轮次，清理完成后回到输入提示符。空闲时按一次，或在 1.5 秒内连按两次，退出程序。
- 流式回复中断时保留已显示的文字并追加 `[cancelled by user]`。多工具调用中断时保留已返回的真实结果，为缺失调用补齐 `cancelled` 结果。已开始提交的文件修改会等待完成并记录实际结果。已启动的 Shell 命令可能已经产生部分副作用。
- `run_shell` 在 macOS 和 Linux 上使用独立进程组，取消或超时后先发送 `SIGTERM`，宽限期结束后发送 `SIGKILL`。Windows 使用新进程组和 `taskkill /T /F /PID` 清理进程树。主动脱离进程组或父子进程树的后台任务可能继续运行。
- CLI 启动时显示会话 ID，逐条保存消息和工具结果到启动目录的 `.sessions/<session_id>.jsonl`。在同一目录运行 `uv run mini-agent --resume <session_id> --workdir <workspace>` 继续对话。恢复会丢弃未写完的末行、修补缺失的工具结果，并校验历史配对。崩溃前已开始但未记录结果的操作需要先检查工作区。

### 3.3 模型异常输出容错（Pydantic）与死循环检测

### 3.4 已知局限

## 4. AI 使用说明

- **使用的工具及范围**：
- **AI 方案的问题及修正案例**：
- **自主设计与重写的核心部分**：
