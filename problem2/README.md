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

### 3.3 模型异常输出容错（Pydantic）与死循环检测

### 3.4 已知局限

## 4. AI 使用说明

- **使用的工具及范围**：
- **AI 方案的问题及修正案例**：
- **自主设计与重写的核心部分**：
