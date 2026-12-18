import json
import os
import shlex
import subprocess
import sys
from contextlib import asynccontextmanager

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from mini_agent.agent.loop import AgentRunner
from mini_agent.cli import app
from mini_agent.providers.mock_provider import MockProvider
from mini_agent.schema.events import MessageDone, TextDelta, ToolCallReady
from mini_agent.schema.message import ToolUseBlock
from mini_agent.tools.base import ToolError, ToolRegistry
from mini_agent.tools.fs_tools import (
    EditFileArguments,
    EditFileTool,
    GrepArguments,
    GrepTool,
    ListFilesArguments,
    ListFilesTool,
    ReadFileArguments,
    ReadFileTool,
    WriteFileArguments,
    WriteFileTool,
)
from mini_agent.tools.output import OutputLimits
from mini_agent.tools.sandbox import WorkspaceSandbox
from mini_agent.tools.shell_tool import RunShellArguments, RunShellTool


@pytest.fixture
def sandbox(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return WorkspaceSandbox(workspace)


def symlink(link, target, *, directory=False):
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (NotImplementedError, OSError) as error:
        pytest.skip(f"Creating test symlinks is unavailable: {error}")


def shell_python(source):
    args = [sys.executable, "-c", source]
    return subprocess.list2cmdline(args) if os.name == "nt" else shlex.join(args)


def ready(name, arguments, *, call_id="call-1", index=0):
    return ToolCallReady(index=index, call=ToolUseBlock(
        call_id=call_id, name=name, raw_arguments=json.dumps(arguments),
    ))


# 拒绝通过相对路径或绝对路径访问工作区外的文件。
def test_path_sandbox_rejects_relative_and_absolute_escapes(sandbox, tmp_path):
    external = tmp_path / "external.txt"
    external.write_text("outside", encoding="utf-8")
    paths = ["../external.txt", "nested/../../external.txt", external,
             f"../workspace/{external.name}"]

    for path in paths:
        with pytest.raises(ToolError, match="outside the workspace"):
            sandbox.resolve_path(path)

    inside = sandbox.root / "inside.txt"
    assert sandbox.resolve_path(inside) == inside
    assert sandbox.resolve_path("src/../inside.txt") == inside


# 文件或上级目录是符号链接时，也不能借此访问工作区之外。
@pytest.mark.asyncio
async def test_symlink_file_and_parent_cannot_escape(sandbox, tmp_path):
    external = tmp_path / "external"
    external.mkdir()
    outside_file = external / "outside.txt"
    outside_file.write_text("outside", encoding="utf-8")
    symlink(sandbox.root / "file-link", outside_file)
    symlink(sandbox.root / "directory-link", external, directory=True)

    with pytest.raises(ToolError, match="outside the workspace"):
        await ReadFileTool(sandbox).run(ReadFileArguments(path="file-link"))
    with pytest.raises(ToolError, match="outside the workspace"):
        await WriteFileTool(sandbox).run(WriteFileArguments(path="directory-link/new/deep.txt", content="outside"))
    with pytest.raises(ToolError, match="outside the workspace"):
        await GrepTool(sandbox).run(GrepArguments(path="directory-link", pattern="outside"))
    assert not (external / "new").exists()
    assert outside_file.read_text(encoding="utf-8") == "outside"


# 列目录和搜索文本时，跳过忽略目录及符号链接。
@pytest.mark.asyncio
async def test_list_and_grep_skip_ignored_directories_and_links(sandbox, tmp_path):
    source = sandbox.root / "src"
    source.mkdir()
    (source / "main.py").write_text("start\n# TODO implement\n", encoding="utf-8")
    (sandbox.root / "root.py").write_text("# TODO root\n", encoding="utf-8")
    for name in (".git", "node_modules", "__pycache__", ".venv"):
        hidden = sandbox.root / name
        hidden.mkdir()
        (hidden / "ignored.py").write_text("# TODO ignored\n", encoding="utf-8")
    (sandbox.root / "binary").write_bytes(b"\x00\xff\x80")
    outside = tmp_path / "outside.py"
    outside.write_text("# TODO outside", encoding="utf-8")
    symlink(sandbox.root / "outside.py", outside)
    symlink(source / "internal.py", source / "main.py")

    listing = await ListFilesTool(sandbox).run(ListFilesArguments())
    assert listing.content.splitlines() == ["binary", "root.py", "src/"]
    matched = await ListFilesTool(sandbox).run(ListFilesArguments(glob="**/*.py"))
    assert matched.content.splitlines() == ["root.py", "src/main.py"]
    result = await GrepTool(sandbox).run(GrepArguments(pattern=r"\bTODO\b"))
    assert result.content.splitlines() == ["root.py:1: # TODO root", "src/main.py:2: # TODO implement"]
    direct = await ReadFileTool(sandbox).run(ReadFileArguments(path="src/internal.py"))
    assert "2: # TODO implement" in direct.content
    with pytest.raises(ToolError, match="glob must be relative"):
        await ListFilesTool(sandbox).run(ListFilesArguments(glob="../**/*.py"))
    with pytest.raises(ToolError, match="Invalid regular expression"):
        await GrepTool(sandbox).run(GrepArguments(pattern="["))


# 搜索结果超出限制时提示模型，让模型调整后重试。
@pytest.mark.asyncio
async def test_grep_overflow_is_reported_and_model_can_retry(sandbox):
    provider = MockProvider([
        [ready("grep", {"pattern": "a{9999999999}"}), MessageDone()],
        [ready("grep", {"pattern": "a"}, call_id="fixed"), MessageDone()],
        [TextDelta(text="Done"), MessageDone()],
    ])
    runner = AgentRunner(provider, ToolRegistry([GrepTool(sandbox)]))
    assert (await runner.run_turn("Search")).text == "Done"
    error = provider.requests[1].messages[-1].tool_results[0]
    assert error.is_error and "Invalid regular expression" in error.content
    assert provider.requests[2].messages[-1].tool_results[0].status == "ok"


# 按行读取时包含起止行，内容超限时显示截断提示。
@pytest.mark.asyncio
async def test_read_file_uses_inclusive_lines_and_reports_truncation(sandbox):
    (sandbox.root / "text.txt").write_bytes("第一行\r\n第二行\n第三行".encode())
    reader = ReadFileTool(sandbox)
    result = await reader.run(ReadFileArguments(path="text.txt", start_line=2, end_line=3))
    assert result.content.splitlines() == ["2: 第二行", "3: 第三行"]
    assert not result.truncated

    reader = ReadFileTool(sandbox, OutputLimits(lines=2, bytes=7))
    result = await reader.run(ReadFileArguments(path="text.txt"))
    assert result.content.startswith("1: 第\n")
    assert "[输出已截断，共 3 行，可使用 read_file 指定行号范围继续读取]" in result.content
    assert "\ufffd" not in result.content
    assert result.truncated


# 严格校验工具参数，拒绝不符合定义的输入。
@pytest.mark.parametrize("payload", [
    {"path": "text.txt", "start_line": "1"}, {"path": "text.txt", "start_line": 0},
    {"path": "text.txt", "start_line": 4, "end_line": 1}, {"path": "text.txt", "unexpected": True},
])
def test_tool_parameters_use_strict_validation(payload):
    with pytest.raises(ValidationError):
        ReadFileArguments.model_validate_json(json.dumps(payload))


# 写入前预览新文件内容，并验证已有文件可以被覆盖。
@pytest.mark.asyncio
async def test_write_previews_new_file_and_overwrites_existing_file(sandbox):
    target = sandbox.root / "nested" / "deeper" / "text.txt"
    tool = WriteFileTool(sandbox)
    action = await tool.prepare(WriteFileArguments(path="nested/deeper/text.txt", content="first\n"))
    assert not target.parent.exists()
    assert "--- /dev/null" in action.preview
    assert "+first\n" in action.preview
    await action.execute()
    assert target.read_text(encoding="utf-8") == "first\n"

    action = await tool.prepare(WriteFileArguments(path=str(target), content="second\n"))
    assert "-first\n+second\n" in action.preview
    assert target.read_text(encoding="utf-8") == "first\n"
    await action.execute()
    assert target.read_text(encoding="utf-8") == "second\n"


# 待替换文本不存在、重复出现或有重叠匹配时，拒绝编辑。
@pytest.mark.parametrize("text,old,error", [
    ("one two", "three", "not found"), ("a\na\n", "a", "multiple locations"),
    ("aaa", "aa", "multiple locations"),
])
@pytest.mark.asyncio
async def test_edit_rejects_missing_duplicate_and_overlapping_matches(sandbox, text, old, error):
    target = sandbox.root / "text.txt"
    target.write_text(text, encoding="utf-8")
    with pytest.raises(ToolError, match=error):
        await EditFileTool(sandbox).prepare(EditFileArguments(path="text.txt", old_string=old, new_string="X"))
    assert target.read_text(encoding="utf-8") == text


# 只替换唯一匹配项，预览后文件发生变化时拒绝覆盖。
@pytest.mark.asyncio
async def test_edit_replaces_once_and_preserves_file_when_preview_becomes_stale(sandbox):
    target = sandbox.root / "text.txt"
    target.write_text("before\nreplace this\nafter\n", encoding="utf-8")
    tool = EditFileTool(sandbox)
    arguments = EditFileArguments(path="text.txt", old_string="replace this", new_string="updated")
    action = await tool.prepare(arguments)
    assert "-replace this\n+updated\n" in action.preview
    target.write_text("changed independently\n", encoding="utf-8")
    with pytest.raises(ToolError, match="changed after preview"):
        await action.execute()
    assert target.read_text(encoding="utf-8") == "changed independently\n"

    target.write_text("before\nreplace this\nafter\n", encoding="utf-8")
    await tool.run(arguments)
    assert target.read_text(encoding="utf-8") == "before\nupdated\nafter\n"
    assert not list(sandbox.root.glob(".mini-agent-*.tmp"))


# 预览后目标被重定向到工作区外时，拒绝继续写入。
@pytest.mark.asyncio
async def test_preview_cannot_be_used_after_target_is_redirected_outside(sandbox, tmp_path):
    folder = sandbox.root / "src"
    folder.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    action = await WriteFileTool(sandbox).prepare(WriteFileArguments(path="src/new.txt", content="new"))
    folder.rmdir()
    symlink(folder, outside, directory=True)
    with pytest.raises(ToolError, match="outside the workspace"):
        await action.execute()
    assert not (outside / "new.txt").exists()


# 在工作区执行命令，分别返回退出码、标准输出和标准错误。
@pytest.mark.asyncio
async def test_shell_uses_workspace_and_returns_exit_code_with_stdout_and_stderr(sandbox):
    arguments = RunShellArguments(command=shell_python(
        "import pathlib, sys; print(pathlib.Path.cwd()); print('diagnostic', file=sys.stderr); sys.exit(7)"
    ))
    assert arguments.timeout == 60
    result = await RunShellTool(sandbox).run(arguments)
    streams = json.loads(result.content)
    assert streams == {"exit_code": 7, "stdout": str(sandbox.root) + os.linesep,
                       "stderr": "diagnostic" + os.linesep, "timed_out": False}
    assert result.is_error


# 命令超时时，保留超时前已经产生的输出。
@pytest.mark.asyncio
async def test_shell_timeout_keeps_available_output(sandbox):
    arguments = RunShellArguments(command=shell_python(
        "import time; print('started', flush=True); time.sleep(3)"
    ), timeout=0.5)
    result = await RunShellTool(sandbox).run(arguments)
    streams = json.loads(result.content)
    assert streams["timed_out"] is True
    assert streams["exit_code"] != 0
    assert "started" in streams["stdout"]
    assert result.is_error


# 同时读取标准输出和标准错误，限制保留的内容大小。
@pytest.mark.asyncio
async def test_shell_drains_both_streams_with_bounded_output(sandbox):
    arguments = RunShellArguments(command=shell_python(
        "import sys; sys.stdout.write('out\\n' * 20000); sys.stderr.write('err\\n' * 20000)"
    ), timeout=5)
    result = await RunShellTool(sandbox, OutputLimits(lines=2, bytes=100)).run(arguments)
    streams = json.loads(result.content)
    assert streams["exit_code"] == 0
    assert streams["stdout"].splitlines()[0] == "out"
    assert streams["stderr"].splitlines()[0] == "err"
    assert len(streams["stdout"].splitlines()) == len(streams["stderr"].splitlines()) == 2
    assert "共 20000 行" in streams["stdout"] and "共 20000 行" in streams["stderr"]
    assert result.truncated


# 用户拒绝操作后，仍为工具调用记录结果并继续对话。
@pytest.mark.asyncio
async def test_rejected_tool_results_stay_paired_and_conversation_continues(sandbox):
    command = shell_python("from pathlib import Path; Path('shell-side-effect').touch()")
    provider = MockProvider([
        [ready("write_file", {"path": "new/file.txt", "content": "draft\n"}),
         ready("run_shell", {"command": command}, call_id="call-2", index=1), MessageDone()],
        [TextDelta(text="Continuing without changes."), MessageDone()],
    ])
    previews = []

    async def decline(preview):
        previews.append(preview)
        return False

    runner = AgentRunner(provider, ToolRegistry([WriteFileTool(sandbox), RunShellTool(sandbox)]), confirm=decline)
    result = await runner.run_turn("Try both operations")

    assert result.text == "Continuing without changes."
    assert "+draft\n" in previews[0]
    assert command in previews[1]
    assert not (sandbox.root / "new").exists()
    assert not (sandbox.root / "shell-side-effect").exists()
    results = provider.requests[1].messages[-1].tool_results
    assert [(block.call_id, block.status) for block in results] == [("call-1", "rejected"), ("call-2", "rejected")]
    assert all(block.is_error and block.content == "User rejected this operation." for block in results)


# 命令行注册工具后，按用户的确认决定是否执行操作。
@pytest.mark.parametrize("answer,flags,created", [("n\n", [], False), ("y\n", [], True), ("", ["--yes"], True)])
def test_cli_registers_tools_and_honors_confirmation(sandbox, tmp_path, monkeypatch, answer, flags, created):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MINI_AGENT_PROVIDER", "mock")
    monkeypatch.setenv("MINI_AGENT_API_KEY", "actual-config-secret")
    monkeypatch.setenv("MINI_AGENT_LOG_PATH", str(tmp_path / "requests.jsonl"))
    scripted = MockProvider([
        [ready("write_file", {"path": "note.txt", "content": "text actual-config-secret\n"}), MessageDone()],
        [TextDelta(text="Done."), MessageDone()],
    ])

    @asynccontextmanager
    async def mock_provider(settings):
        yield scripted

    monkeypatch.setattr("mini_agent.cli.open_provider", mock_provider)
    result = CliRunner().invoke(app, ["--workdir", str(sandbox.root), *flags], input=f"task\n{answer}/exit\n")

    assert result.exit_code == 0, result.output
    assert "+text [REDACTED]" in result.output
    assert "actual-config-secret" not in result.output
    assert ("Allow this operation?" in result.output) == bool(answer)
    assert (sandbox.root / "note.txt").exists() is created
    assert [tool.name for tool in scripted.requests[0].tools] == [
        "list_files", "read_file", "write_file", "edit_file", "grep", "run_shell",
    ]
    tool_result = scripted.requests[1].messages[-1].tool_results[0]
    assert tool_result.status == ("ok" if created else "rejected")
