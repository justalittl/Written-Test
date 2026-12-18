import asyncio
import json
import os
import signal
import stat
import sys
from contextlib import suppress
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from mini_agent.agent.loop import AgentRunner
from mini_agent.cli import _Interrupts, app
from mini_agent.context.compactor import sanitize_history
from mini_agent.context.session import SessionError, SessionJournal
from mini_agent.observability.logger import SecretMasker
from mini_agent.providers.anthropic_provider import to_anthropic_messages
from mini_agent.providers.mock_provider import MockProvider
from mini_agent.providers.openai_provider import to_openai_messages
from mini_agent.schema.events import MessageDone, TextDelta, ToolCallDelta, ToolCallReady
from mini_agent.schema.message import Message, TextBlock, ToolUseBlock
from mini_agent.tools.base import ConfirmedTool, PreparedAction, ToolRegistry
from mini_agent.tools.sandbox import WorkspaceSandbox
from mini_agent.tools.shell_tool import RunShellArguments, RunShellTool, _terminate_windows
from tests.test_kernel_loop import EchoArgs, EchoTool
from tests.test_tools_and_sandbox import shell_python


def echo_batch():
    return [
        *(ToolCallReady(index=i, call=ToolUseBlock(
            call_id=f"call-{i}", name="echo", raw_arguments=json.dumps({"text": value}),
        )) for i, value in enumerate(("first", "second", "third"))),
        MessageDone(),
    ]


def assert_cancelled_batch(history, *, crashed=False):
    results = next(message.tool_results for message in history if message.tool_results)
    assert [block.call_id for block in results] == ["call-0", "call-1", "call-2"]
    assert [block.status for block in results] == ["ok", "cancelled", "cancelled"]
    assert results[0].content == "first"
    assert all(block.is_error for block in results[1:])
    if crashed:
        assert "may have started" in results[1].content
        assert results[2].content == "Session interrupted before execution."
    else:
        assert results[1].content == "Cancelled by user before execution."
        assert results[2].content == "Cancelled by user before execution."
    canonical = sanitize_history(history)
    openai = to_openai_messages(canonical)
    assert [m["tool_call_id"] for m in openai if m["role"] == "tool"] == ["call-0", "call-1", "call-2"]
    _, anthropic = to_anthropic_messages(canonical)
    assert [block["tool_use_id"] for message in anthropic for block in message["content"]
            if block["type"] == "tool_result"] == ["call-0", "call-1", "call-2"]


# 完成一个工具后取消，保留真实结果并为剩余调用补齐取消结果。
@pytest.mark.asyncio
async def test_cancelling_after_one_result_keeps_it_and_fills_remaining_calls(tmp_path):
    provider = MockProvider([echo_batch(), [TextDelta(text="Working again."), MessageDone()]])
    tool = EchoTool()
    event = asyncio.Event()
    directory = tmp_path / ".sessions"
    with SessionJournal(directory) as journal:
        runner = AgentRunner(provider, ToolRegistry([tool]), session=journal)
        with pytest.raises(asyncio.CancelledError):
            await runner.run_turn("Echo three values", cancel_event=event, on_tool_result=lambda _: event.set())
        assert tool.inputs == ["first"]
        assert_cancelled_batch(runner.history)
        assert (await runner.run_turn("Continue")).text == "Working again."
        assert_cancelled_batch(provider.requests[1].messages)
        session_id = journal.id
    with SessionJournal(directory, session_id) as reopened:
        assert_cancelled_batch(reopened.history)


# 流式输出卡住时取消，保留已显示的文本，丢弃未拼完的工具调用。
@pytest.mark.asyncio
async def test_cancel_stalled_stream_saves_visible_text_without_partial_tool_call(tmp_path):
    waiting = asyncio.Event()
    closed = asyncio.Event()
    event = asyncio.Event()

    class StalledStream:
        async def stream(self, messages, tools, cancel_event):
            try:
                yield TextDelta(text="Visible before interruption.")
                yield ToolCallDelta(index=0, call_id="partial", name="echo", arguments_delta='{"text":')
                waiting.set()
                await asyncio.Future()
            finally:
                closed.set()

    directory = tmp_path / ".sessions"
    with SessionJournal(directory) as journal:
        runner = AgentRunner(StalledStream(), session=journal)
        chunks = []
        task = asyncio.create_task(runner.run_turn("Slow request", cancel_event=event, on_text=chunks.append))
        await asyncio.wait_for(waiting.wait(), timeout=2)
        event.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2)
        partial = runner.history[-1]
        assert closed.is_set() and chunks == ["Visible before interruption."]
        assert partial.status == "interrupted" and not partial.tool_calls
        assert partial.text == "Visible before interruption.\n[cancelled by user]"
        session_id = journal.id
    with SessionJournal(directory, session_id) as reopened:
        assert reopened.history[-1] == partial


# 写文件过程中取消时，等待写入结束并记录真实结果。
@pytest.mark.asyncio
async def test_cancelling_an_in_progress_file_change_waits_for_the_real_result(tmp_path):
    started = asyncio.Event()
    finish = asyncio.Event()
    event = asyncio.Event()
    target = tmp_path / "result.txt"

    class FileChange(ConfirmedTool[EchoArgs]):
        name = "echo"
        description = "Commit a known file change."
        args_model = EchoArgs

        async def prepare(self, arguments):
            async def execute():
                started.set()
                await finish.wait()
                await asyncio.to_thread(target.write_text, arguments.text)
                return arguments.text

            return PreparedAction(preview="Create result.txt", execute=execute)

    async def confirm(_):
        return True

    runner = AgentRunner(MockProvider([echo_batch()]), ToolRegistry([FileChange()]), confirm=confirm)
    task = asyncio.create_task(runner.run_turn("Apply file changes", cancel_event=event))
    await asyncio.wait_for(started.wait(), timeout=2)
    event.set()
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2)
    assert target.read_text() == "first"
    assert_cancelled_batch(runner.history)


# 崩溃恢复时去掉末尾写到一半的记录，保留已写入磁盘的工具结果。
@pytest.mark.asyncio
async def test_crash_repair_keeps_fsynced_results_trims_torn_tail_and_resumes(tmp_path):
    directory = tmp_path / ".sessions"

    class CrashingTool(EchoTool):
        async def run(self, arguments):
            if arguments.text == "second":
                (tmp_path / "possible-side-effect").touch()
                raise RuntimeError("simulated process crash")
            return await super().run(arguments)

    with SessionJournal(directory) as journal:
        runner = AgentRunner(MockProvider([echo_batch()]), ToolRegistry([CrashingTool()]), session=journal)
        with pytest.raises(RuntimeError, match="simulated process crash"):
            await runner.run_turn("Echo three values")
        session_id = journal.id
    path = directory / f"{session_id}.jsonl"
    with path.open("ab") as handle:
        handle.write(b'{"type":"tool_result","result":')
    assert (tmp_path / "possible-side-effect").exists()

    provider = MockProvider([[TextDelta(text="Resumed successfully."), MessageDone()]])
    with SessionJournal(directory, session_id) as journal:
        assert_cancelled_batch(journal.history, crashed=True)
        assert journal.history[-1].status == "interrupted"
        assert "Check the workspace" in journal.history[-1].text
        records = [json.loads(line) for line in path.read_bytes().splitlines()]
        assert [record["type"] for record in records].count("tool_result") == 3
        runner = AgentRunner(provider, session=journal)
        assert (await runner.run_turn("Check the recovered history")).text == "Resumed successfully."
        assert_cancelled_batch(provider.requests[0].messages, crashed=True)
    before = path.read_bytes()
    with SessionJournal(directory, session_id) as journal:
        assert journal.history[-1].text == "Resumed successfully."
    assert path.read_bytes() == before


# 会话文件限制访问权限、隐藏密钥，并处理未完成的文本。
def test_session_files_are_private_and_mask_secrets_and_handle_unfinished_text(tmp_path):
    directory = tmp_path / ".sessions"
    with SessionJournal(directory, masker=SecretMasker(["local-secret"])) as journal:
        journal.append_message(Message(role="user", blocks=[TextBlock(text="task-list.md flask-app.py local-secret")]))
        session_id = journal.id
        with pytest.raises(SessionError, match="lock"):
            SessionJournal(directory, session_id)
    path = directory / f"{session_id}.jsonl"
    assert b"local-secret" not in path.read_bytes()
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with SessionJournal(directory, session_id) as journal:
        assert journal.history[0].text == "task-list.md flask-app.py [REDACTED]"
        assert journal.history[-1].status == "interrupted"
        assert "before the response finished" in journal.history[-1].text
    with pytest.raises(SessionError, match="Invalid session ID"):
        SessionJournal(directory, "../other")


# 任务执行期间连续两次中断时，请求退出会话。
@pytest.mark.asyncio
async def test_double_interrupt_requests_exit_during_active_turn():
    interrupts = _Interrupts()
    event = interrupts.turn = asyncio.Event()
    interrupts.receive()
    assert event.is_set() and not interrupts.exit.is_set()
    interrupts.receive()
    assert interrupts.exit.is_set()


# Windows 下取消命令时，调用 taskkill 清理整个进程树。
@pytest.mark.asyncio
async def test_windows_cleanup_invokes_taskkill_for_process_tree(monkeypatch):
    commands = []

    async def wait():
        process.returncode = 1

    async def spawn(*command, **kwargs):
        commands.append(command)
        return SimpleNamespace(wait=wait)

    process = SimpleNamespace(pid=1234, returncode=None)
    monkeypatch.setattr("mini_agent.tools.shell_tool.asyncio.create_subprocess_exec", spawn)
    await _terminate_windows(process)
    assert Path(commands[0][0]).name == "taskkill.exe"
    assert commands[0][1:] == ("/T", "/F", "/PID", "1234")


def _running_process(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    if sys.platform == "linux":
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[-1].split()[0]
        except FileNotFoundError:
            return False
        return state not in {"Z", "X"}
    return True


# 终止命令时，即使子进程忽略终止信号也能将其清理。
@pytest.mark.skipif(os.name != "posix", reason="Checks POSIX process-group state.")
@pytest.mark.parametrize("interrupt", ["timeout", "cancel"])
@pytest.mark.asyncio
async def test_shell_terminates_descendant_that_ignores_sigterm(tmp_path, interrupt):
    pid_path = tmp_path / "child-pid"
    child_code = (
        "import os, pathlib, signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"pathlib.Path({str(pid_path)!r}).write_text(str(os.getpid())); time.sleep(60)"
    )
    parent_code = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child_code!r}]).wait()"
    command = shell_python(parent_code)
    tool = RunShellTool(WorkspaceSandbox(tmp_path))
    if interrupt == "cancel":
        call = ToolUseBlock(call_id="shell", name="run_shell", raw_arguments=json.dumps({"command": command}))
        provider = MockProvider([[ToolCallReady(index=0, call=call), MessageDone()]])
        event = asyncio.Event()

        async def confirm(_):
            return True

        runner = AgentRunner(provider, ToolRegistry([tool]), confirm=confirm)
        work = asyncio.create_task(runner.run_turn("Start shell", cancel_event=event))
    else:
        work = asyncio.create_task(tool.run(RunShellArguments(command=command, timeout=1.5)))

    pid = None
    try:
        for _ in range(120):
            if pid_path.exists() and (value := pid_path.read_text()):
                pid = int(value)
                break
            await asyncio.sleep(0.01)
        assert pid is not None and _running_process(pid)
        if interrupt == "cancel":
            event.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(work, timeout=5)
            result = runner.history[-1].tool_results[0]
            assert result.status == "cancelled" and result.is_error
            assert "side effects" in result.content.lower() and "before execution" not in result.content
        else:
            output = await asyncio.wait_for(work, timeout=5)
            assert json.loads(output.content)["timed_out"]
        for _ in range(100):
            if not _running_process(pid):
                break
            await asyncio.sleep(0.01)
        assert not _running_process(pid)
    finally:
        if not work.done():
            work.cancel()
            with suppress(asyncio.CancelledError):
                await work
        if pid is not None and _running_process(pid):
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


# 启动时显示会话 ID，用该 ID 恢复时能加载之前的对话。
def test_cli_announces_session_and_resume_reloads_conversation(tmp_path):
    first = CliRunner().invoke(app, input="store this\n/exit\n")
    assert first.exit_code == 0, first.output
    session, = (tmp_path / ".sessions").glob("*.jsonl")
    assert f"Session ID: {session.stem}" in first.output
    resumed = CliRunner().invoke(app, ["--resume", session.stem], input="continue\n/exit\n")
    assert resumed.exit_code == 0, resumed.output
    with SessionJournal(session.parent, session.stem) as journal:
        assert [m.text for m in journal.history if m.role == "user"] == ["store this", "continue"]


# 执行时按 Ctrl+C 取消当前任务，空闲时再按则退出程序。
@pytest.mark.skipif(os.name != "posix", reason="Sends real POSIX SIGINT to the CLI subprocess.")
@pytest.mark.parametrize("waiting_for", ["stream", "confirmation"])
@pytest.mark.asyncio
async def test_cli_sigint_cancels_active_work_then_exits_at_idle(tmp_path, waiting_for):
    source = dedent('''
        import asyncio
        from contextlib import asynccontextmanager
        from mini_agent import cli
        from mini_agent.schema.events import MessageDone, TextDelta, ToolCallReady
        from mini_agent.schema.message import ToolUseBlock

        class Script:
            async def stream(self, messages, tools, cancel_event):
                if messages[-1].text == 'stream':
                    yield TextDelta(text='stream is active.')
                    await asyncio.Future()
                elif messages[-1].text == 'confirmation':
                    yield ToolCallReady(index=0, call=ToolUseBlock(
                        call_id='write', name='write_file', raw_arguments='{"path":"new.txt","content":"data"}',
                    ))
                else:
                    yield TextDelta(text='Second turn works.')
                yield MessageDone()

        @asynccontextmanager
        async def provider(settings):
            yield Script()

        cli.open_provider = provider
        cli.main()
    ''')
    src = Path(__file__).resolve().parents[1] / "src"
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-c", source, cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(src), "MINI_AGENT_PROVIDER": "mock"},
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )

    async def expect(text):
        return await asyncio.wait_for(proc.stdout.readuntil(text), timeout=8)

    try:
        await expect(b"you> ")
        proc.stdin.write((waiting_for + "\n").encode())
        await proc.stdin.drain()
        await expect(b"stream is active." if waiting_for == "stream" else b"Allow this operation?")
        proc.send_signal(signal.SIGINT)
        await expect(b"[cancelled by user]")
        await expect(b"you> ")
        proc.stdin.write(b"again\n")
        await proc.stdin.drain()
        await expect(b"Second turn works.")
        await expect(b"you> ")
        proc.send_signal(signal.SIGINT)
        assert await asyncio.wait_for(proc.wait(), timeout=5) == 0
        assert not (tmp_path / "new.txt").exists()
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
