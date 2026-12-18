import asyncio
import json
import os
import signal
import subprocess
from contextlib import suppress
from functools import partial
from pathlib import Path

from pydantic import Field

from mini_agent.tools.base import ConfirmedTool, PreparedAction, ToolArguments, ToolError, ToolOutput
from mini_agent.tools.output import OutputBuffer, OutputLimits
from mini_agent.tools.sandbox import WorkspaceSandbox


class RunShellArguments(ToolArguments):
    command: str = Field(min_length=1, description="Shell command to run in the workspace.")
    timeout: float = Field(default=60, gt=0, allow_inf_nan=False, description="Timeout in seconds.")


async def _drain(stream: asyncio.StreamReader, output: OutputBuffer) -> None:
    while chunk := await stream.read(65536):
        output.append(chunk)


async def _terminate_windows(process: asyncio.subprocess.Process) -> None:
    executable = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "taskkill.exe"
    try:
        killer = await asyncio.create_subprocess_exec(
            str(executable), "/T", "/F", "/PID", str(process.pid),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            await asyncio.wait_for(killer.wait(), timeout=5)
        except asyncio.TimeoutError:
            with suppress(ProcessLookupError):
                killer.kill()
            await killer.wait()
    except OSError:
        pass
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.kill()


async def _terminate_process_tree(process: asyncio.subprocess.Process) -> None:
    if os.name == "nt":
        await _terminate_windows(process)
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        await asyncio.sleep(0.2)
        # The group leader may already have exited while a grandchild still runs.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)


def _split_limit(limit: int, stdout: int, stderr: int) -> tuple[int, int]:
    reserved_stderr = min(stderr, limit // 2)
    kept_stdout = min(stdout, limit - reserved_stderr)
    return kept_stdout, min(stderr, limit - kept_stdout)


class RunShellTool(ConfirmedTool[RunShellArguments]):
    name = "run_shell"
    description = "Run a shell command from the workspace and return exit code, stdout, and stderr."
    args_model = RunShellArguments

    def __init__(self, sandbox: WorkspaceSandbox, limits: OutputLimits = OutputLimits()) -> None:
        self.sandbox = sandbox
        self.limits = limits

    async def prepare(self, arguments: RunShellArguments) -> PreparedAction:
        if not arguments.command.strip() or "\x00" in arguments.command:
            raise ToolError("The shell command must be non-empty and cannot contain a NUL character.")
        return PreparedAction(
            preview=f"Run in {self.sandbox.root} (timeout {arguments.timeout:g}s)\n{arguments.command}",
            execute=partial(self._run, arguments),
            interruptible=True,
        )

    async def _run(self, arguments: RunShellArguments) -> ToolOutput:
        options = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
            else {"start_new_session": True}
        )
        launch = asyncio.create_task(asyncio.create_subprocess_shell(
            arguments.command,
            cwd=self.sandbox.root,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **options,
        ))
        cancelled_during_launch = False
        try:
            process = await asyncio.shield(launch)
        except asyncio.CancelledError:
            cancelled_during_launch = True
            process = await launch
        assert process.stdout is not None and process.stderr is not None
        stdout = OutputBuffer(self.limits)
        stderr = OutputBuffer(self.limits)
        completion = asyncio.gather(_drain(process.stdout, stdout), _drain(process.stderr, stderr), process.wait())
        timed_out = False
        try:
            if cancelled_during_launch:
                raise asyncio.CancelledError
            await asyncio.wait_for(asyncio.shield(completion), timeout=arguments.timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError) as error:
            await _terminate_process_tree(process)
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(completion, timeout=1)
            if isinstance(error, asyncio.CancelledError):
                raise
            timed_out = True

        stdout_size, stderr_size = stdout.retained, stderr.retained
        stdout_lines, stderr_lines = _split_limit(self.limits.lines, stdout_size.lines, stderr_size.lines)
        stdout_bytes, stderr_bytes = _split_limit(self.limits.bytes, stdout_size.bytes, stderr_size.bytes)
        captured_stdout = stdout.render(
            retry_hint="可缩小命令输出范围", limits=OutputLimits(lines=stdout_lines, bytes=stdout_bytes),
        )
        captured_stderr = stderr.render(
            retry_hint="可缩小命令输出范围", limits=OutputLimits(lines=stderr_lines, bytes=stderr_bytes),
        )
        result = {
            "exit_code": process.returncode,
            "stdout": captured_stdout.content,
            "stderr": captured_stderr.content,
            "timed_out": timed_out,
        }
        return ToolOutput(
            content=json.dumps(result, ensure_ascii=False),
            is_error=timed_out or process.returncode != 0,
            truncated=captured_stdout.truncated or captured_stderr.truncated,
            source_limits=self.limits,
        )
