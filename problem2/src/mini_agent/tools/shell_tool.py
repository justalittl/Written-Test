import asyncio
import json
import os
import signal
from contextlib import suppress
from functools import partial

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


def _kill_process(process: asyncio.subprocess.Process) -> None:
    with suppress(ProcessLookupError):
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        elif process.returncode is None:
            process.kill()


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
        )

    async def _run(self, arguments: RunShellArguments) -> ToolOutput:
        process = await asyncio.create_subprocess_shell(
            arguments.command,
            cwd=self.sandbox.root,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=os.name == "posix",
        )
        assert process.stdout is not None and process.stderr is not None
        stdout = OutputBuffer(self.limits)
        stderr = OutputBuffer(self.limits)
        completion = asyncio.gather(_drain(process.stdout, stdout), _drain(process.stderr, stderr), process.wait())
        timed_out = False
        try:
            await asyncio.wait_for(asyncio.shield(completion), timeout=arguments.timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError) as error:
            _kill_process(process)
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
