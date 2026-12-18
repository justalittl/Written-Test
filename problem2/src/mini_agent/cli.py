import asyncio
import logging
import os
import signal
import stat
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from itertools import repeat
from pathlib import Path
from threading import Thread
from typing import Annotated

import anthropic
import openai
import typer

from mini_agent.agent.loop import AgentRunner, await_or_cancel
from mini_agent.config import (
    ConfigError, Settings, load_settings, mask_key_preview, model_keys, needs_deepseek_setup,
    save_deepseek_env, switched_settings,
)
from mini_agent.context.session import SessionError, SessionJournal
from mini_agent.observability.logger import JsonlLogger, LoggedProvider, SecretMasker
from mini_agent.observability.renderer import TerminalRenderer
from mini_agent.providers.anthropic_provider import AnthropicProvider
from mini_agent.providers.base import BaseProvider, ProviderError
from mini_agent.providers.mock_provider import MockProvider
from mini_agent.providers.openai_provider import OpenAIProvider
from mini_agent.providers.retry import RetryPolicy, RetryingProvider
from mini_agent.schema.events import MessageDone, TextDelta
from mini_agent.tools.base import ToolError, ToolRegistry
from mini_agent.tools.fs_tools import EditFileTool, GrepTool, ListFilesTool, ReadFileTool, WriteFileTool
from mini_agent.tools.output import OutputLimits
from mini_agent.tools.sandbox import WorkspaceSandbox
from mini_agent.tools.shell_tool import RunShellTool

app = typer.Typer(help="Mini Code Agent interactive CLI.")


class _TerminalInput:
    def __init__(self) -> None:
        self._buffer = bytearray()
        self._pending: asyncio.Future[str | None] | None = None

    async def read(self, prompt: str) -> str:
        typer.echo(prompt, nl=False)
        stdin = sys.stdin
        if os.name == "nt" and stdin.isatty():
            return await self._read_windows()
        if os.name == "posix":
            # A blocked input() thread can hold stdin's lock at interpreter shutdown.
            # Use cancellable readiness notifications for terminals and pipes.
            try:
                fd = stdin.fileno()
                mode = os.fstat(fd).st_mode
            except (AttributeError, OSError, ValueError):
                pass  # In-memory input streams have no file descriptor.
            else:
                if stdin.isatty() or stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode):
                    return await self._read_posix(fd, stdin.encoding or "utf-8")
        return await self._read_pipe()

    async def _read_posix(self, fd: int, encoding: str) -> str:
        loop = asyncio.get_running_loop()
        while (end := self._buffer.find(b"\n")) < 0:
            ready = loop.create_future()

            def readable() -> None:
                if not ready.done():
                    ready.set_result(None)

            loop.add_reader(fd, readable)
            try:
                await ready
                chunk = os.read(fd, 4096)
            finally:
                loop.remove_reader(fd)
            if not chunk:
                if not self._buffer:
                    raise EOFError
                end = len(self._buffer)
                break
            self._buffer.extend(chunk)
        line = self._buffer[:end]
        del self._buffer[:end + 1]
        return line.decode(encoding, errors="replace")

    async def _read_windows(self) -> str:
        import msvcrt

        chars: list[str] = []
        while True:
            if not msvcrt.kbhit():
                await asyncio.sleep(0.025)
                continue
            char = msvcrt.getwch()
            if char == "\r":
                typer.echo()
                return "".join(chars)
            if char == "\x1a":
                raise EOFError
            if char in ("\0", "\xe0"):
                msvcrt.getwch()
            elif char == "\b":
                if chars:
                    chars.pop()
                    typer.echo("\b \b", nl=False)
            elif char >= " ":
                chars.append(char)
                typer.echo(char, nl=False)

    async def _read_pipe(self) -> str:
        loop = asyncio.get_running_loop()
        if self._pending is None:
            pending = self._pending = loop.create_future()

            def read_line() -> None:
                try:
                    line = input()
                except (EOFError, OSError):
                    line = None
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(pending.set_result, line)

            # A pipe may stay open after SIGINT. Keep one reader so it cannot consume
            # the next prompt's line after a cancelled confirmation.
            Thread(target=read_line, daemon=True).start()
        line = await asyncio.shield(self._pending)
        self._pending = None
        if line is None:
            raise EOFError
        return line


class _Interrupts:
    def __init__(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.exit = asyncio.Event()
        self.turn: asyncio.Event | None = None
        self._last = float("-inf")

    def receive(self) -> None:
        now = self.loop.time()
        if self.turn is None or now - self._last <= 1.5:
            self.exit.set()
        if self.turn is not None:
            self.turn.set()
        self._last = now


@asynccontextmanager
async def open_provider(settings: Settings) -> AsyncIterator[BaseProvider]:
    if settings.provider == "mock":
        response = (
            TextDelta(text="This is a scripted mock response."),
            MessageDone(finish_reason="stop"),
        )
        yield MockProvider(repeat(response))
        return

    assert settings.api_key is not None and settings.model is not None
    api_key = settings.api_key.get_secret_value()
    base_url = str(settings.base_url) if settings.base_url else None
    if settings.provider in ("openai", "deepseek"):
        async with openai.AsyncOpenAI(
            api_key=api_key, base_url=base_url, timeout=settings.timeout, max_retries=0,
        ) as client:
            yield OpenAIProvider(client, settings.model, include_usage=settings.openai_include_usage)
    else:
        async with anthropic.AsyncAnthropic(
            api_key=api_key, base_url=base_url, timeout=settings.timeout, max_retries=0,
        ) as client:
            yield AnthropicProvider(client, settings.model, max_tokens=settings.max_output_tokens)


async def repl(
    runner: AgentRunner, renderer: TerminalRenderer, terminal: _TerminalInput, interrupts: _Interrupts,
    *, provider_name: str, switch_model: Callable[[str], Awaitable[Settings]],
) -> None:
    while not interrupts.exit.is_set():
        try:
            prompt = (await await_or_cancel(terminal.read("you> "), interrupts.exit)).strip()
        except EOFError:
            return
        except asyncio.CancelledError:
            if interrupts.exit.is_set():
                return
            raise
        if prompt == "/exit":
            return
        if not prompt:
            continue
        command, *args = prompt.split(maxsplit=1)
        if command == "/model":
            try:
                selected = await switch_model(args[0] if args else "")
            except ConfigError as error:
                renderer.status(str(error), style="red")
            else:
                provider_name = selected.provider
                renderer.status(f"Switched to {provider_name}:{selected.model}.")
            continue

        start = len(runner.history)
        failed = False
        cancel_event = interrupts.turn = asyncio.Event()
        try:
            result = await runner.run_turn(
                prompt, cancel_event=cancel_event, on_text=renderer.text,
                on_tool_call=renderer.tool_call, on_tool_result=renderer.tool_result,
            )
        except asyncio.CancelledError:
            if not cancel_event.is_set():
                raise
            failed = True
            renderer.finish_text()
            renderer.status("[cancelled by user]")
        except ProviderError as error:
            failed = True
            renderer.finish_text()
            renderer.status(f"Error: {error}", style="red")
            if provider_name == "deepseek" and "HTTP 401." in str(error):
                renderer.status("运行 uv run mini-agent --setup-deepseek 重新输入 DeepSeek API Key。")
        else:
            renderer.finish_text()
            if result.status != "complete":
                renderer.status(result.text)
        finally:
            interrupts.turn = None
        renderer.usage(runner.history[start:], failed=failed, summary_usage=runner.summary_usage)


async def run_session(
    settings: Settings, max_steps: int | None, sandbox: WorkspaceSandbox, yes: bool, resume: str | None = None,
    *, env_path: Path = Path(".env"),
) -> None:
    # 1. 收集密钥，方便在输出中隐藏它们。
    keys = model_keys(env_path)
    secrets = [settings.api_key.get_secret_value()] if settings.api_key else []
    secrets.extend(key.get_secret_value() for key in keys.values())
    masker = SecretMasker.from_environment(secrets)

    # 2. 准备终端的输出和输入。
    renderer = TerminalRenderer(masker)
    terminal = _TerminalInput()

    # 只保留这些库的警告和错误，减少敏感信息泄露。
    for name in ("openai", "anthropic", "httpx", "httpx2", "httpcore", "httpcore2"):
        logging.getLogger(name).setLevel(logging.WARNING)

    # 3. 定义工具执行前的确认流程。传入 --yes 时自动同意。
    async def confirm(preview: str) -> bool:
        renderer.action_preview(preview)
        if yes:
            return True
        while True:
            try:
                answer = (await terminal.read("Allow this operation? [y/N]: ")).strip().lower()
            except EOFError:
                return False
            if answer in {"y", "yes"}:
                return True
            if answer in {"", "n", "no"}:
                return False
            renderer.status("Enter y or n.")

    # 4. 限制工具输出大小，注册可用工具。
    limits = OutputLimits(lines=settings.max_tool_output_lines, bytes=settings.max_tool_output_bytes)
    registry = ToolRegistry([
        ListFilesTool(sandbox, limits),
        ReadFileTool(sandbox, limits),
        WriteFileTool(sandbox),
        EditFileTool(sandbox),
        GrepTool(sandbox, limits),
        RunShellTool(sandbox, limits),
    ])

    # 5. 接管 Ctrl+C，让会话处理中断。
    interrupts = _Interrupts()
    previous_handler = signal.signal(signal.SIGINT, lambda *_: interrupts.loop.call_soon_threadsafe(interrupts.receive))

    # 6. 新建或恢复会话，准备日志和重试策略。
    try:
        with SessionJournal(Path(".sessions"), resume, masker=masker) as journal:
            async with AsyncExitStack() as active:
                logger = JsonlLogger(settings.log_path, masker)
                policy = RetryPolicy(max_retries=settings.max_retries)

                # 7. 创建模型客户端，给模型调用加上日志和重试功能。
                async def activate(profile: Settings) -> BaseProvider:
                    # 先创建新客户端，成功后再关闭旧客户端。
                    async with AsyncExitStack() as pending:
                        try:
                            provider = await pending.enter_async_context(open_provider(profile))
                        except (ValueError, OSError, openai.OpenAIError, anthropic.AnthropicError, ProviderError):
                            raise ConfigError("Could not initialize the model client. Check its configuration.") from None
                        await active.aclose()
                        active.push_async_callback(pending.pop_all().aclose)
                    logged = LoggedProvider(provider, logger, name=profile.provider, model=profile.model)
                    return RetryingProvider(logged, policy)

                # 8. 用户输入 /model 时，替换当前的模型客户端。
                async def switch_model(target: str) -> Settings:
                    profile = switched_settings(settings, keys, target)
                    runner.provider = await activate(profile)
                    return profile

                # 9. 组装 AgentRunner，它的 run_turn 方法负责小循环。
                runner = AgentRunner(
                    await activate(settings),
                    registry,
                    max_steps=max_steps if max_steps is not None else settings.max_steps,
                    context_window=settings.context_window,
                    output_limits=limits,
                    confirm=confirm,
                    session=journal,
                )

                # 10. 显示启动信息，进入大循环。
                name = {"mock": "Mock", "openai": "OpenAI", "anthropic": "Anthropic", "deepseek": "DeepSeek"}[
                    settings.provider
                ]
                renderer.status(f"{name} provider ready. Enter /exit to quit.")
                renderer.status("Switch models with /model openai:<model> or /model anthropic:<model>.")
                renderer.status(f"Session ID: {journal.id}")
                await repl(
                    runner, renderer, terminal, interrupts, provider_name=settings.provider, switch_model=switch_model,
                )
    finally:
        # 会话结束后，恢复原来的 Ctrl+C 处理方式。
        signal.signal(signal.SIGINT, previous_handler)


@app.command()
def run(
    max_steps: Annotated[int | None, typer.Option(min=1, help="Maximum model steps per turn.")] = None,
    config: Annotated[Path | None, typer.Option(help="Path to a JSON configuration file.")] = None,
    setup_deepseek: Annotated[
        bool, typer.Option("--setup-deepseek", help="Prompt for a DeepSeek API key and save it locally."),
    ] = False,
    env_file: Annotated[Path, typer.Option(help="Path to the local .env configuration file.")] = Path(".env"),
    workdir: Annotated[Path, typer.Option(help="Workspace directory for local tools.")] = Path("."),
    resume: Annotated[str | None, typer.Option(help="Resume a local conversation by session ID.")] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Approve tool actions without prompting.")] = False,
) -> None:
    try:
        # 1. 创建工作区沙箱，限制本地工具能访问的文件范围。
        sandbox = WorkspaceSandbox(workdir)

        # 2. 显式要求配置时提示输入密钥。自动提示仅在需要配置时触发。
        if setup_deepseek or (sys.stdin.isatty() and needs_deepseek_setup(config, env_file)):
            try:
                key = typer.prompt(
                    "请输入 DeepSeek API Key（直接回车跳过并使用 Mock 模式）",
                    hide_input=True, default="", show_default=False,
                ).strip()
            except (EOFError, KeyboardInterrupt, typer.Abort):
                # 输入结束或用户取消时，跳过密钥保存，继续启动。
                key = ""
            if key:
                save_deepseek_env(key, env_file)
                typer.echo(f"已保存 DeepSeek API Key（{mask_key_preview(key)}）。.env 已在 .gitignore 中忽略，不会上传 Git。")

        # 3. 保存密钥后再加载配置，让本次会话也能使用刚输入的密钥。
        settings = load_settings(config, env_path=env_file)
    except (ConfigError, ToolError) as error:
        # 初始化失败时，将错误写入标准错误流，并以状态码 2 退出。
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from None

    # 4. 启动异步会话。
    try:
        asyncio.run(run_session(settings, max_steps, sandbox, yes, resume, env_path=env_file))
    except (SessionError, ConfigError) as error:
        # 会话启动或运行期间，若会话错误或配置错误传到这里，就结束程序。
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from None


def main() -> None:
    app()
