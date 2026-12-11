import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from itertools import repeat
from pathlib import Path
from typing import Annotated

import anthropic
import openai
import typer

from mini_agent.agent.loop import AgentRunner
from mini_agent.config import ConfigError, Settings, load_settings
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
    if settings.provider == "openai":
        async with openai.AsyncOpenAI(
            api_key=api_key, base_url=base_url, timeout=settings.timeout, max_retries=0,
        ) as client:
            yield OpenAIProvider(client, settings.model, include_usage=settings.openai_include_usage)
    else:
        async with anthropic.AsyncAnthropic(
            api_key=api_key, base_url=base_url, timeout=settings.timeout, max_retries=0,
        ) as client:
            yield AnthropicProvider(client, settings.model, max_tokens=settings.max_output_tokens)


async def repl(runner: AgentRunner, renderer: TerminalRenderer) -> None:
    while True:
        try:
            prompt = (await asyncio.to_thread(input, "you> ")).strip()
        except EOFError:
            return
        if prompt == "/exit":
            return
        if not prompt:
            continue

        start = len(runner.history)
        failed = False
        try:
            result = await runner.run_turn(
                prompt, on_text=renderer.text,
                on_tool_call=renderer.tool_call, on_tool_result=renderer.tool_result,
            )
        except ProviderError as error:
            failed = True
            renderer.finish_text()
            renderer.status(f"Error: {error}", style="red")
        else:
            renderer.finish_text()
            if result.status == "max_steps":
                renderer.status(result.text)
        renderer.usage(runner.history[start:], failed=failed, summary_usage=runner.summary_usage)


async def run_session(settings: Settings, max_steps: int | None, sandbox: WorkspaceSandbox, yes: bool) -> None:
    secrets = [settings.api_key.get_secret_value()] if settings.api_key else []
    masker = SecretMasker.from_environment(secrets)
    renderer = TerminalRenderer(masker)
    # Route payload logging through the masker even when SDK debug flags are set.
    for name in ("openai", "anthropic", "httpx", "httpx2", "httpcore", "httpcore2"):
        logging.getLogger(name).setLevel(logging.WARNING)

    async def confirm(preview: str) -> bool:
        renderer.action_preview(preview)
        if yes:
            return True
        try:
            return await asyncio.to_thread(typer.confirm, "Allow this operation?", default=False)
        except (EOFError, typer.Abort):
            return False

    limits = OutputLimits(lines=settings.max_tool_output_lines, bytes=settings.max_tool_output_bytes)
    registry = ToolRegistry([
        ListFilesTool(sandbox, limits),
        ReadFileTool(sandbox, limits),
        WriteFileTool(sandbox),
        EditFileTool(sandbox),
        GrepTool(sandbox, limits),
        RunShellTool(sandbox, limits),
    ])
    async with open_provider(settings) as provider:
        logged = LoggedProvider(
            provider, JsonlLogger(settings.log_path, masker), name=settings.provider, model=settings.model,
        )
        runner = AgentRunner(
            RetryingProvider(logged, RetryPolicy(max_retries=settings.max_retries)),
            registry,
            max_steps=max_steps if max_steps is not None else settings.max_steps,
            context_window=settings.context_window,
            output_limits=limits,
            confirm=confirm,
        )
        name = {"mock": "Mock", "openai": "OpenAI", "anthropic": "Anthropic"}[settings.provider]
        renderer.status(f"{name} provider ready. Enter /exit to quit.")
        await repl(runner, renderer)


@app.command()
def run(
    max_steps: Annotated[int | None, typer.Option(min=1, help="Maximum model steps per turn.")] = None,
    config: Annotated[Path | None, typer.Option(help="Path to a JSON configuration file.")] = None,
    workdir: Annotated[Path, typer.Option(help="Workspace directory for local tools.")] = Path("."),
    yes: Annotated[bool, typer.Option("--yes", help="Approve tool actions without prompting.")] = False,
) -> None:
    try:
        settings = load_settings(config)
        sandbox = WorkspaceSandbox(workdir)
    except (ConfigError, ToolError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from None
    asyncio.run(run_session(settings, max_steps, sandbox, yes))


def main() -> None:
    app()
