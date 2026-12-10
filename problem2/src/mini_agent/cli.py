import asyncio
from itertools import repeat

import typer

from mini_agent.agent.loop import DEFAULT_MAX_STEPS, AgentRunner
from mini_agent.providers.mock_provider import MockProvider
from mini_agent.schema.events import MessageDone, TextDelta

app = typer.Typer(help="Mini Code Agent mock REPL.")


async def repl(runner: AgentRunner) -> None:
    def print_text(text: str) -> None:
        typer.echo(text, nl=False)

    while True:
        try:
            prompt = (await asyncio.to_thread(input, "you> ")).strip()
        except EOFError:
            return
        if prompt == "/exit":
            return
        if not prompt:
            continue

        result = await runner.run_turn(prompt, on_text=print_text)
        typer.echo()
        if result.status == "max_steps":
            typer.echo(result.text)


@app.command()
def run(
    max_steps: int = typer.Option(DEFAULT_MAX_STEPS, min=1, help="Maximum model steps per turn."),
) -> None:
    response = (
        TextDelta(text="This is a scripted mock response."),
        MessageDone(finish_reason="stop"),
    )
    runner = AgentRunner(MockProvider(repeat(response)), max_steps=max_steps)
    typer.echo("Mock provider ready. Enter /exit to quit.")
    asyncio.run(repl(runner))


def main() -> None:
    app()
