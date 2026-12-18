from collections.abc import Sequence
from unicodedata import category

from rich.console import Console
from rich.text import Text

from mini_agent.observability.logger import SecretMasker
from mini_agent.schema.message import Message, TokenUsage, ToolResultBlock, ToolUseBlock


def _visible(text: str) -> str:
    return "".join(
        repr(char)[1:-1] if char not in "\n\t" and category(char) in {"Cc", "Cf"} else char
        for char in text
    )


class TerminalRenderer:
    def __init__(self, masker: SecretMasker, console: Console | None = None) -> None:
        self.masker = masker
        self.console = console if console is not None else Console()
        self._pending = ""
        self._text_active = False

    def status(self, message: str, *, style: str = "dim") -> None:
        self.console.print(Text(_visible(self.masker.mask(message)), style=style))

    def text(self, delta: str) -> None:
        if not self._text_active:
            self.console.print(Text("assistant> ", style="bold cyan"), end="")
            self._text_active = True
        safe, self._pending = self.masker.split_stream(self._pending + delta)
        self.console.print(Text(_visible(safe)), end="", soft_wrap=True)

    def finish_text(self) -> None:
        if self._text_active:
            self.console.print(Text(_visible(self.masker.mask(self._pending))), soft_wrap=True)
            self._pending = ""
            self._text_active = False

    def tool_call(self, call: ToolUseBlock) -> None:
        self.finish_text()
        arguments = self._summary(call.raw_arguments)
        self.status(f"tool> {call.name} {arguments}", style="bold yellow")

    def tool_result(self, result: ToolResultBlock) -> None:
        summary = self._summary(result.content)
        self.status(f"result> {result.name} [{result.status}] {summary}", style="yellow")

    def action_preview(self, preview: str) -> None:
        self.finish_text()
        self.console.print(Text(_visible(self.masker.mask(preview))), soft_wrap=True)

    def usage(
        self, messages: Sequence[Message], *, failed: bool = False,
        summary_usage: Sequence[TokenUsage | None] = (),
    ) -> None:
        reported = [message.usage for message in messages if message.role == "assistant"]
        reported.extend(summary_usage)
        usage = [item for item in reported if item is not None]
        if not usage:
            self.status("Tokens  input unavailable  output unavailable")
            return
        partial = " (partial)" if failed or len(usage) != len(reported) else ""
        input_tokens = sum(item.input_tokens for item in usage)
        output_tokens = sum(item.output_tokens for item in usage)
        self.status(f"Tokens  input {input_tokens}  output {output_tokens}{partial}")

    def _summary(self, content: str) -> str:
        preview = " ".join(self.masker.mask(content).split())
        return preview[:157] + "…" if len(preview) > 160 else preview
