from asyncio import Event
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from mini_agent.schema.events import StreamEvent, ToolCallDelta
from mini_agent.schema.message import Message, ToolUseBlock
from mini_agent.tools.base import ToolSpec


class ProviderError(Exception):
    """A model request or response failed."""


class RetryableProviderError(ProviderError):
    """The request can be retried after a transient failure."""


class NonRetryableProviderError(ProviderError):
    """Retrying the same request is unlikely to succeed."""


@dataclass
class ToolCallBuffer:
    call_id: str | None = None
    name: str | None = None
    initial_arguments: str = ""
    fragments: list[str] = field(default_factory=list)

    def append(self, event: ToolCallDelta) -> None:
        if event.call_id is not None:
            self.call_id = event.call_id
        if event.name is not None:
            self.name = event.name
        if event.arguments_delta:
            self.fragments.append(event.arguments_delta)

    @property
    def raw_arguments(self) -> str:
        return "".join(self.fragments) if self.fragments else self.initial_arguments

    def build(self) -> ToolUseBlock:
        if not self.call_id or not self.name:
            raise NonRetryableProviderError("A streamed tool call is missing its ID or name.")
        return ToolUseBlock(call_id=self.call_id, name=self.name, raw_arguments=self.raw_arguments)


class BaseProvider(Protocol):
    def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        cancel_event: Event,
    ) -> AsyncIterator[StreamEvent]:
        """Yield a single response and end its event stream with MessageDone."""
