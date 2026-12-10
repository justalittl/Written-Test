from asyncio import Event
from collections.abc import AsyncIterator, Sequence
from typing import Protocol

from mini_agent.schema.events import StreamEvent
from mini_agent.schema.message import Message
from mini_agent.tools.base import ToolSpec


class ProviderError(Exception):
    """A model request or response failed."""


class RetryableProviderError(ProviderError):
    """The request can be retried after a transient failure."""


class NonRetryableProviderError(ProviderError):
    """Retrying the same request is unlikely to succeed."""


class BaseProvider(Protocol):
    def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        cancel_event: Event,
    ) -> AsyncIterator[StreamEvent]:
        """Yield a single response and end its event stream with MessageDone."""
