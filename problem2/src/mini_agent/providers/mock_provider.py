import asyncio
from collections.abc import AsyncIterator, Iterable, Sequence
from dataclasses import dataclass

from mini_agent.providers.base import NonRetryableProviderError
from mini_agent.schema.events import StreamEvent
from mini_agent.schema.message import Message
from mini_agent.tools.base import ToolSpec


@dataclass(frozen=True)
class MockRequest:
    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...]


MockResponse = Sequence[StreamEvent | Exception] | Exception


class MockProvider:
    """Consume one scripted response for each request and record its inputs."""

    def __init__(self, responses: Iterable[MockResponse]) -> None:
        self._responses = iter(responses)
        self.requests: list[MockRequest] = []

    async def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[StreamEvent]:
        if cancel_event.is_set():
            raise asyncio.CancelledError
        self.requests.append(MockRequest(
            messages=tuple(message.model_copy(deep=True) for message in messages),
            tools=tuple(tool.model_copy(deep=True) for tool in tools),
        ))
        response = next(self._responses, None)
        if response is None:
            raise NonRetryableProviderError("The mock provider has no scripted response left.")
        if isinstance(response, Exception):
            raise response
        for event in response:
            await asyncio.sleep(0)
            if cancel_event.is_set():
                raise asyncio.CancelledError
            if isinstance(event, Exception):
                raise event
            yield event
