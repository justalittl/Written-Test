import asyncio
import random
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

from mini_agent.providers.base import (
    BaseProvider,
    NonRetryableProviderError,
    ProviderError,
    RetryableProviderError,
)
from mini_agent.schema.events import StreamEvent
from mini_agent.schema.message import Message
from mini_agent.tools.base import ToolSpec


def api_error(provider: str, *, status: int | None = None, body: object = None) -> ProviderError:
    # Stream errors may be delivered in the body of a successful HTTP response.
    if status is None or status == 200:
        status = None
        if isinstance(body, dict):
            error = body.get("error", body)
            if isinstance(error, dict):
                kind = error.get("type")
                status = {
                    "invalid_request_error": 400,
                    "authentication_error": 401,
                    "permission_error": 403,
                    "rate_limit_error": 429,
                    "api_error": 500,
                    "server_error": 500,
                    "overloaded_error": 529,
                }.get(kind if isinstance(kind, str) else "")
    if status == 429:
        return RetryableProviderError(f"{provider} HTTP 429. The request was rate limited.")
    if status == 408 or (status is not None and 500 <= status <= 599):
        return RetryableProviderError(f"{provider} HTTP {status}. The provider is temporarily unavailable.")

    advice = {
        400: "Check the model and request parameters.",
        401: "Check the provider API key.",
        403: "Check the API key's permissions for this model.",
        404: "Check the model and base URL.",
    }
    if status is not None:
        return NonRetryableProviderError(f"{provider} HTTP {status}. {advice.get(status, 'The request failed.')}")
    return NonRetryableProviderError(f"{provider} returned an invalid streaming response.")


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 3
    initial_delay: float = 0.5
    max_delay: float = 8.0
    jitter: float = 0.25


class RetryingProvider:
    def __init__(self, provider: BaseProvider, policy: RetryPolicy = RetryPolicy()) -> None:
        self.provider = provider
        self.policy = policy

    async def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[StreamEvent]:
        delay = self.policy.initial_delay
        for attempt in range(self.policy.max_retries + 1):
            if cancel_event.is_set():
                raise asyncio.CancelledError
            emitted = False
            try:
                async for event in self.provider.stream(messages, tools, cancel_event):
                    emitted = True
                    yield event
                return
            except RetryableProviderError as error:
                if cancel_event.is_set():
                    raise asyncio.CancelledError from None
                if emitted:
                    raise NonRetryableProviderError(
                        f"{error} The stream ended after output had begun."
                    ) from None
                if attempt == self.policy.max_retries:
                    raise
            wait = min(self.policy.max_delay, delay + random.uniform(0, self.policy.jitter))
            try:
                await asyncio.wait_for(cancel_event.wait(), timeout=wait)
            except asyncio.TimeoutError:
                delay = min(self.policy.max_delay, delay * 2)
            else:
                raise asyncio.CancelledError
