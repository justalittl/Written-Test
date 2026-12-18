import asyncio
from collections.abc import AsyncIterator, Sequence
from json import JSONDecodeError
from typing import Any

import openai
from httpx import NetworkError, RemoteProtocolError, TimeoutException

from mini_agent.providers.base import RetryableProviderError, ToolCallBuffer
from mini_agent.providers.retry import api_error
from mini_agent.schema.events import MessageDone, StreamEvent, TextDelta, ToolCallDelta, ToolCallReady
from mini_agent.schema.message import Message, TokenUsage
from mini_agent.schema.tool_input import decode_tool_input
from mini_agent.tools.base import ToolSpec


def _replay_arguments(raw: str) -> str:
    try:
        decode_tool_input(raw)
    except (ValueError, RecursionError):
        return "{}"
    return raw


def to_openai_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for message in messages:
        if message.tool_results:
            result.extend(
                {"role": "tool", "tool_call_id": block.call_id, "content": block.content}
                for block in message.tool_results
            )
            continue

        translated: dict[str, Any] = {"role": message.role}
        calls = message.tool_calls
        if message.text or not calls:
            translated["content"] = message.text
        if calls:
            translated["tool_calls"] = [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": _replay_arguments(call.raw_arguments)},
                }
                for call in calls
            ]
        result.append(translated)
    return result


class OpenAIProvider:
    def __init__(self, client: openai.AsyncOpenAI, model: str, *, include_usage: bool = True) -> None:
        self.client = client
        self.model = model
        self.include_usage = include_usage

    async def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[StreamEvent]:
        if cancel_event.is_set():
            raise asyncio.CancelledError
        options: dict[str, Any] = {}
        if self.include_usage:
            options["stream_options"] = {"include_usage": True}
        if tools:
            options["tools"] = [
                {"type": "function", "function": {
                    "name": tool.name, "description": tool.description, "parameters": tool.input_schema,
                }}
                for tool in tools
            ]

        calls: dict[int, ToolCallBuffer] = {}
        finish_reason = None
        usage = None
        try:
            response = await self.client.chat.completions.create(
                model=self.model, messages=to_openai_messages(messages), stream=True, **options,
            )
            async with response:
                async for chunk in response:
                    if cancel_event.is_set():
                        raise asyncio.CancelledError
                    if chunk.usage is not None:
                        usage = TokenUsage(
                            input_tokens=chunk.usage.prompt_tokens,
                            output_tokens=chunk.usage.completion_tokens,
                        )
                    for choice in chunk.choices:
                        if choice.index != 0:
                            continue
                        if choice.finish_reason is not None:
                            finish_reason = choice.finish_reason
                        if choice.delta is None:
                            continue
                        text = choice.delta.content or getattr(choice.delta, "refusal", None)
                        if text:
                            yield TextDelta(text=text)
                        for call in choice.delta.tool_calls or ():
                            if call.index not in calls:
                                calls[call.index] = ToolCallBuffer()
                            function = call.function
                            calls[call.index].append(ToolCallDelta(
                                index=call.index,
                                call_id=call.id,
                                name=function.name if function else None,
                                arguments_delta=(function.arguments or "") if function else "",
                            ))
        except (openai.APITimeoutError, TimeoutException):
            raise RetryableProviderError("OpenAI request timed out.") from None
        except (openai.APIConnectionError, NetworkError, RemoteProtocolError):
            raise RetryableProviderError("OpenAI connection failed.") from None
        except openai.APIError as error:
            raise api_error("OpenAI", status=getattr(error, "status_code", None), body=error.body) from None
        except JSONDecodeError:
            raise api_error("OpenAI") from None

        if cancel_event.is_set():
            raise asyncio.CancelledError
        if finish_reason is None:
            raise RetryableProviderError("OpenAI stream ended before a finish reason arrived.")
        for index in sorted(calls):
            yield ToolCallReady(index=index, call=calls[index].build())
        yield MessageDone(finish_reason=finish_reason, usage=usage)
