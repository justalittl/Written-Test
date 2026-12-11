import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import anthropic
from httpx import NetworkError, RemoteProtocolError, TimeoutException

from mini_agent.providers.base import RetryableProviderError, ToolCallBuffer
from mini_agent.providers.retry import api_error
from mini_agent.schema.events import MessageDone, StreamEvent, TextDelta, ToolCallReady
from mini_agent.schema.message import Message, TextBlock, TokenUsage, ToolResultBlock, ToolUseBlock
from mini_agent.tools.base import ToolSpec


def _tool_input(call: ToolUseBlock) -> dict[str, Any]:
    try:
        data = json.loads(call.raw_arguments)
        if isinstance(data, dict):
            json.dumps(data, allow_nan=False)
            return data
    except ValueError:
        pass
    # Invalid raw input remains in canonical history and is explained by its tool result.
    return {}


def to_anthropic_messages(messages: Sequence[Message]) -> tuple[str, list[dict[str, Any]]]:
    system: list[str] = []
    result: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "system":
            system.append(message.text)
            continue
        blocks: list[dict[str, Any]] = []
        for block in message.blocks:
            if isinstance(block, TextBlock) and block.text:
                blocks.append({"type": "text", "text": block.text})
            elif isinstance(block, ToolUseBlock):
                blocks.append({
                    "type": "tool_use", "id": block.call_id, "name": block.name, "input": _tool_input(block),
                })
            elif isinstance(block, ToolResultBlock):
                tool_result: dict[str, Any] = {
                    "type": "tool_result", "tool_use_id": block.call_id, "is_error": block.is_error,
                }
                if block.content:
                    tool_result["content"] = block.content
                blocks.append(tool_result)
        if not blocks:
            continue
        if result and result[-1]["role"] == message.role:
            result[-1]["content"].extend(blocks)
        else:
            result.append({"role": message.role, "content": blocks})
    return "\n\n".join(system), result


class AnthropicProvider:
    def __init__(self, client: anthropic.AsyncAnthropic, model: str, *, max_tokens: int = 4096) -> None:
        self.client = client
        self.model = model
        self.max_tokens = max_tokens

    async def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[StreamEvent]:
        if cancel_event.is_set():
            raise asyncio.CancelledError
        system, translated = to_anthropic_messages(messages)
        options: dict[str, Any] = {}
        if system:
            options["system"] = system
        if tools:
            options["tools"] = [tool.model_dump(mode="json") for tool in tools]

        calls: dict[int, ToolCallBuffer] = {}
        closed_calls: set[int] = set()
        stopped = False
        finish_reason = None
        input_tokens = output_tokens = 0
        has_usage = False
        try:
            response = await self.client.messages.create(
                model=self.model, messages=translated, max_tokens=self.max_tokens, stream=True, **options,
            )
            async with response:
                async for event in response:
                    if cancel_event.is_set():
                        raise asyncio.CancelledError
                    if event.type == "message_start":
                        usage = event.message.usage
                        input_tokens = usage.input_tokens
                        input_tokens += getattr(usage, "cache_creation_input_tokens", None) or 0
                        input_tokens += getattr(usage, "cache_read_input_tokens", None) or 0
                        output_tokens = usage.output_tokens
                        has_usage = True
                    elif event.type == "content_block_start":
                        block = event.content_block
                        if block.type == "tool_use":
                            calls[event.index] = ToolCallBuffer(
                                call_id=block.id,
                                name=block.name,
                                initial_arguments=json.dumps(block.input, ensure_ascii=False),
                            )
                        elif block.type == "text" and block.text:
                            yield TextDelta(text=block.text, index=event.index)
                    elif event.type == "content_block_delta":
                        delta = event.delta
                        if delta.type == "text_delta" and delta.text:
                            yield TextDelta(text=delta.text, index=event.index)
                        elif delta.type == "input_json_delta" and event.index in calls and delta.partial_json:
                            calls[event.index].fragments.append(delta.partial_json)
                    elif event.type == "content_block_stop" and event.index in calls:
                        closed_calls.add(event.index)
                    elif event.type == "message_delta":
                        if event.delta.stop_reason is not None:
                            finish_reason = event.delta.stop_reason
                        output_tokens = event.usage.output_tokens
                        has_usage = True
                    elif event.type == "message_stop":
                        stopped = True
                        break
        except (anthropic.APITimeoutError, TimeoutException):
            raise RetryableProviderError("Anthropic request timed out.") from None
        except (anthropic.APIConnectionError, NetworkError, RemoteProtocolError):
            raise RetryableProviderError("Anthropic connection failed.") from None
        except anthropic.APIError as error:
            raise api_error("Anthropic", status=getattr(error, "status_code", None), body=error.body) from None
        except json.JSONDecodeError:
            raise api_error("Anthropic") from None

        if cancel_event.is_set():
            raise asyncio.CancelledError
        if not stopped or (closed_calls != calls.keys() and finish_reason != "max_tokens"):
            raise RetryableProviderError("Anthropic stream ended before the response was complete.")
        for index in sorted(calls):
            yield ToolCallReady(index=index, call=calls[index].build())
        usage = TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens) if has_usage else None
        yield MessageDone(finish_reason=finish_reason, usage=usage)
