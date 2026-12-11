import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import ValidationError

from mini_agent.context.compactor import DEFAULT_CONTEXT_WINDOW, ContextManager
from mini_agent.providers.base import BaseProvider, NonRetryableProviderError, ToolCallBuffer
from mini_agent.schema.events import MessageDone, TextDelta, ToolCallDelta, ToolCallReady
from mini_agent.schema.message import (
    ContentBlock,
    Message,
    TextBlock,
    TokenUsage,
    ToolResultBlock,
    ToolUseBlock,
)
from mini_agent.tools.base import ConfirmedTool, OutputLimits, ToolError, ToolOutput, ToolRegistry
from mini_agent.tools.output import truncate_tool_output

DEFAULT_MAX_STEPS = 30


@dataclass(frozen=True)
class TurnResult:
    status: Literal["complete", "max_steps"]
    text: str


class AgentRunner:
    def __init__(
        self,
        provider: BaseProvider,
        registry: ToolRegistry | None = None,
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        output_limits: OutputLimits = OutputLimits(),
        confirm: Callable[[str], Awaitable[bool]] | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        self.provider = provider
        self.registry = registry if registry is not None else ToolRegistry()
        self.max_steps = max_steps
        self.context = ContextManager(context_window)
        self.output_limits = output_limits
        self.confirm = confirm
        self.history: list[Message] = []
        self.summary_usage: list[TokenUsage | None] = []

    async def run_turn(
        self,
        prompt: str,
        *,
        cancel_event: asyncio.Event | None = None,
        on_text: Callable[[str], None] | None = None,
        on_tool_call: Callable[[ToolUseBlock], None] | None = None,
        on_tool_result: Callable[[ToolResultBlock], None] | None = None,
    ) -> TurnResult:
        event = cancel_event if cancel_event is not None else asyncio.Event()
        self.summary_usage.clear()
        self.history.append(Message(role="user", blocks=[TextBlock(text=prompt)]))

        for _ in range(self.max_steps):
            messages = await self.prepare_history(event)
            assistant = await self._stream_response(messages, event, on_text)
            calls = assistant.tool_calls
            if not calls:
                self.history.append(assistant)
                return self.finish_turn(assistant)

            results: list[ContentBlock] = []
            for call in calls:
                if on_tool_call is not None:
                    on_tool_call(call)
                result = await self.execute_call(call)
                results.append(result)
                if on_tool_result is not None:
                    on_tool_result(result)
            # Publish the group in one operation so history has no unpaired calls.
            self.history.extend((assistant, Message(role="user", blocks=results)))

        return self.finish_turn(None)

    async def prepare_history(self, cancel_event: asyncio.Event | None = None) -> Sequence[Message]:
        """Pre-LLM hook for preparing the next request's conversation history."""
        event = cancel_event if cancel_event is not None else asyncio.Event()
        context = await self.context.prepare(self.history, self.provider, self.registry.specs(), event)
        self.summary_usage.extend(context.summary_usage)
        return context.messages

    async def execute_call(self, call: ToolUseBlock) -> ToolResultBlock:
        """Pre-tool entry point for validation and execution."""
        tool = self.registry.get(call.name)
        try:
            if tool is None:
                raise ToolError(f"Unknown tool: {call.name}")
            arguments = tool.args_model.model_validate_json(call.raw_arguments)
            call.parsed_args = arguments.model_dump(mode="json")
            if isinstance(tool, ConfirmedTool):
                action = await tool.prepare(arguments)
                if self.confirm is None or not await self.confirm(action.preview):
                    return ToolResultBlock(
                        call_id=call.call_id,
                        name=call.name,
                        content="User rejected this operation.",
                        is_error=True,
                        status="rejected",
                    )
                output = await action.execute()
            else:
                output = await tool.run(arguments)
        except ValidationError as error:
            details = "\n".join(
                f"{'.'.join(map(str, issue['loc'])) or 'arguments'}: {issue['msg']}"
                for issue in error.errors(include_input=False, include_url=False)
            )
            output = ToolOutput(content=details, is_error=True)
        except (ToolError, OSError, UnicodeError) as error:
            output = ToolOutput(content=str(error), is_error=True)
        if isinstance(output, str):
            output = ToolOutput(content=output)
        output = truncate_tool_output(output, self.output_limits)
        return ToolResultBlock(
            call_id=call.call_id,
            name=call.name,
            content=output.content,
            is_error=output.is_error,
            status="error" if output.is_error else "ok",
            truncated=output.truncated,
        )

    def finish_turn(self, assistant: Message | None) -> TurnResult:
        """Post-turn hook for reporting the outcome to the caller."""
        if assistant is not None:
            return TurnResult(status="complete", text=assistant.text)
        return TurnResult(
            status="max_steps",
            text=f"Stopped after reaching the maximum of {self.max_steps} model steps.",
        )

    async def _stream_response(
        self,
        messages: Sequence[Message],
        cancel_event: asyncio.Event,
        on_text: Callable[[str], None] | None,
    ) -> Message:
        text_fragments: dict[int | None, list[str]] = {}
        pending: dict[int, ToolCallBuffer] = {}
        ready: dict[int, ToolUseBlock] = {}
        done: MessageDone | None = None

        async for event in self.provider.stream(messages, self.registry.specs(), cancel_event):
            if done is not None:
                raise NonRetryableProviderError("The provider emitted events after MessageDone.")
            if isinstance(event, TextDelta):
                text_fragments.setdefault(event.index, []).append(event.text)
                if on_text is not None:
                    on_text(event.text)
            elif isinstance(event, ToolCallDelta):
                if event.index not in pending:
                    pending[event.index] = ToolCallBuffer()
                pending[event.index].append(event)
            elif isinstance(event, ToolCallReady):
                ready[event.index] = event.call.model_copy(deep=True)
            elif isinstance(event, MessageDone):
                done = event

        if done is None:
            raise NonRetryableProviderError("The model stream ended before MessageDone.")

        for index, buffer in pending.items():
            if index not in ready:
                ready[index] = buffer.build()
        if len({call.call_id for call in ready.values()}) != len(ready):
            raise NonRetryableProviderError("The model response contains duplicate tool call IDs.")

        blocks: list[ContentBlock] = []
        unindexed = "".join(text_fragments.pop(None, []))
        if unindexed:
            blocks.append(TextBlock(text=unindexed))
        indexed: dict[int, ContentBlock] = {**ready}
        for index, fragments in text_fragments.items():
            if index is None:
                continue
            if index in indexed:
                raise NonRetryableProviderError("A stream index contains both text and a tool call.")
            if text := "".join(fragments):
                indexed[index] = TextBlock(text=text)
        blocks.extend(indexed[index] for index in sorted(indexed))
        if not blocks:
            raise NonRetryableProviderError("The model response contained no text or tool calls.")
        return Message(
            role="assistant",
            blocks=blocks,
            finish_reason=done.finish_reason,
            usage=done.usage,
        )
