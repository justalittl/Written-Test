import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Literal, TypeVar

from pydantic import ValidationError

from mini_agent.context.compactor import DEFAULT_CONTEXT_WINDOW, ContextManager
from mini_agent.context.session import SessionJournal, cancelled_result, result_message
from mini_agent.providers.base import BaseProvider, NonRetryableProviderError, ProviderError, ToolCallBuffer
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
_T = TypeVar("_T")
_CANCEL_MARKER = "[cancelled by user]"


async def await_or_cancel(operation: Awaitable[_T], event: asyncio.Event) -> _T:
    """Cancel blocked work and let it finish cleanup before continuing the turn."""
    work = asyncio.ensure_future(operation)
    signal = asyncio.create_task(event.wait())
    try:
        if not event.is_set():
            await asyncio.wait((work, signal), return_when=asyncio.FIRST_COMPLETED)
        if not work.done():
            work.cancel()
        return await work
    finally:
        signal.cancel()
        if not work.done():
            work.cancel()
        await asyncio.gather(work, signal, return_exceptions=True)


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
        session: SessionJournal | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        self.provider = provider
        self.registry = registry if registry is not None else ToolRegistry()
        self.max_steps = max_steps
        self.context = ContextManager(context_window)
        self.output_limits = output_limits
        self.confirm = confirm
        self.session = session
        self.history = list(session.history) if session is not None else []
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
        self._append_message(Message(role="user", blocks=[TextBlock(text=prompt)]))
        try:
            answer = None
            for _ in range(self.max_steps):
                assistant = await self._request_response(event, on_text)
                if not assistant.tool_calls:
                    self._append_message(assistant)
                    answer = assistant
                    break
                await self._execute_batch(assistant, event, on_tool_call, on_tool_result)
        except (asyncio.CancelledError, ProviderError):
            if self.session is not None:
                self.session.end_turn()
            raise

        if self.session is not None:
            self.session.end_turn()
        return self.finish_turn(answer)

    def _append_message(self, message: Message) -> None:
        if self.session is not None:
            self.session.append_message(message)
        self.history.append(message)

    async def _request_response(
        self, event: asyncio.Event, on_text: Callable[[str], None] | None,
    ) -> Message:
        fragments: list[str] = []

        def collect(delta: str) -> None:
            fragments.append(delta)
            if on_text is not None:
                on_text(delta)

        try:
            messages = await await_or_cancel(self.prepare_history(event), event)
            return await await_or_cancel(self._stream_response(messages, event, collect), event)
        except asyncio.CancelledError:
            partial = "".join(fragments)
            text = f"{partial}\n{_CANCEL_MARKER}" if partial else _CANCEL_MARKER
            self._append_message(Message(role="assistant", status="interrupted", blocks=[TextBlock(text=text)]))
            raise

    async def _execute_batch(
        self, assistant: Message, event: asyncio.Event,
        on_tool_call: Callable[[ToolUseBlock], None] | None,
        on_tool_result: Callable[[ToolResultBlock], None] | None,
    ) -> None:
        calls = assistant.tool_calls
        results: list[ToolResultBlock] = []
        if self.session is not None:
            self.session.append_message(assistant)

        def remember(result: ToolResultBlock) -> None:
            if self.session is not None:
                self.session.append_result(result)
            results.append(result)

        try:
            for call in calls:
                if event.is_set():
                    raise asyncio.CancelledError
                if on_tool_call is not None:
                    on_tool_call(call)
                result = await self.execute_call(call, cancel_event=event)
                remember(result)
                if on_tool_result is not None:
                    on_tool_result(result)
            if event.is_set():
                raise asyncio.CancelledError
        except asyncio.CancelledError:
            for call in calls[len(results):]:
                remember(cancelled_result(call))
            self.history.extend((assistant, result_message(assistant, results)))
            raise
        self.history.extend((assistant, result_message(assistant, results)))

    async def prepare_history(self, cancel_event: asyncio.Event | None = None) -> Sequence[Message]:
        """Pre-LLM hook for preparing the next request's conversation history."""
        event = cancel_event if cancel_event is not None else asyncio.Event()
        context = await self.context.prepare(self.history, self.provider, self.registry.specs(), event)
        self.summary_usage.extend(context.summary_usage)
        return context.messages

    async def execute_call(
        self, call: ToolUseBlock, *, cancel_event: asyncio.Event | None = None,
    ) -> ToolResultBlock:
        """Pre-tool entry point for validation and execution."""
        event = cancel_event if cancel_event is not None else asyncio.Event()
        tool = self.registry.get(call.name)
        try:
            if tool is None:
                raise ToolError(f"Unknown tool: {call.name}")
            arguments = tool.args_model.model_validate_json(call.raw_arguments)
            call.parsed_args = arguments.model_dump(mode="json")
            if isinstance(tool, ConfirmedTool):
                action = await await_or_cancel(tool.prepare(arguments), event)
                if self.confirm is None or not await await_or_cancel(self.confirm(action.preview), event):
                    return ToolResultBlock(
                        call_id=call.call_id,
                        name=call.name,
                        content="User rejected this operation.",
                        is_error=True,
                        status="rejected",
                    )
                if event.is_set():
                    raise asyncio.CancelledError
                # File mutations run in a thread and must report their actual result once started.
                if action.interruptible:
                    output = await await_or_cancel(action.execute(), event)
                else:
                    output = await action.execute()
            else:
                output = await await_or_cancel(tool.run(arguments), event)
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
