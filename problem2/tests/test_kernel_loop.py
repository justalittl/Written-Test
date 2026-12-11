import pytest
from pydantic import BaseModel, ValidationError
from typer.testing import CliRunner

from mini_agent.agent.loop import AgentRunner
from mini_agent.cli import app
from mini_agent.providers.base import NonRetryableProviderError, RetryableProviderError
from mini_agent.providers.mock_provider import MockProvider
from mini_agent.schema.events import MessageDone, TextDelta, ToolCallDelta, ToolCallReady
from mini_agent.schema.message import Message, TextBlock, TokenUsage, ToolResultBlock, ToolUseBlock
from mini_agent.tools.base import BaseTool, ToolRegistry


class EchoArgs(BaseModel):
    text: str


class EchoTool(BaseTool[EchoArgs]):
    name = "echo"
    description = "Return the supplied text."
    args_model = EchoArgs

    def __init__(self) -> None:
        self.inputs: list[str] = []

    async def run(self, arguments: EchoArgs) -> str:
        self.inputs.append(arguments.text)
        return arguments.text


def echo_call(call_id: str, arguments: str) -> ToolCallReady:
    return ToolCallReady(
        index=0, call=ToolUseBlock(call_id=call_id, name="echo", raw_arguments=arguments),
    )


def test_message_round_trip_preserves_content_block_types() -> None:
    message = Message(role="assistant", blocks=[
        TextBlock(text="Checking."),
        echo_call("echo-1", '{"text":"hello"}').call,
    ])

    assert Message.model_validate_json(message.model_dump_json()) == message
    with pytest.raises(ValidationError, match="dedicated user message"):
        Message(role="assistant", blocks=[ToolResultBlock(
            call_id="echo-1", name="echo", content="hello",
        )])


@pytest.mark.asyncio
async def test_text_stream_and_usage() -> None:
    usage = TokenUsage(input_tokens=5, output_tokens=2)
    provider = MockProvider([[
        TextDelta(text="Hello"), TextDelta(text="!"),
        MessageDone(finish_reason="stop", usage=usage),
    ]])
    runner = AgentRunner(provider)
    chunks: list[str] = []

    result = await runner.run_turn("Say hello", on_text=chunks.append)

    assert result.status == "complete"
    assert result.text == "Hello!"
    assert chunks == ["Hello", "!"]
    assert [message.role for message in runner.history] == ["user", "assistant"]
    assert runner.history[-1].finish_reason == "stop"
    assert runner.history[-1].usage == usage
    assert [message.text for message in provider.requests[0].messages] == ["Say hello"]


@pytest.mark.asyncio
async def test_interleaved_tool_calls_receive_ordered_matching_results() -> None:
    provider = MockProvider([
        [
            ToolCallDelta(index=1, call_id="second", name="echo", arguments_delta='{"text":"'),
            ToolCallDelta(index=0, call_id="first", name="echo", arguments_delta='{"text":'),
            ToolCallReady(index=1, call=ToolUseBlock(
                call_id="second", name="echo", raw_arguments='{"text":"beta"}',
            )),
            ToolCallDelta(index=0, arguments_delta='"alpha"}'),
            MessageDone(finish_reason="tool_calls"),
        ],
        [TextDelta(text="Finished."), MessageDone()],
    ])
    tool = EchoTool()
    runner = AgentRunner(provider, ToolRegistry([tool]))

    result = await runner.run_turn("Echo two values")

    assert result.text == "Finished."
    assert tool.inputs == ["alpha", "beta"]
    assert provider.requests[0].tools[0].input_schema["required"] == ["text"]
    _, assistant, results = provider.requests[1].messages
    assert assistant.role == "assistant"
    assert results.role == "user"
    assert [call.call_id for call in assistant.tool_calls] == ["first", "second"]
    assert [call.parsed_args for call in assistant.tool_calls] == [
        {"text": "alpha"}, {"text": "beta"},
    ]
    assert [(block.call_id, block.content, block.status) for block in results.tool_results] == [
        ("first", "alpha", "ok"), ("second", "beta", "ok"),
    ]


@pytest.mark.asyncio
async def test_multiturn_history_keeps_prior_conversation() -> None:
    provider = MockProvider([
        [TextDelta(text="The value is alpha."), MessageDone()],
        [TextDelta(text="alpha"), MessageDone()],
    ])
    runner = AgentRunner(provider)

    await runner.run_turn("Remember alpha")
    result = await runner.run_turn("Which value did I give you?")

    assert result.text == "alpha"
    assert [(message.role, message.text) for message in provider.requests[1].messages] == [
        ("user", "Remember alpha"),
        ("assistant", "The value is alpha."),
        ("user", "Which value did I give you?"),
    ]


@pytest.mark.asyncio
async def test_step_limit_stops_with_complete_tool_history() -> None:
    provider = MockProvider([
        [echo_call("call-1", '{"text":"one"}'), MessageDone()],
        [echo_call("call-2", '{"text":"two"}'), MessageDone()],
        [TextDelta(text="Continuing."), MessageDone()],
    ])
    tool = EchoTool()
    runner = AgentRunner(provider, ToolRegistry([tool]), max_steps=2)

    result = await runner.run_turn("Start")

    assert result.status == "max_steps"
    assert "maximum of 2 model steps" in result.text
    assert len(provider.requests) == 2
    assert tool.inputs == ["one", "two"]
    assert runner.history[-2].tool_calls[0].call_id == runner.history[-1].tool_results[0].call_id
    assert (await runner.run_turn("Continue")).text == "Continuing."


@pytest.mark.asyncio
async def test_mock_can_raise_during_a_response() -> None:
    provider = MockProvider([[
        TextDelta(text="Partial"), RetryableProviderError("mock connection lost"),
    ]])
    runner = AgentRunner(provider)
    chunks: list[str] = []

    with pytest.raises(RetryableProviderError, match="mock connection lost"):
        await runner.run_turn("Start", on_text=chunks.append)

    assert chunks == ["Partial"]
    assert [message.role for message in runner.history] == ["user"]


@pytest.mark.asyncio
async def test_incomplete_stream_does_not_publish_or_execute_tool_calls() -> None:
    tool = EchoTool()
    runner = AgentRunner(
        MockProvider([[echo_call("call-1", '{"text":"hello"}')]]), ToolRegistry([tool]),
    )

    with pytest.raises(NonRetryableProviderError, match="before MessageDone"):
        await runner.run_turn("Echo hello")

    assert not tool.inputs
    assert [message.role for message in runner.history] == ["user"]


def test_mock_repl_accepts_two_prompts_and_exits(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MINI_AGENT_PROVIDER", "mock")
    monkeypatch.setenv("MINI_AGENT_LOG_PATH", str(tmp_path / "test.jsonl"))
    result = CliRunner().invoke(app, ["--max-steps", "2"], input="one\ntwo\n/exit\n")

    assert result.exit_code == 0, result.output
    assert result.output.count("This is a scripted mock response.") == 2
