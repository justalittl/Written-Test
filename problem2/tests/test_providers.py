import asyncio
import io
import json
from importlib import import_module

import anthropic
import httpx
import openai
import pytest
from rich.console import Console
from typer.testing import CliRunner

from mini_agent.agent.loop import AgentRunner
from mini_agent.cli import app
from mini_agent.config import ConfigError, load_settings
from mini_agent.observability.logger import JsonlLogger, LoggedProvider, SecretMasker
from mini_agent.observability.renderer import TerminalRenderer
from mini_agent.providers.anthropic_provider import AnthropicProvider, to_anthropic_messages
from mini_agent.providers.base import NonRetryableProviderError, RetryableProviderError
from mini_agent.providers.mock_provider import MockProvider
from mini_agent.providers.openai_provider import OpenAIProvider, to_openai_messages
from mini_agent.providers.retry import RetryPolicy, RetryingProvider
from mini_agent.schema.events import MessageDone, TextDelta, ToolCallReady
from mini_agent.schema.message import Message, TextBlock, TokenUsage, ToolResultBlock, ToolUseBlock
from mini_agent.tools.base import ToolRegistry
from tests.test_kernel_loop import EchoTool


def mock_sdk_client(sdk, handler):
    # Both SDKs support MockTransport through their default HTTP client. The
    # backend can be httpx or httpx2, depending on the installed SDK version.
    client_class = getattr(sdk, "DefaultAsyncHttpxClient", httpx.AsyncClient)
    base = next(base for base in client_class.__mro__ if base.__name__ == "AsyncClient")
    backend = import_module(base.__module__.split(".")[0])
    transport = backend.MockTransport(lambda req: handler(backend, req))
    return client_class(transport=transport)


def openai_chunk(delta=None, *, reason=None, usage=None):
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": reason}]
    return {"id": "local", "object": "chat.completion.chunk", "created": 1, "model": "test",
            "choices": choices, "usage": usage}


def openai_sse(*chunks):
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"


def anthropic_sse(*events):
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)


def anthropic_start():
    return {"type": "message_start", "message": {
        "id": "local", "type": "message", "role": "assistant", "model": "test", "content": [],
        "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 8, "cache_read_input_tokens": 3, "output_tokens": 1},
    }}


def anthropic_end(reason="end_turn", *, output_tokens=4):
    return [
        {"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None},
         "usage": {"output_tokens": output_tokens}},
        {"type": "message_stop"},
    ]


def anthropic_block(index, block, *deltas):
    return [
        {"type": "content_block_start", "index": index, "content_block": block},
        *({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas),
        {"type": "content_block_stop", "index": index},
    ]


@pytest.mark.asyncio
async def test_openai_stream_reassembles_interleaved_tool_calls_and_sends_matching_results():
    first = openai_sse(
        openai_chunk({"content": "Checking."}),
        openai_chunk({"tool_calls": [
            {"index": 1, "id": "call-b", "type": "function", "function": {"name": "echo", "arguments": '{"text":'}},
            {"index": 0, "id": "call-a", "type": "function", "function": {"name": "echo", "arguments": '{"te'}},
        ]}),
        openai_chunk({"tool_calls": [
            {"index": 0, "function": {"arguments": 'xt":"alpha"}'}},
            {"index": 1, "function": {"arguments": '"beta"}'}},
        ]}),
        openai_chunk({}, reason="tool_calls"),
        openai_chunk(usage={"prompt_tokens": 8, "completion_tokens": 6, "total_tokens": 14}),
    )
    second = openai_sse(openai_chunk({"content": "Done."}, reason="stop"))
    requests = []

    def handler(http, request):
        body = first if not requests else second
        requests.append(json.loads(request.content))
        assert request.url.path == "/compatible/v1/chat/completions"
        return http.Response(200, text=body, headers={"content-type": "text/event-stream"})

    async with openai.AsyncOpenAI(
        api_key="placeholder", base_url="https://test.invalid/compatible/v1", max_retries=0,
        http_client=mock_sdk_client(openai, handler),
    ) as client:
        tool = EchoTool()
        runner = AgentRunner(OpenAIProvider(client, "test"), ToolRegistry([tool]))
        chunks = []
        result = await runner.run_turn("Echo two values", on_text=chunks.append)

    assert result.text == "Done."
    assert chunks == ["Checking.", "Done."]
    assert tool.inputs == ["alpha", "beta"]
    assert runner.history[1].usage == TokenUsage(input_tokens=8, output_tokens=6)
    assert requests[0]["stream_options"] == {"include_usage": True}
    assert requests[0]["tools"][0]["function"]["parameters"]["required"] == ["text"]
    messages = requests[1]["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant", "tool", "tool"]
    assert messages[1]["content"] == "Checking."
    assert [call["id"] for call in messages[1]["tool_calls"]] == ["call-a", "call-b"]
    assert [message["tool_call_id"] for message in messages[2:]] == ["call-a", "call-b"]
    assert [message["content"] for message in messages[2:]] == ["alpha", "beta"]


@pytest.mark.asyncio
async def test_anthropic_stream_preserves_block_order_and_native_tool_round_trip():
    first = anthropic_sse(
        anthropic_start(),
        *anthropic_block(0, {"type": "text", "text": "First. "}),
        *anthropic_block(1, {"type": "tool_use", "id": "tool-a", "name": "echo", "input": {"text": "alpha"}}),
        *anthropic_block(2, {"type": "text", "text": ""}, {"type": "text_delta", "text": "Second. "}),
        *anthropic_block(3, {"type": "tool_use", "id": "tool-b", "name": "echo", "input": {}},
                         {"type": "input_json_delta", "partial_json": '{"text":"'},
                         {"type": "input_json_delta", "partial_json": 'beta"}'}),
        *anthropic_end("tool_use", output_tokens=9),
    )
    second = anthropic_sse(
        anthropic_start(), *anthropic_block(0, {"type": "text", "text": "Done."}), *anthropic_end(),
    )
    requests = []

    def handler(http, request):
        body = first if not requests else second
        requests.append(json.loads(request.content))
        assert request.url.path == "/v1/messages"
        return http.Response(200, text=body, headers={"content-type": "text/event-stream"})

    async with anthropic.AsyncAnthropic(
        api_key="placeholder", base_url="https://test.invalid", max_retries=0,
        http_client=mock_sdk_client(anthropic, handler),
    ) as client:
        tool = EchoTool()
        runner = AgentRunner(AnthropicProvider(client, "test"), ToolRegistry([tool]))
        runner.history.extend([
            Message(role="system", blocks=[TextBlock(text="Use the echo tool.")]),
            Message(role="user", blocks=[TextBlock(text="Remember alpha.")]),
        ])
        chunks = []
        result = await runner.run_turn("Echo two values", on_text=chunks.append)

    assert result.text == "Done."
    assert chunks == ["First. ", "Second. ", "Done."]
    assert tool.inputs == ["alpha", "beta"]
    assert runner.history[3].usage == TokenUsage(input_tokens=11, output_tokens=9)
    assert requests[0]["system"] == "Use the echo tool."
    assert requests[0]["tools"][0]["input_schema"]["required"] == ["text"]
    messages = requests[1]["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant", "user"]
    assert [block["text"] for block in messages[0]["content"]] == ["Remember alpha.", "Echo two values"]
    blocks = messages[1]["content"]
    assert [block["type"] for block in blocks] == ["text", "tool_use", "text", "tool_use"]
    assert [(block["id"], block["input"]) for block in blocks if block["type"] == "tool_use"] == [
        ("tool-a", {"text": "alpha"}), ("tool-b", {"text": "beta"}),
    ]
    assert [(block["tool_use_id"], block["content"]) for block in messages[2]["content"]] == [
        ("tool-a", "alpha"), ("tool-b", "beta"),
    ]


def test_protocol_translations_keep_error_result_before_follow_up_text():
    call = ToolUseBlock(call_id="a", name="echo", raw_arguments='{"text":')
    result = ToolResultBlock(call_id="a", name="echo", content="Malformed JSON", is_error=True, status="error")
    history = [
        Message(role="system", blocks=[TextBlock(text="system")]),
        Message(role="user", blocks=[TextBlock(text="try")]),
        Message(role="assistant", blocks=[call]),
        Message(role="user", blocks=[result]),
        Message(role="user", blocks=[TextBlock(text="continue")]),
    ]

    openai_messages = to_openai_messages(history)
    assert [message["role"] for message in openai_messages] == ["system", "user", "assistant", "tool", "user"]
    assert openai_messages[3]["tool_call_id"] == "a"
    assert openai_messages[3]["content"] == "Malformed JSON"
    system, anthropic_messages = to_anthropic_messages(history)
    assert system == "system"
    assert anthropic_messages[1]["content"][0]["input"] == {}
    blocks = anthropic_messages[2]["content"]
    assert [block["type"] for block in blocks] == ["tool_result", "text"]
    assert blocks[0]["is_error"] is True
    assert blocks[0]["tool_use_id"] == "a"


@pytest.mark.parametrize("sdk,client_class,provider_class", [
    (openai, openai.AsyncOpenAI, OpenAIProvider),
    (anthropic, anthropic.AsyncAnthropic, AnthropicProvider),
])
@pytest.mark.asyncio
async def test_retry_refires_on_429_5xx_and_timeout(sdk, client_class, provider_class, monkeypatch):
    attempts = []
    delays = []

    async def capture_wait(awaitable, timeout):
        awaitable.close()
        delays.append(timeout)
        raise asyncio.TimeoutError

    monkeypatch.setattr("mini_agent.providers.retry.asyncio.wait_for", capture_wait)
    monkeypatch.setattr("mini_agent.providers.retry.random.uniform", lambda low, high: high)

    def handler(http, request):
        attempts.append(request)
        if len(attempts) == 1:
            return http.Response(429, json={"error": {"message": "slow down"}})
        if len(attempts) == 2:
            return http.Response(503, json={"error": {"message": "try later"}})
        if len(attempts) == 3:
            raise http.ReadTimeout("test timeout", request=request)
        body = (
            openai_sse(openai_chunk({"content": "OK"}, reason="stop"))
            if sdk is openai else anthropic_sse(
                anthropic_start(), *anthropic_block(0, {"type": "text", "text": "OK"}), *anthropic_end(),
            )
        )
        return http.Response(200, text=body, headers={"content-type": "text/event-stream"})

    async with client_class(
        api_key="placeholder", base_url="https://test.invalid", max_retries=0,
        http_client=mock_sdk_client(sdk, handler),
    ) as client:
        policy = RetryPolicy(max_retries=3, initial_delay=1, max_delay=4, jitter=0.25)
        provider = RetryingProvider(provider_class(client, "test"), policy)
        assert (await AgentRunner(provider).run_turn("Hello")).text == "OK"

    assert len(attempts) == 4
    assert delays == [1.25, 2.25, 4]


@pytest.mark.asyncio
async def test_anthropic_retries_an_overload_event_before_text():
    responses = iter([
        anthropic_sse({"type": "error", "error": {"type": "overloaded_error", "message": "Busy"}}),
        anthropic_sse(
            anthropic_start(), *anthropic_block(0, {"type": "text", "text": "OK"}), *anthropic_end(),
        ),
    ])

    def handler(http, request):
        return http.Response(200, text=next(responses), headers={"content-type": "text/event-stream"})

    async with anthropic.AsyncAnthropic(
        api_key="placeholder", base_url="https://test.invalid", max_retries=0,
        http_client=mock_sdk_client(anthropic, handler),
    ) as client:
        policy = RetryPolicy(max_retries=1, initial_delay=0, jitter=0)
        provider = RetryingProvider(AnthropicProvider(client, "test"), policy)
        assert (await AgentRunner(provider).run_turn("Hello")).text == "OK"


@pytest.mark.parametrize("status,advice", [(400, "request parameters"), (401, "API key"), (403, "permissions")])
@pytest.mark.asyncio
async def test_permanent_status_fails_once_without_exposing_sdk_body(status, advice):
    attempts = []

    def handler(http, request):
        attempts.append(json.loads(request.content))
        return http.Response(status, json={"error": {"message": "leaky server message sk-ant-test"}})

    async with openai.AsyncOpenAI(
        api_key="placeholder", base_url="https://test.invalid", max_retries=0,
        http_client=mock_sdk_client(openai, handler),
    ) as client:
        provider = RetryingProvider(OpenAIProvider(client, "test", include_usage=False))
        with pytest.raises(NonRetryableProviderError, match=rf"HTTP {status}.*{advice}") as error:
            await AgentRunner(provider).run_turn("Hello")

    assert len(attempts) == 1
    assert "stream_options" not in attempts[0]
    assert "sk-ant-test" not in str(error.value)


@pytest.mark.asyncio
async def test_retry_limit_and_no_replay_after_streamed_text():
    error = RetryableProviderError("temporary failure")
    exhausted = MockProvider([error, error])
    policy = RetryPolicy(max_retries=1, initial_delay=0, jitter=0)
    with pytest.raises(RetryableProviderError, match="temporary failure"):
        await AgentRunner(RetryingProvider(exhausted, policy)).run_turn("try")
    assert len(exhausted.requests) == 2

    interrupted = MockProvider([[TextDelta(text="visible"), error]])
    chunks = []
    with pytest.raises(NonRetryableProviderError, match="after output had begun"):
        await AgentRunner(RetryingProvider(interrupted, policy)).run_turn("try", on_text=chunks.append)
    assert len(interrupted.requests) == 1
    assert chunks == ["visible"]


@pytest.mark.asyncio
async def test_cancel_event_interrupts_retry_delay():
    event = asyncio.Event()

    class FailingProvider(MockProvider):
        async def stream(self, messages, tools, cancel_event):
            asyncio.get_running_loop().call_soon(cancel_event.set)
            async for item in super().stream(messages, tools, cancel_event):
                yield item

    mock = FailingProvider([RetryableProviderError("retry later")])
    provider = RetryingProvider(mock, RetryPolicy(initial_delay=60))
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(AgentRunner(provider).run_turn("try", cancel_event=event), timeout=1)
    assert len(mock.requests) == 1


@pytest.mark.asyncio
async def test_logs_each_attempt_and_masks_request_response_and_terminal(tmp_path, monkeypatch):
    known_key = 'private"value☃'
    env_key = "vendor-custom-credential"
    monkeypatch.setenv("OTHER_API_KEY", env_key)
    masker = SecretMasker.from_environment([known_key])
    path = tmp_path / "logs" / "agent.jsonl"
    rendered = io.StringIO()
    renderer = TerminalRenderer(masker, Console(file=rendered, width=100))
    mock = MockProvider([
        RetryableProviderError(f"retry after {env_key}"),
        [TextDelta(text='value private"'), TextDelta(text="value☃ and sk-ant-"),
         TextDelta(text="unconfigured-token!"),
         ToolCallReady(index=0, call=ToolUseBlock(
             call_id="a", name="echo", raw_arguments=json.dumps({"text": known_key}),
         )), MessageDone(usage=TokenUsage(input_tokens=8, output_tokens=2))],
        [TextDelta(text="finished"), MessageDone(usage=TokenUsage(input_tokens=12, output_tokens=4))],
    ])
    provider = RetryingProvider(
        LoggedProvider(mock, JsonlLogger(path, masker), name="mock", model="test"),
        RetryPolicy(max_retries=1, initial_delay=0, jitter=0),
    )
    runner = AgentRunner(provider, ToolRegistry([EchoTool()]))

    result = await runner.run_turn(
        f"Use {env_key} and {known_key}", on_text=renderer.text,
        on_tool_call=renderer.tool_call, on_tool_result=renderer.tool_result,
    )
    renderer.finish_text()
    renderer.usage(runner.history)

    logs = path.read_text()
    terminal = rendered.getvalue()
    for secret in (env_key, known_key, json.dumps(known_key)[1:-1], "sk-ant-unconfigured-token"):
        assert secret not in logs
        assert secret not in terminal
    assert "value [REDACTED] and [REDACTED]!" in terminal
    assert "tool> echo" in terminal
    assert "result> echo [ok] [REDACTED]" in terminal
    assert "Tokens  input 20  output 6" in terminal
    assert result.text == "finished"
    records = [json.loads(line) for line in logs.splitlines()]
    assert [record["outcome"] for record in records] == ["error", "complete", "complete"]
    assert records[0]["error"] == "retry after [REDACTED]"
    assert records[1]["request"]["messages"][0]["blocks"][0]["text"] == "Use [REDACTED] and [REDACTED]"
    assert records[1]["response"]["tool_calls"][0]["raw_arguments"] == '{"text": "[REDACTED]"}'
    assert records[2]["request"]["messages"][-1]["blocks"][0]["content"] == "[REDACTED]"


def test_settings_precedence_and_safe_validation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "agent.json"
    path.write_text(json.dumps({"provider": "openai", "model": "from-file", "context_window": 4096}))
    (tmp_path / ".env").write_text("MINI_AGENT_MODEL=from-dotenv\nMINI_AGENT_API_KEY=dotenv-value\n")
    monkeypatch.setenv("MINI_AGENT_MODEL", "from-environment")
    monkeypatch.delenv("MINI_AGENT_API_KEY", raising=False)
    monkeypatch.delenv("MINI_AGENT_PROVIDER", raising=False)

    settings = load_settings(path)

    assert settings.provider == "openai"
    assert settings.model == "from-environment"
    assert settings.context_window == 4096
    assert settings.api_key.get_secret_value() == "dotenv-value"
    assert "dotenv-value" not in repr(settings)

    monkeypatch.setenv("MINI_AGENT_MAX_STEPS", "invalid-secret-data")
    with pytest.raises(ConfigError, match="max_steps") as error:
        load_settings(path)
    assert "invalid-secret-data" not in str(error.value)


def test_cli_uses_configured_openai_provider_with_no_sdk_retries(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MINI_AGENT_PROVIDER", "openai")
    monkeypatch.setenv("MINI_AGENT_MODEL", "injected-model")
    monkeypatch.setenv("MINI_AGENT_API_KEY", "configured-key")
    monkeypatch.setenv("MINI_AGENT_BASE_URL", "https://test.invalid/custom/v1")
    monkeypatch.setenv("MINI_AGENT_LOG_PATH", str(tmp_path / "agent.jsonl"))
    requests = []
    client_class = openai.AsyncOpenAI

    def handler(http, request):
        requests.append(json.loads(request.content))
        return http.Response(200, text=openai_sse(
            openai_chunk({"content": "live "}), openai_chunk({"content": "response"}, reason="stop"),
            openai_chunk(usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}),
        ), headers={"content-type": "text/event-stream"})

    def client(**kwargs):
        assert kwargs["max_retries"] == 0
        assert kwargs["base_url"] == "https://test.invalid/custom/v1"
        return client_class(**kwargs, http_client=mock_sdk_client(openai, handler))

    monkeypatch.setattr("mini_agent.cli.openai.AsyncOpenAI", client)
    result = CliRunner().invoke(app, input="one\n/exit\n")

    assert result.exit_code == 0, result.output
    assert "assistant> live response" in result.output
    assert "Tokens  input 10  output 2" in result.output
    assert requests[0]["model"] == "injected-model"
    assert json.loads((tmp_path / "agent.jsonl").read_text())["outcome"] == "complete"
