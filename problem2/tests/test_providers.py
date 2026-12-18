import asyncio
import io
import json
import os
import stat
from importlib import import_module
from types import SimpleNamespace

import anthropic
import httpx
import openai
import pytest
from rich.console import Console
from typer.testing import CliRunner

from mini_agent.agent.loop import AgentRunner
from mini_agent.cli import app
from mini_agent.config import (
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    ConfigError,
    Settings,
    load_settings,
    mask_key_preview,
    needs_deepseek_setup,
    save_deepseek_env,
)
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


# 拼接 OpenAI 交错返回的工具调用片段，并按调用 ID 回传结果。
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


# 保留 Anthropic 内容块顺序，并按原生协议回传工具结果。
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


# 转换协议时，工具错误结果仍排在后续用户文本之前。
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


# 遇到限流、服务器错误或超时时，重新发起请求。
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


# Anthropic 在输出文本前报告过载时，允许重试。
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


# 遇到不可重试的错误时只请求一次，且不泄露原始错误响应。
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


# 重试次数有上限，已经输出文本后不再重试，避免重复输出。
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


# 等待重试期间收到取消信号时，立即结束等待。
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


# 敏感信息跨多个流式片段时仍能隐藏，同时保留正常文件名。
def test_masking_preserves_filenames_across_stream_boundaries():
    masker = SecretMasker(["sk-configured"])
    text = "task-list.md flask-app.py prefixsk-configured and sk-test-token!"
    expected = "task-list.md flask-app.py prefix[REDACTED] and [REDACTED]!"
    assert masker.mask(text) == expected
    rendered = io.StringIO()
    renderer = TerminalRenderer(masker, Console(file=rendered, width=100))
    for char in text:
        renderer.text(char)
    renderer.finish_text()
    assert rendered.getvalue().strip() == "assistant> " + expected


# 每次请求尝试都写日志，请求、响应和终端输出都要隐藏密钥。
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


# 按优先级加载配置，校验失败时避免泄露敏感信息。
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


# 命令行使用配置指定的 OpenAI 客户端，关闭 SDK 自带重试。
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


# 加载 DeepSeek 默认配置，并允许显式设置覆盖默认值。
def test_deepseek_preset_and_explicit_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "process-deepseek-key")
    settings = Settings(provider="deepseek")
    assert settings.model == "deepseek-flash"
    assert str(settings.base_url) == "https://api.deepseek.com/v1"
    assert settings.api_key.get_secret_value() == "process-deepseek-key"

    env_file = tmp_path / ".env.custom"
    env_file.write_text(
        "MINI_AGENT_PROVIDER=deepseek\n"
        "MINI_AGENT_MODEL=deepseek-reasoner\n"
        "MINI_AGENT_BASE_URL=https://gateway.invalid/v1\n"
        "DEEPSEEK_API_KEY=file-deepseek-key\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    settings = load_settings(None, env_path=env_file)
    assert settings.model == "deepseek-reasoner"
    assert str(settings.base_url) == "https://gateway.invalid/v1"
    assert settings.api_key.get_secret_value() == "file-deepseek-key"
    monkeypatch.setenv("MINI_AGENT_API_KEY", "")
    assert load_settings(None, env_path=env_file).api_key.get_secret_value() == "file-deepseek-key"
    monkeypatch.setenv("MINI_AGENT_API_KEY", "preferred-key")
    assert load_settings(None, env_path=env_file).api_key.get_secret_value() == "preferred-key"


# 根据已有配置判断是否需要提示用户输入 DeepSeek 密钥。
def test_deepseek_setup_detection_respects_existing_configuration(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    assert needs_deepseek_setup(None, path)
    assert not needs_deepseek_setup(tmp_path / "agent.json", path)
    monkeypatch.setenv("OPENAI_API_KEY", "real-looking-key")
    assert not needs_deepseek_setup(None, path)
    monkeypatch.delenv("OPENAI_API_KEY")
    path.write_text("DEEPSEEK_API_KEY=your-deepseek-api-key-here\n", encoding="utf-8")
    assert needs_deepseek_setup(None, path)
    path.write_text("DEEPSEEK_API_KEY=local-deepseek-key\n", encoding="utf-8")
    assert not needs_deepseek_setup(None, path)
    path.write_text("MINI_AGENT_PROVIDER=mock\n", encoding="utf-8")
    assert not needs_deepseek_setup(None, path)


# 新增或更新 .env 中的密钥时保留注释，写完后一次性替换原文件。
def test_save_deepseek_env_upserts_preserves_comments_and_replaces_atomically(tmp_path, monkeypatch):
    env_file = tmp_path / ".env.local"
    original = (
        b"# user preferences\r\n"
        b"export UNRELATED='value with # inside'\r\n"
        b"MINI_AGENT_API_KEY='old # private key' # old provider note\r\n"
        b"MINI_AGENT_MODEL=custom-model # preserve this choice\r\n"
        b"DEEPSEEK_API_KEY=old#fragment # key note\r\n"
        b"TRAILING=value"
    )
    env_file.write_bytes(original)
    replace = os.replace
    calls = []

    def verify_replace(source, destination):
        assert source.parent == destination.parent
        if os.name == "posix":
            assert stat.S_IMODE(source.stat().st_mode) == 0o600
        if not calls:
            assert destination.read_bytes() == original
        calls.append(destination)
        replace(source, destination)

    monkeypatch.setattr("mini_agent.config.os.replace", verify_replace)
    key = "replacement-deepseek-key"
    assert save_deepseek_env(f"  {key}  ", env_file) == env_file
    updated = env_file.read_bytes()
    assert b"# user preferences\r\nexport UNRELATED='value with # inside'\r\n" in updated
    assert b"# old provider note\r\n" in updated and b"old # private key" not in updated
    assert b"MINI_AGENT_MODEL=custom-model # preserve this choice\r\n" in updated
    assert b"DEEPSEEK_API_KEY=replacement-deepseek-key # key note\r\n" in updated
    assert b"old#fragment" not in updated and b"TRAILING=value\r\n" in updated
    assert b"MINI_AGENT_API_KEY=" not in updated
    if os.name == "posix":
        assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert load_settings(None, env_path=env_file).api_key.get_secret_value() == key
    assert load_settings(None, env_path=env_file).model == "custom-model"

    save_deepseek_env("next-key", env_file, model="other-model")
    assert load_settings(None, env_path=env_file).model == "other-model"
    assert calls == [env_file, env_file]
    assert list(tmp_path.iterdir()) == [env_file]


# 保存密钥时保护配置模板，写入失败也不损坏原文件。
def test_save_deepseek_env_protects_templates_and_keeps_existing_file_on_failure(tmp_path, monkeypatch):
    template = tmp_path / ".env.example"
    template.write_text("# template\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="templates"):
        save_deepseek_env("not-a-real-key", template)
    assert template.read_text(encoding="utf-8") == "# template\n"
    with pytest.raises(ConfigError, match="local .env"):
        save_deepseek_env("not-a-real-key", tmp_path / ".ENV")

    env_file = tmp_path / ".env"
    env_file.write_text("KEEP=original\n", encoding="utf-8")

    def fail(*args):
        raise OSError("replacement failed")

    monkeypatch.setattr("mini_agent.config.os.replace", fail)
    with pytest.raises(ConfigError, match="safely save"):
        save_deepseek_env("not-a-real-key", env_file)
    assert env_file.read_text(encoding="utf-8") == "KEEP=original\n"
    assert set(tmp_path.iterdir()) == {env_file, template}


# 输入 DeepSeek 密钥时隐藏字符，保存后使用新配置启动。
@pytest.mark.parametrize("forced", [False, True])
def test_cli_deepseek_setup_hides_key_and_routes_saved_config(tmp_path, monkeypatch, forced):
    env_file = tmp_path / ".env.custom"
    log_path = tmp_path / "requests.jsonl"
    monkeypatch.setenv("MINI_AGENT_LOG_PATH", str(log_path))
    monkeypatch.setattr("mini_agent.cli.sys", SimpleNamespace(stdin=SimpleNamespace(isatty=lambda: not forced)))
    client_class = openai.AsyncOpenAI
    key = "deepseek-local-private-key"
    requests = []

    def handler(http, request):
        assert request.headers["authorization"] == f"Bearer {key}"
        requests.append(json.loads(request.content))
        body = openai_sse(openai_chunk({"content": f"Echoed credential: {key}"}, reason="stop"))
        return http.Response(200, text=body, headers={"content-type": "text/event-stream"})

    def client(**kwargs):
        assert kwargs["base_url"] == DEEPSEEK_BASE_URL
        return client_class(**kwargs, http_client=mock_sdk_client(openai, handler))

    monkeypatch.setattr("mini_agent.cli.openai.AsyncOpenAI", client)
    flags = ["--setup-deepseek"] if forced else []
    result = CliRunner().invoke(app, ["--env-file", str(env_file), *flags], input=f"{key}\nhello\n/exit\n")

    assert result.exit_code == 0, result.output
    assert "请输入 DeepSeek API Key" in result.output
    assert "DeepSeek provider ready" in result.output
    assert mask_key_preview(key) in result.output and "[REDACTED]" in result.output
    assert "已在 .gitignore 中忽略" in result.output
    assert key not in result.output
    assert key not in log_path.read_text(encoding="utf-8")
    assert requests[0]["model"] == DEEPSEEK_MODEL
    assert load_settings(None, env_path=env_file).api_key.get_secret_value() == key


# 非交互模式或跳过密钥输入时，启动模拟模式且不保存密钥。
@pytest.mark.parametrize("stdin,flags", [("/exit\n", []), ("\n/exit\n", ["--setup-deepseek"]),
                                         ("\x03/exit\n", ["--setup-deepseek"])])
def test_cli_non_tty_or_skipped_setup_starts_mock_without_saving(tmp_path, monkeypatch, stdin, flags):
    env_file = tmp_path / ".env"
    monkeypatch.setattr("mini_agent.cli.sys", SimpleNamespace(stdin=SimpleNamespace(isatty=lambda: False)))
    if stdin.startswith("\x03"):
        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt
        monkeypatch.setattr("mini_agent.cli.typer.prompt", interrupt)
        stdin = "/exit\n"
    result = CliRunner().invoke(app, ["--env-file", str(env_file), *flags], input=stdin)
    assert result.exit_code == 0, result.output
    assert "Mock provider ready" in result.output
    if not flags:
        assert "请输入 DeepSeek API Key" not in result.output
    assert not env_file.exists()


# DeepSeek 返回 401 时，提示用户重新配置密钥。
def test_deepseek_401_suggests_setup(tmp_path, monkeypatch):
    env_file = save_deepseek_env("local-deepseek-placeholder", tmp_path / ".env")
    client_class = openai.AsyncOpenAI

    def handler(http, request):
        return http.Response(401, json={"error": {"message": "Unauthorized"}})

    def client(**kwargs):
        return client_class(**kwargs, http_client=mock_sdk_client(openai, handler))

    monkeypatch.setattr("mini_agent.cli.openai.AsyncOpenAI", client)
    result = CliRunner().invoke(app, ["--env-file", str(env_file)], input="hello\n/exit\n")
    assert result.exit_code == 0, result.output
    assert "HTTP 401" in result.output
    assert "uv run mini-agent --setup-deepseek" in result.output


def _contract_replies(protocol, calls):
    if protocol == "openai":
        return [
            openai_sse(
                openai_chunk({"content": "Looking up "}), openai_chunk({"content": "both values."}),
                openai_chunk({"tool_calls": [
                    {"index": index, "id": call_id, "type": "function",
                     "function": {"name": "echo", "arguments": '{"text":"'}}
                    for index, (call_id, _) in enumerate(calls)
                ]}),
                openai_chunk({"tool_calls": [
                    {"index": index, "function": {"arguments": value + '"}'}}
                    for index, (_, value) in enumerate(calls)
                ]}, reason="tool_calls"),
            ),
            openai_sse(openai_chunk({"content": "Values "}), openai_chunk({"content": "received."}, reason="stop")),
        ]

    def text_block(index, *chunks):
        return anthropic_block(index, {"type": "text", "text": ""}, *(
            {"type": "text_delta", "text": chunk} for chunk in chunks
        ))

    return [
        anthropic_sse(
            anthropic_start(), *text_block(0, "Looking up ", "both values."),
            *(event for index, (call_id, value) in enumerate(calls, start=1) for event in anthropic_block(
                index, {"type": "tool_use", "id": call_id, "name": "echo", "input": {}},
                {"type": "input_json_delta", "partial_json": '{"text":"'},
                {"type": "input_json_delta", "partial_json": value + '"}'},
            )),
            *anthropic_end("tool_use"),
        ),
        anthropic_sse(anthropic_start(), *text_block(0, "Values ", "received."), *anthropic_end()),
    ]


def _assert_contract_history(protocol, messages, expected):
    if protocol == "openai":
        assistant, *results = messages[-1 - len(expected):]
        ids = [call["id"] for call in assistant["tool_calls"]]
        assert [message["role"] for message in results] == ["tool"] * len(expected)
        pairs = [(message["tool_call_id"], message["content"]) for message in results]
    else:
        roles = [message["role"] for message in messages]
        assert roles[0] == "user" and all(a != b for a, b in zip(roles, roles[1:]))
        assistant, results_message = messages[-2:]
        ids = [block["id"] for block in assistant["content"] if block["type"] == "tool_use"]
        results = results_message["content"]
        assert [block["type"] for block in results] == ["tool_result"] * len(expected)
        pairs = [(block["tool_use_id"], block["content"]) for block in results]
    assert ids == [call_id for call_id, _ in expected]
    assert pairs == expected


# 用相同场景验证两种协议的重试、工具结果回传和不可重试错误处理。
@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
@pytest.mark.asyncio
async def test_dual_protocol_contract(protocol, monkeypatch):
    sdk, client_class, provider_class = {
        "openai": (openai, openai.AsyncOpenAI, OpenAIProvider),
        "anthropic": (anthropic, anthropic.AsyncAnthropic, AnthropicProvider),
    }[protocol]
    calls = [("call-alpha", "alpha"), ("call-beta", "beta")]
    initial, final = _contract_replies(protocol, calls)
    outcomes = iter([(429, "rate limit"), (503, "unavailable"), (200, initial), (200, final),
                     (401, "unauthorized"), (400, "invalid request")])
    requests = []
    waits = []

    async def record_delay(awaitable, timeout):
        awaitable.close()
        waits.append(timeout)
        raise asyncio.TimeoutError

    monkeypatch.setattr("mini_agent.providers.retry.asyncio.wait_for", record_delay)

    def handler(http, request):
        requests.append(json.loads(request.content))
        status, body = next(outcomes)
        if status != 200:
            return http.Response(status, json={"error": {"message": body}})
        return http.Response(status, text=body, headers={"content-type": "text/event-stream"})

    archived_text = "Archived raw diagnostics. " * 700
    history = [
        Message(role="user", blocks=[TextBlock(text="Original objective")]),
        Message(role="assistant", blocks=[TextBlock(text=archived_text)]),
        Message(role="user", blocks=[TextBlock(text="Keep first recent task")]),
        Message(role="assistant", blocks=[TextBlock(text="First result")]),
        Message(role="user", blocks=[TextBlock(text="Keep second recent task")]),
        Message(role="assistant", blocks=[TextBlock(text="Second result")]),
    ]
    async with client_class(
        api_key="placeholder", base_url="https://test.invalid", max_retries=0,
        http_client=mock_sdk_client(sdk, handler),
    ) as client:
        provider = RetryingProvider(provider_class(client, "test"), RetryPolicy(initial_delay=1, jitter=0))
        echo = EchoTool()
        runner = AgentRunner(provider, ToolRegistry([echo]), context_window=1100)
        runner.history.extend(history)
        deltas = []
        reply = await runner.run_turn("Echo both values", on_text=deltas.append)
        assert len(requests) == 4 and waits == [1, 2]
        for status in (401, 400):
            before = len(requests)
            with pytest.raises(NonRetryableProviderError, match=f"HTTP {status}"):
                await runner.run_turn("Try another request")
            assert len(requests) == before + 1 and waits == [1, 2]

    assert deltas == ["Looking up ", "both values.", "Values ", "received."]
    assert reply.text == "Values received."
    assert echo.inputs == ["alpha", "beta"]
    assert requests[0] == requests[1] == requests[2]
    for request in requests[:4]:
        wire = json.dumps(request["messages"])
        assert "[Earlier conversation summary]" in wire and "Original objective" in wire
        assert "Keep first recent task" in wire and "Keep second recent task" in wire
        assert archived_text not in wire
    _assert_contract_history(protocol, requests[3]["messages"], calls)
