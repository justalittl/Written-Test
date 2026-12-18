import json
from contextlib import asynccontextmanager

import anthropic
import openai
import pytest
from typer.testing import CliRunner

from mini_agent.agent.guardrails import LoopDetector
from mini_agent.agent.loop import AgentRunner
from mini_agent.agent.parser import bind_tool_call
from mini_agent.cli import app
from mini_agent.context.compactor import sanitize_history
from mini_agent.providers.anthropic_provider import AnthropicProvider, to_anthropic_messages
from mini_agent.providers.mock_provider import MockProvider
from mini_agent.providers.openai_provider import OpenAIProvider, to_openai_messages
from mini_agent.schema.events import MessageDone, TextDelta, ToolCallReady
from mini_agent.schema.message import ToolUseBlock
from mini_agent.tools.base import ToolRegistry
from mini_agent.tools.fs_tools import ReadFileTool, WriteFileTool
from mini_agent.tools.sandbox import WorkspaceSandbox
from tests.test_kernel_loop import EchoTool
from tests.test_providers import (
    anthropic_block, anthropic_end, anthropic_sse, anthropic_start, mock_sdk_client, openai_chunk, openai_sse,
)


def ready(name, arguments, call_id, *, index=0):
    return ToolCallReady(index=index, call=ToolUseBlock(call_id=call_id, name=name, raw_arguments=arguments))


def text_reply(text):
    return [TextDelta(text=text), MessageDone()]


def fallback(name, arguments, *, field="arguments", fenced=False):
    envelope = json.dumps({"name": name, field: arguments})
    return f"```json\n{envelope}\n```" if fenced else envelope


def _sdk_script(protocol, partial):
    if protocol == "openai":
        def _call(call_id, arguments, reason):
            return openai_sse(openai_chunk({"tool_calls": [
                {"index": 0, "id": call_id, "type": "function",
                 "function": {"name": "echo", "arguments": arguments}},
            ]}, reason=reason))

        return (
            _call("partial", partial, "length"), _call("fixed", '{"text":"recovered"}', "tool_calls"),
            openai_sse(openai_chunk({"content": "Success."}, reason="stop")),
        )

    def _call(call_id, arguments, reason, *, closed):
        block = anthropic_block(
            0, {"type": "tool_use", "id": call_id, "name": "echo", "input": {}},
            {"type": "input_json_delta", "partial_json": arguments},
        )
        return anthropic_sse(anthropic_start(), *(block if closed else block[:-1]), *anthropic_end(reason))

    return (
        _call("partial", partial, "max_tokens", closed=False),
        _call("fixed", '{"text":"recovered"}', "tool_use", closed=True),
        anthropic_sse(anthropic_start(), *anthropic_block(0, {"type": "text", "text": "Success."}), *anthropic_end()),
    )


# 工具参数因输出上限被截断时，返回错误并确保历史仍可用于下一次请求。
@pytest.mark.parametrize("protocol,reason", [("openai", "length"), ("anthropic", "max_tokens")])
@pytest.mark.asyncio
async def test_truncated_native_tool_json_is_reported_and_replayed_as_valid_history(protocol, reason):
    sdk, client_class, provider_class = {
        "openai": (openai, openai.AsyncOpenAI, OpenAIProvider),
        "anthropic": (anthropic, anthropic.AsyncAnthropic, AnthropicProvider),
    }[protocol]
    partial = '{"text":"missing the end'
    responses = iter(_sdk_script(protocol, partial))
    requests = []

    def handler(http, request):
        requests.append(json.loads(request.content))
        return http.Response(200, text=next(responses), headers={"content-type": "text/event-stream"})

    async with client_class(
        api_key="placeholder", base_url="https://test.invalid", max_retries=0,
        http_client=mock_sdk_client(sdk, handler),
    ) as client:
        tool = EchoTool()
        runner = AgentRunner(provider_class(client, "test"), ToolRegistry([tool]))
        result = await runner.run_turn("Echo the supplied value")

    assert result.text == "Success." and tool.inputs == ["recovered"]
    assert runner.history[1].tool_calls[0].raw_arguments == partial
    first_result = runner.history[2].tool_results[0]
    assert first_result.status == "error" and first_result.is_error and first_result.call_id == "partial"
    assert f"token limit ({reason})" in first_result.content
    assert "Split the work into smaller tool calls" in first_result.content
    assistant, result_message = requests[1]["messages"][-2:]
    if protocol == "openai":
        assert assistant["tool_calls"][0]["function"]["arguments"] == "{}"
        assert result_message["tool_call_id"] == "partial" and result_message["content"] == first_result.content
    else:
        assert assistant["content"][0]["input"] == {}
        assert result_message["content"][0]["tool_use_id"] == "partial"
        assert result_message["content"][0]["is_error"] is True


# 未知工具、缺少参数、类型错误和非法 JSON 分别返回对应的工具错误。
@pytest.mark.asyncio
async def test_unknown_tool_missing_field_wrong_type_and_bad_json_are_individual_tool_errors():
    script = [
        ready("missing_tool", "{}", "unknown", index=0),
        ready("echo", "{}", "required", index=1),
        ready("echo", '{"text":42}', "type", index=2),
        ready("echo", '{"text":}', "json", index=3),
        ready("echo", '["not an object"]', "shape", index=4),
        ready("echo", '{"text":"ok"}', "valid", index=5),
        MessageDone(finish_reason="tool_calls"),
    ]
    tool = EchoTool()
    provider = MockProvider([script, text_reply("Completed the valid call.")])
    runner = AgentRunner(provider, ToolRegistry([tool]))
    result = await runner.run_turn("Try these calls")

    assert result.text == "Completed the valid call." and tool.inputs == ["ok"]
    results = provider.requests[1].messages[-1].tool_results
    assert [block.call_id for block in results] == ["unknown", "required", "type", "json", "shape", "valid"]
    assert [block.status for block in results] == ["error"] * 5 + ["ok"]
    assert "Unknown tool: missing_tool" in results[0].content
    assert "text: Field required" in results[1].content
    assert "text: Input should be a valid string" in results[2].content
    assert "Invalid JSON" in results[3].content and "line 1, column" in results[3].content
    assert "JSON object" in results[4].content


# 把符合格式的纯文本工具调用转成原生调用记录，并分配唯一 ID。
@pytest.mark.parametrize("fenced,field", [(False, "arguments"), (True, "input")])
@pytest.mark.asyncio
async def test_text_tool_calls_use_native_history_and_unique_ids(fenced, field):
    document = fallback("echo", {"text": "original value"}, fenced=fenced, field=field)
    provider = MockProvider([text_reply(document), text_reply("Done."), text_reply(document), text_reply("Again.")])
    tool = EchoTool()
    runner = AgentRunner(provider, ToolRegistry([tool]))

    assert (await runner.run_turn("Echo once")).text == "Done."
    assert (await runner.run_turn("Echo another time")).text == "Again."
    assert tool.inputs == ["original value", "original value"]
    assert len(provider.requests) == 4
    ids = []
    for request in provider.requests[1::2]:
        assistant, result_message = request.messages[-2:]
        call, = assistant.tool_calls
        result, = result_message.tool_results
        assert call.call_id == result.call_id and call.source == "text_fallback"
        assert not assistant.text
        ids.append(call.call_id)
        messages = sanitize_history(request.messages)
        openai_messages = to_openai_messages(messages)
        assert openai_messages[-2]["tool_calls"][0]["id"] == openai_messages[-1]["tool_call_id"] == call.call_id
        _, anthropic_messages = to_anthropic_messages(messages)
        assert anthropic_messages[-2]["content"][0]["id"] == call.call_id
        assert anthropic_messages[-1]["content"][0]["tool_use_id"] == call.call_id
    assert ids[0] != ids[1]


# 带说明文字的示例或含义不明确的 JSON 保留为普通文本。
@pytest.mark.parametrize("text", [
    "Here is an example.\n" + fallback("echo", {"text": "sample"}, fenced=True),
    fallback("echo", {"text": "sample"}, fenced=True) + "\nUse this as documentation.",
    '{"name":"echo","arguments":{"text":"sample"},"description":"an example"}',
    '{"name":"unknown","arguments":{}}',
    '{"name":"echo","arguments":["sample"]}',
    '{"name":"echo","arguments":{},"input":{}}',
    '{"name":"other","name":"echo","arguments":{}}',
    r'{"name":"echo","arguments":{"text":"\ud800"}}',
    '{"sample":{"name":"echo","arguments":{}}}',
])
@pytest.mark.asyncio
async def test_prose_examples_and_ambiguous_envelopes_are_returned_as_text(text):
    tool = EchoTool()
    provider = MockProvider([text_reply(text)])
    runner = AgentRunner(provider, ToolRegistry([tool]))
    assert (await runner.run_turn("Respond to this task")).text == text
    assert not tool.inputs and not runner.history[-1].tool_calls
    assert len(provider.requests) == 1


# 模型同时返回文本和原生工具调用时，优先处理原生调用。
@pytest.mark.asyncio
async def test_native_tool_channel_takes_precedence_over_fallback_text():
    tool = EchoTool()
    provider = MockProvider([
        [TextDelta(text=fallback("echo", {"text": "text envelope"})),
         ready("echo", '{"text":"native"}', "native"), MessageDone()],
        text_reply("Done."),
    ])
    runner = AgentRunner(provider, ToolRegistry([tool]))
    await runner.run_turn("Echo once")
    assert tool.inputs == ["native"]
    assert runner.history[1].tool_calls[0].source == "native"


# 从文本识别出的工具调用同样要校验参数、检查路径并确认危险操作。
@pytest.mark.asyncio
async def test_text_fallback_runs_pydantic_sandbox_and_dangerous_action_confirmation(tmp_path):
    sandbox = tmp_path / "workspace"
    sandbox.mkdir()
    confirmations = []
    decisions = iter((False, True))

    async def confirm(preview):
        confirmations.append(preview)
        return next(decisions)

    payloads = [
        {"path": "note.txt"},
        {"path": "../outside.txt", "content": "outside"},
        {"path": "note.txt", "content": "rejected"},
        {"path": "note.txt", "content": "approved"},
    ]
    provider = MockProvider([
        response for arguments in payloads
        for response in [text_reply(fallback("write_file", arguments)), text_reply("Done.")]
    ])
    runner = AgentRunner(provider, ToolRegistry([WriteFileTool(WorkspaceSandbox(sandbox))]), confirm=confirm)
    for index in range(len(payloads)):
        await runner.run_turn("Write the requested file")
        if index < 3:
            assert not (sandbox / "note.txt").exists()
    results = [request.messages[-1].tool_results[0] for request in provider.requests[1::2]]
    assert [block.status for block in results] == ["error", "error", "rejected", "ok"]
    assert "content: Field required" in results[0].content
    assert "outside the workspace" in results[1].content
    assert len(confirmations) == 2 and "+rejected" in confirmations[0] and "+approved" in confirmations[1]
    assert (sandbox / "note.txt").read_text() == "approved"
    assert not (tmp_path / "outside.txt").exists()


# 参数顺序不同或省略默认值时，仍能识别相同的工具调用。
def test_loop_fingerprint_uses_validated_defaults_and_ignores_json_key_order(tmp_path):
    detector = LoopDetector()
    registry = ToolRegistry([ReadFileTool(WorkspaceSandbox(tmp_path))])
    raw_arguments = ['{"path":"input.txt","start_line":1}', '{"start_line":1,"path":"input.txt"}',
                     '{"path":"input.txt"}', '{"path":"input.txt","end_line":1}']
    decisions = []
    for index, raw in enumerate(raw_arguments):
        call = ready("read_file", raw, str(index)).call
        bind_tool_call(call, registry, None)
        decisions.append(detector.observe(call))
    assert decisions == [None, None, "warn", None]


# 重复调用先警告再停止，为跳过的调用补齐结果，并允许下一轮对话。
@pytest.mark.parametrize("actions", ["AAAA", "ABABA", "ABCABCA"])
@pytest.mark.asyncio
async def test_loop_warning_then_stop_pairs_skipped_calls_and_allows_next_turn(actions):
    script = []
    for index, value in enumerate(actions):
        batch = [ready("echo", json.dumps({"text": value}), f"call-{index}")]
        if index == len(actions) - 1:
            batch.append(ready("echo", '{"text":"must not run"}', "unexecuted", index=1))
        script.append([*batch, MessageDone()])
    provider = MockProvider([*script, [ready("echo", '{"text":"A"}', "new-turn"), MessageDone()],
                             text_reply("Resumed.")])
    tool = EchoTool()
    runner = AgentRunner(provider, ToolRegistry([tool]))

    result = await runner.run_turn("Try the task")

    assert result.status == "tool_loop" and "Enter a new instruction" in result.text
    assert len(provider.requests) == len(actions)
    assert tool.inputs == list(actions[:-2])
    warning, = provider.requests[-1].messages[-1].tool_results
    assert warning.is_error and "Choose different steps" in warning.content
    stopped, skipped = runner.history[-1].tool_results
    assert stopped.is_error and "repeated after a warning" in stopped.content
    assert skipped.is_error and "skipped" in skipped.content
    sanitize_history(runner.history)
    assert (await runner.run_turn("Try again from a new instruction")).text == "Resumed."
    assert tool.inputs[-1] == "A"


# 首次发现循环时跳过本批剩余调用，让模型先看到警告。
@pytest.mark.asyncio
async def test_first_loop_warning_reaches_model_before_stopping_or_running_more_calls():
    tool = EchoTool()
    provider = MockProvider([
        [ready("echo", '{"text":"A"}', "first"), MessageDone()],
        [ready("echo", '{"text":"A"}', "second"), MessageDone()],
        [ready("echo", '{"text":"A"}', "third"), ready("echo", '{"text":"A"}', "fourth", index=1), MessageDone()],
        [ready("echo", '{"text":"B"}', "revised"), MessageDone()],
        text_reply("Changed approach."),
    ])
    runner = AgentRunner(provider, ToolRegistry([tool]))

    assert (await runner.run_turn("Try the task")).text == "Changed approach."
    warning, skipped = provider.requests[3].messages[-1].tool_results
    assert "Choose different steps" in warning.content and "skipped" in skipped.content
    assert tool.inputs == ["A", "A", "B"]


# 命令行显示循环停止提示后，仍能接收下一条用户输入。
def test_cli_shows_tool_loop_notice_and_accepts_another_turn(tmp_path, monkeypatch):
    (tmp_path / "note.txt").write_text("sample")
    provider = MockProvider([
        *([ready("read_file", '{"path":"note.txt"}', f"repeat-{index}"), MessageDone()] for index in range(4)),
        text_reply("Continued."),
    ])

    @asynccontextmanager
    async def open_mock(settings):
        yield provider

    monkeypatch.setattr("mini_agent.cli.open_provider", open_mock)
    result = CliRunner().invoke(app, input="read\ntry a new instruction\n/exit\n")

    assert result.exit_code == 0, result.output
    assert "Enter a new instruction to continue" in result.output
    assert "Continued." in result.output
