import asyncio
import io
import json

import pytest
from rich.console import Console

from mini_agent.agent.loop import AgentRunner
from mini_agent.context.compactor import ContextManager, HistoryError, estimate_tokens, sanitize_history
from mini_agent.context.compactor import split_into_atomic_units
from mini_agent.observability.logger import SecretMasker
from mini_agent.observability.renderer import TerminalRenderer
from mini_agent.providers.anthropic_provider import to_anthropic_messages
from mini_agent.providers.base import NonRetryableProviderError
from mini_agent.providers.mock_provider import MockProvider
from mini_agent.providers.openai_provider import to_openai_messages
from mini_agent.schema.events import MessageDone, TextDelta, ToolCallReady
from mini_agent.schema.message import Message, TextBlock, TokenUsage, ToolResultBlock, ToolUseBlock
from mini_agent.tools.base import BaseTool, OutputLimits, ToolArguments, ToolRegistry, ToolSpec
from mini_agent.tools.output import OutputBuffer, truncate_tool_output


def text(role, content):
    return Message(role=role, blocks=[TextBlock(text=content)])


def call(call_id, name, **arguments):
    return ToolUseBlock(call_id=call_id, name=name, raw_arguments=json.dumps(arguments))


def result(tool_call, content, *, status="ok", truncated=False):
    return ToolResultBlock(
        call_id=tool_call.call_id, name=tool_call.name, content=content, status=status,
        is_error=status != "ok", truncated=truncated,
    )


def group(calls, results):
    return [Message(role="assistant", blocks=calls), Message(role="user", blocks=results)]


def turn(goal, reply):
    return [text("user", goal), text("assistant", reply)]


def summary_event(summary, usage=None):
    return [TextDelta(text=json.dumps(summary)), MessageDone(usage=usage)]


def read_archive(messages):
    summary = next(message for message in messages if message.text.startswith("[Earlier conversation summary]"))
    return json.loads(summary.text.split("\n", 1)[1])


def assert_protocol_pairs(messages, expected_ids):
    openai = to_openai_messages(messages)
    seen = []
    for index, message in enumerate(openai):
        if calls := message.get("tool_calls"):
            ids = [call["id"] for call in calls]
            assert [item["tool_call_id"] for item in openai[index + 1:index + 1 + len(ids)]] == ids
            seen.extend(ids)
    assert seen == expected_ids
    assert [message["tool_call_id"] for message in openai if message["role"] == "tool"] == expected_ids

    _, anthropic = to_anthropic_messages(messages)
    assert anthropic[0]["role"] == "user"
    roles = [message["role"] for message in anthropic]
    assert all(left != right for left, right in zip(roles, roles[1:]))
    seen = []
    for index, message in enumerate(anthropic):
        ids = [block["id"] for block in message["content"] if block["type"] == "tool_use"]
        if ids:
            returned = anthropic[index + 1]["content"][:len(ids)]
            assert [block["tool_use_id"] for block in returned if block["type"] == "tool_result"] == ids
            seen.extend(ids)
    assert seen == expected_ids
    assert [block["tool_use_id"] for message in anthropic for block in message["content"]
            if block["type"] == "tool_result"] == expected_ids


# 按完整问答和工具调用分组，再按调用 ID 把乱序结果排回调用顺序。
def test_atomic_units_preserve_text_exchanges_and_order_tool_results_by_call_id():
    first = call("a", "read_file", path="one.txt")
    second = call("b", "read_file", path="two.txt")
    history = [*turn("First request", "Done"), text("user", "Read both files"),
               *group([first, second], [result(second, "two"), result(first, "one")]),
               text("user", "Next task")]

    units = split_into_atomic_units(history)

    assert [len(unit) for unit in units] == [2, 1, 2, 1]
    assert units[0] == tuple(history[:2])
    assert [block.call_id for block in history[4].tool_results] == ["b", "a"]
    assert_protocol_pairs(sanitize_history(history), ["a", "b"])


# 历史中的工具调用与结果无法正确配对时，拒绝转换。
@pytest.mark.parametrize("problem", ["orphan", "missing", "duplicate", "wrong name", "intervening text", "leading assistant"])
def test_sanitize_rejects_history_that_cannot_be_translated(problem):
    first = call("a", "read_file", path="one.txt")
    second = call("b", "read_file", path="two.txt")
    calls, results = group([first, second], [result(first, "one"), result(second, "two")])
    histories = {
        "orphan": [text("user", "read"), results],
        "missing": [text("user", "read"), calls],
        "duplicate": [text("user", "read"), *group([first, second], [result(first, "one"), result(first, "one")])],
        "wrong name": [text("user", "read"), *group([first, second], [
            result(first, "one"), ToolResultBlock(call_id="b", name="grep", content="two"),
        ])],
        "intervening text": [text("user", "read"), calls, text("user", "interrupt"), results],
        "leading assistant": [text("system", "instructions"), text("assistant", "wrong first turn")],
    }
    with pytest.raises(HistoryError):
        sanitize_history(histories[problem])


# 一级压缩只缩短旧工具结果并保留截断提示，无需请求模型。
@pytest.mark.asyncio
async def test_level_one_folds_old_tool_payload_and_keeps_truncation_hint_without_model_call():
    reading = call("old", "read_file", path="server.log", start_line=1, end_line=5000)
    note = "[输出已截断，共 5000 行，可使用 read_file 指定行号范围继续读取]"
    original = result(reading, ("2026-12-11 repeated diagnostic payload\n" * 150) + note, truncated=True)
    recent = [message for index in range(3) for message in turn(f"Recent task {index}", "Completed")]
    history = [text("user", "Read the logs"), *group([reading], [original]), text("assistant", "Read them."), *recent]
    provider = MockProvider([])
    manager = ContextManager(625)

    prepared = await manager.prepare(history, provider, (), asyncio.Event())

    assert estimate_tokens(history) > manager.limit >= estimate_tokens(prepared.messages)
    assert not provider.requests
    assert prepared.messages[-len(recent):] == tuple(recent)
    folded = prepared.messages[2].tool_results[0]
    assert folded.call_id == original.call_id and folded.status == "ok"
    assert folded.compacted and folded.truncated
    assert "[read_file ok | compacted]" in folded.content
    assert "[Earlier tool output compacted; re-run tool if full content is needed]" in folded.content
    assert '"path":"server.log"' in folded.content and '"start_line":1' in folded.content
    assert note in folded.content
    assert "repeated diagnostic payload\n" * 10 not in folded.content
    assert not history[2].tool_results[0].compacted
    assert_protocol_pairs(prepared.messages, ["old"])
    openai_tool_msg = next(msg for msg in to_openai_messages(prepared.messages) if msg["role"] == "tool")
    assert "[Earlier tool output compacted; re-run tool if full content is needed]" in openai_tool_msg["content"]
    _, anthropic_msgs = to_anthropic_messages(prepared.messages)
    anthropic_tool_block = next(
        block for msg in anthropic_msgs for block in msg["content"] if block["type"] == "tool_result"
    )
    assert "[Earlier tool output compacted; re-run tool if full content is needed]" in anthropic_tool_block["content"]


# 即使容量限制落在一组工具调用中间，也要保留完整的调用与结果配对。
@pytest.mark.asyncio
async def test_budget_boundary_inside_multi_tool_group_never_leaves_partial_history():
    old_edit = call("older-edit", "edit_file", path="src/core.py", old_string="draft", new_string="stable")
    old_search = call("older-search", "grep", pattern="test")
    recent_read = call("recent-read", "read_file", path="src/core.py")
    recent_list = call("recent-list", "list_files", path="tests")
    old = [text("user", "Ship the parser change"), *group(
        [old_edit, old_search],
        [result(old_edit, "Edited core.py"), result(old_search, "Tests directory missing", status="error")],
    ), text("assistant", "Add parser tests before shipping. " + "Old detail. " * 70)]
    recent = [text("user", "Verify the file"), *group(
        [recent_read, recent_list], [result(recent_read, "stable\n" * 170), result(recent_list, "test_parser.py")],
    ), *turn("Run a check", "It passed."), text("user", "Continue the current task")]
    history = [text("system", "Work within the given directory"), *old, *recent]
    index = next(index for index, message in enumerate(history) if message.tool_results)
    budget = estimate_tokens(history[index:])
    assert estimate_tokens(history[index - 1:]) > budget
    manager = ContextManager(budget, threshold=1)
    provider = MockProvider([NonRetryableProviderError("Summary unavailable")])

    prepared = await manager.prepare(history, provider, (), asyncio.Event())

    assert len(provider.requests) == 1 and prepared.summary_usage == (None,)
    assert prepared.messages[0] == history[0]
    assert prepared.messages[-len(recent):] == tuple(recent)
    archive = read_archive(prepared.messages)
    assert "Ship the parser change" in archive["user_goals"]
    assert "stable" in archive["changed_files"]["src/core.py"]
    assert any("Add parser tests" in task for task in archive["pending_tasks"])
    assert any("Tests directory missing" in error for error in archive["errors"])
    assert_protocol_pairs(prepared.messages, ["recent-read", "recent-list"])


# 二级压缩用当前模型生成摘要，后续请求复用已有摘要。
@pytest.mark.asyncio
async def test_level_two_summarizes_with_same_provider_and_reuses_archive():
    write = call("write", "write_file", path="src/worker.py", content="run = True")
    old = [text("user", "Build a job worker with retries"), *group([write], [result(write, "Wrote file")]),
           text("assistant", "Still need coverage for duplicate jobs. " + "Old code detail. " * 43)]
    recent = [message for index in range(3) for message in turn(
        f"Recent task {index}", f"Recent reply {index}. " + "Relevant current detail. " * 17,
    )]
    history = [*old, *recent]
    usage = TokenUsage(input_tokens=411, output_tokens=31)
    provider = MockProvider([
        summary_event({
            "user_goals": ["Build a job worker with retries"],
            "changed_files": {"src/worker.py": "Added job worker."},
            "pending_tasks": ["Write duplicate-job tests"], "errors": [],
        }, usage),
        summary_event({"user_goals": ["Recent task 0"], "changed_files": {}, "pending_tasks": [], "errors": []}),
        summary_event({
            "user_goals": ["Build a job worker with retries", "Recent task 0"],
            "changed_files": {"src/worker.py": "Added worker, run = True."},
            "pending_tasks": ["Write duplicate-job tests"], "errors": [],
        }),
    ])
    manager = ContextManager(875)

    prepared = await manager.prepare(history, provider, (), asyncio.Event())
    again = await manager.prepare(history, provider, (), asyncio.Event())

    assert estimate_tokens(history) > manager.limit
    assert prepared.summary_usage == (usage,)
    assert again.summary_usage == () and again.messages == prepared.messages
    assert len(provider.requests) == 1
    assert not provider.requests[0].tools
    transcript = json.loads(provider.requests[0].messages[-1].text)["earlier_messages"]
    assert [message["role"] for message in transcript] == ["user", "assistant", "user", "assistant"]
    assert prepared.messages[-len(recent):] == tuple(recent)
    archive = read_archive(prepared.messages)
    assert archive["user_goals"] == ["Build a job worker with retries"]
    assert "Added job worker" in archive["changed_files"]["src/worker.py"]
    assert "run = True" in archive["changed_files"]["src/worker.py"]
    assert "Write duplicate-job tests" in archive["pending_tasks"]
    assert_protocol_pairs(prepared.messages, [])

    newest = turn("A new request", "Keep this latest information. " * 40)
    extended = await manager.prepare([*history, *newest], provider, (), asyncio.Event())

    assert len(provider.requests) == 3
    assert "Shorten prior_summary" in provider.requests[2].messages[0].text
    assert estimate_tokens(extended.messages) <= manager.context_window
    second_request = json.loads(provider.requests[1].messages[-1].text)
    assert second_request["prior_summary"]["user_goals"] == ["Build a job worker with retries"]
    assert second_request["earlier_messages"][0]["blocks"][0]["text"] == "Recent task 0"
    assert extended.messages[-6:] == (*recent[2:], *newest)
    extended_archive = read_archive(extended.messages)
    assert "Build a job worker with retries" in extended_archive["user_goals"]
    assert "Write duplicate-job tests" in extended_archive["pending_tasks"]


# 即使压缩后仍超出限制，也要保留近期对话和工具结果。
@pytest.mark.asyncio
async def test_recent_turns_and_tool_results_survive_when_the_threshold_is_unreachable():
    reading = call("recent", "read_file", path="data.txt")
    history = [*turn("First task", "Useful large message " * 200), text("user", "Second task"),
               *group([reading], [result(reading, "output " * 500)]), text("user", "Third task")]
    manager = ContextManager(180)
    provider = MockProvider([])

    prepared = await manager.prepare(history, provider, (), asyncio.Event())

    assert [message.id for message in prepared.messages] == [message.id for message in history]
    assert prepared.messages[4].tool_results[0].compacted
    assert estimate_tokens(prepared.messages) > manager.limit
    assert not provider.requests
    assert_protocol_pairs(prepared.messages, ["recent"])


# 待摘要的历史本身就超过模型容量时，跳过摘要请求。
@pytest.mark.asyncio
async def test_summary_request_is_skipped_if_the_archived_transcript_itself_would_overflow():
    old = turn("Original objective", "Very large assistant response. " * 750)
    recent = [message for index in range(3) for message in turn(f"Task {index}", f"Reply {index}")]
    provider = MockProvider([])
    prepared = await ContextManager(600).prepare([*old, *recent], provider, (), asyncio.Event())

    assert not provider.requests
    assert prepared.messages[-len(recent):] == tuple(recent)
    assert "Original objective" in read_archive(prepared.messages)["user_goals"]


class LargeTool(BaseTool[ToolArguments]):
    name = "large_tool"
    description = "Yield sample text."
    args_model = ToolArguments

    async def run(self, arguments):
        return "Alpha\n中文\nGamma\nDelta"


# 工具输出过长时，先截断再放入下一次模型请求。
@pytest.mark.asyncio
async def test_runner_truncates_plain_tool_output_before_refilling_the_model_history():
    tools = ToolRegistry([LargeTool()])
    provider = MockProvider([
        [ToolCallReady(index=0, call=call("large", "large_tool")), MessageDone()],
        [TextDelta(text="Done."), MessageDone()],
    ])
    runner = AgentRunner(provider, tools, output_limits=OutputLimits(lines=2, bytes=10))

    await runner.run_turn("Get a sample")

    block = provider.requests[1].messages[-1].tool_results[0]
    assert block.truncated and block.status == "ok"
    assert block.content == "Alpha\n中\n[输出已截断，共 4 行，可使用 read_file 指定行号范围继续读取]"


# 工具已截断输出时，保留原始数量和截断提示。
def test_existing_source_truncation_keeps_original_count_and_hint():
    limit = OutputLimits(lines=2, bytes=5)
    buffer = OutputBuffer(limit)
    buffer.append(b"first\nsecond\nthird\nfourth\n")
    limited = buffer.render()
    compact = truncate_tool_output(limited, limit)

    assert compact is limited
    assert compact.content == "first\n[输出已截断，共 4 行，可使用 read_file 指定行号范围继续读取]"


# 请求模型前准备上下文，并把生成摘要消耗的 Token 计入本轮用量。
@pytest.mark.asyncio
async def test_runner_prepares_context_and_includes_summary_usage_in_turn_total():
    old = turn("Original task", "Prior detail. " * 55)
    prior = [*turn("Previous first", "Keep this. " * 49), *turn("Previous second", "Keep this as well. " * 35)]
    prompt = "Current question. " * 32
    # The first scripted reply is for the summary request, which has no tools.
    summary_usage = TokenUsage(input_tokens=200, output_tokens=20)
    provider = MockProvider([
        [TextDelta(text="This is malformed summary JSON."), MessageDone(usage=summary_usage)],
        [TextDelta(text="Actual answer."), MessageDone(usage=TokenUsage(input_tokens=500, output_tokens=25))],
    ])
    runner = AgentRunner(provider, context_window=800)
    runner.history.extend([*old, *prior])

    result = await runner.run_turn(prompt)

    assert result.text == "Actual answer."
    assert len(provider.requests) == 2
    prepared = provider.requests[1].messages
    assert "Original task" in read_archive(prepared)["user_goals"]
    assert prepared[-len(prior) - 1:-1] == tuple(prior)
    assert prepared[-1].text == prompt
    assert runner.history[:len(old)] == old
    rendered = io.StringIO()
    renderer = TerminalRenderer(SecretMasker(), Console(file=rendered))
    renderer.usage(runner.history[-2:], summary_usage=runner.summary_usage)
    assert "Tokens  input 700  output 45" in rendered.getvalue()


# 估算 Token 数量时，计入工具定义和文本的 UTF-8 字节数。
def test_token_estimate_includes_tool_definitions_and_utf8():
    ascii_message = text("user", "123456")
    multibyte_message = text("user", "一二三四五六")
    tool = ToolSpec(name="sample", description="Inspect data.", input_schema={"type": "object"})
    assert estimate_tokens([multibyte_message]) > estimate_tokens([ascii_message])
    assert estimate_tokens([multibyte_message], [tool]) > estimate_tokens([multibyte_message])


# 无论摘要是新生成还是从缓存读取，都只在必要时缩短近期工具结果。
@pytest.mark.asyncio
async def test_new_and_cached_archives_fold_recent_results_only_as_needed():
    old = turn("Original goal", "old detail " * 600)
    first = call("first", "read_file", path="first.txt")
    second = call("second", "grep", pattern="ok")
    recent = [text("user", "Inspect"), *group([first, second], [
        result(first, "detail " * 800), result(second, "ok " * 150),
    ]), *turn("Check", "Done"), text("user", "Continue")]
    manager = ContextManager(800)
    provider = MockProvider([])
    for _ in range(2):
        prepared = await manager.prepare([*old, *recent], provider, (), asyncio.Event())
        assert estimate_tokens(prepared.messages) <= manager.limit
        assert read_archive(prepared.messages)["user_goals"] == ["Original goal"]
        blocks = next(m.tool_results for m in prepared.messages if m.tool_results)
        assert blocks[0].compacted and blocks[1] == recent[2].tool_results[1]
        assert_protocol_pairs(prepared.messages, ["first", "second"])
    assert not recent[2].tool_results[0].compacted
    assert not provider.requests


# 逐步精简摘要直到满足容量限制，并缓存最佳摘要。
@pytest.mark.asyncio
async def test_refines_until_under_budget_and_caches_best_summary():
    history = [*turn("Goal", "old " * 340), *turn("A", "a" * 600),
               *turn("B", "b" * 600), text("user", "C" * 540)]
    manager = ContextManager(1000)
    usage = TokenUsage(input_tokens=11, output_tokens=7)

    def reply(length):
        return summary_event({"user_goals": ["Goal"], "changed_files": {},
                              "pending_tasks": ["fix " + "x" * length], "errors": []}, usage)

    provider = MockProvider([reply(1000), reply(700), reply(10)])
    prepared = await manager.prepare(history, provider, (), asyncio.Event())
    assert prepared.summary_usage == (usage,) * 3
    assert estimate_tokens(prepared.messages) <= manager.limit
    assert prepared.messages[-5:] == tuple(history[-5:])
    assert read_archive(prepared.messages)["pending_tasks"] == ["fix " + "x" * 10]
    assert json.loads(provider.requests[2].messages[-1].text)["prior_summary"]["pending_tasks"] == ["fix " + "x" * 700]
    again = await manager.prepare(history, provider, (), asyncio.Event())
    assert again.messages == prepared.messages and not again.summary_usage
    assert len(provider.requests) == 3


# 新摘要没有节省空间时，保留上一次有效的摘要。
@pytest.mark.parametrize("failure", ["larger", "lost_goal", "invalid", "provider_error"])
@pytest.mark.asyncio
async def test_non_improving_refinement_keeps_last_good_archive(failure):
    history = [*turn("Goal", "old " * 340), *turn("A", "a" * 600),
               *turn("B", "b" * 600), text("user", "C" * 540)]
    summary = {"user_goals": ["Goal"], "changed_files": {}, "pending_tasks": ["x" * 900], "errors": []}
    bad = {
        "larger": summary_event(dict(summary, pending_tasks=["y" * 1800])),
        "lost_goal": summary_event(dict(summary, user_goals=[], pending_tasks=["fix"])),
        "invalid": [TextDelta(text="not json"), MessageDone()],
        "provider_error": NonRetryableProviderError("Unavailable"),
    }[failure]
    provider = MockProvider([summary_event(summary), bad])
    prepared = await ContextManager(1000).prepare(history, provider, (), asyncio.Event())
    assert len(provider.requests) == 2
    assert read_archive(prepared.messages)["pending_tasks"][0] == "x" * 900
    assert prepared.messages[-5:] == tuple(history[-5:])


# 仅最近三轮就超出限制时，在原位置用摘要替换已完成的回答。
@pytest.mark.asyncio
async def test_three_turns_alone_overflow_summarizes_completed_answer_in_place():
    history = [*turn("First", "a" * 1750), *turn("Second", "b" * 950), text("user", "c" * 350)]
    provider = MockProvider([summary_event({
        "user_goals": ["First"], "changed_files": {}, "pending_tasks": ["Run checks"], "errors": [],
    })])
    manager = ContextManager(1000)
    prepared = await manager.prepare(history, provider, (), asyncio.Event())
    assert estimate_tokens(history) > manager.context_window
    assert estimate_tokens(prepared.messages) <= manager.limit
    assert [m.id for m in prepared.messages] == [m.id for m in history]
    assert prepared.messages[0] == history[0] and prepared.messages[2:] == tuple(history[2:])
    assert "Run checks" in prepared.messages[1].text and history[1].text == "a" * 1750
    assert_protocol_pairs(prepared.messages, [])


# 即使每次只节省一个 Token，也要限制精简摘要的次数。
@pytest.mark.asyncio
async def test_refinement_is_bounded_even_when_each_summary_saves_one_token():
    history = [*turn("Goal", "old " * 340), *turn("A", "a" * 600),
               *turn("B", "b" * 600), text("user", "C" * 540)]
    provider = MockProvider([
        summary_event({"user_goals": ["Goal"], "changed_files": {},
                       "pending_tasks": ["x" * size], "errors": []})
        for size in (900, 897, 894, 891, 888)
    ])
    prepared = await ContextManager(1000).prepare(history, provider, (), asyncio.Event())
    assert len(provider.requests) == 4
    assert read_archive(prepared.messages)["pending_tasks"] == ["x" * 891]
