import os
from functools import partial
from pathlib import Path

import anthropic
import openai
import pytest
from dotenv import dotenv_values

from mini_agent.agent.loop import AgentRunner
from mini_agent.config import DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
from mini_agent.providers.anthropic_provider import AnthropicProvider
from mini_agent.providers.openai_provider import OpenAIProvider
from mini_agent.tools.base import ToolRegistry
from tests.test_kernel_loop import EchoTool

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def deepseek_key():
    if os.environ.get("RUN_LIVE_TESTS") != "1":
        pytest.skip("Set RUN_LIVE_TESTS=1 to run the DeepSeek smoke tests.")
    key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if not key:
        path = Path(__file__).resolve().parents[1] / ".env"
        key = (dotenv_values(path, encoding="utf-8").get("DEEPSEEK_API_KEY") or "").strip()
    if not key or key in {"your-deepseek-api-key-here", "your-api-key-here"}:
        pytest.skip("A DeepSeek API key is required in the environment or project .env.")
    return key


# 通过两种协议请求真实 DeepSeek，检查 echo 工具执行、结果回传和流式回答。
@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
@pytest.mark.asyncio
async def test_deepseek_live_stream_and_tool_round_trip(protocol, deepseek_key, monkeypatch):
    model = os.environ.get("DEEPSEEK_LIVE_MODEL", DEEPSEEK_MODEL)
    if protocol == "openai":
        client = openai.AsyncOpenAI(api_key=deepseek_key, base_url=DEEPSEEK_BASE_URL, max_retries=0, timeout=60)
        resource = client.chat.completions
        provider = OpenAIProvider(client, model)
    else:
        client = anthropic.AsyncAnthropic(
            api_key=deepseek_key, base_url="https://api.deepseek.com/anthropic", max_retries=0, timeout=60,
        )
        resource = client.messages
        provider = AnthropicProvider(client, model, max_tokens=512)

    async with client:
        if model != DEEPSEEK_MODEL:
            # Newer models enable thinking by default. This contract exercises the
            # standard tool transcript shared by both adapters.
            create = partial(resource.create, extra_body={"thinking": {"type": "disabled"}})
            monkeypatch.setattr(resource, "create", create)
        echo = EchoTool()
        chunks = []
        runner = AgentRunner(provider, ToolRegistry([echo]), max_steps=5)
        reply = await runner.run_turn(
            'Call the echo tool with {"text":"stream-probe-42"}. '
            "After receiving the tool result, reply with the echoed value.",
            on_text=chunks.append,
        )

    tool_results = [block for message in runner.history for block in message.tool_results]
    assert "stream-probe-42" in echo.inputs
    assert any(not block.is_error and block.content == "stream-probe-42" for block in tool_results)
    assert chunks and reply.status == "complete" and "stream-probe-42" in reply.text
