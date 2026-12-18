import os

import pytest


@pytest.fixture(autouse=True)
def isolate_local_configuration(request, tmp_path, monkeypatch):
    if request.node.get_closest_marker("live") is not None:
        return

    provider_keys = {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY"}
    for name in tuple(os.environ):
        if name.upper().startswith("MINI_AGENT_") or name.upper() in provider_keys:
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
