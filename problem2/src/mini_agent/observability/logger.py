import asyncio
import json
import os
import re
from collections.abc import AsyncIterator, Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mini_agent.providers.base import BaseProvider, NonRetryableProviderError, ToolCallBuffer
from mini_agent.schema.events import MessageDone, StreamEvent, TextDelta, ToolCallDelta, ToolCallReady
from mini_agent.schema.message import Message, ToolUseBlock
from mini_agent.tools.base import ToolSpec

_REDACTED = "[REDACTED]"
_KEY_PATTERN = r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]+"
# Keep one preceding identifier character so a chunk boundary cannot turn
# "task-list" into a standalone "sk-list". Configured keys always match literally.
_KEY_SUFFIX = re.compile(r"(?:[A-Za-z0-9_]?(?:sk-[A-Za-z0-9_-]*|sk|s)|[A-Za-z0-9_])\Z")


class SecretMasker:
    def __init__(self, secrets: Iterable[str] = ()) -> None:
        literals = {secret for secret in secrets if secret}
        # Some tools wrap content in JSON before it reaches the logger or renderer.
        escaped = {
            json.dumps(secret, ensure_ascii=ascii_only)[1:-1]
            for secret in literals for ascii_only in (False, True)
        }
        variants = sorted(literals | escaped, key=len, reverse=True)
        self._pattern = re.compile("|".join([*(re.escape(secret) for secret in variants), _KEY_PATTERN]))
        self._prefixes = {secret[:index] for secret in variants for index in range(1, len(secret))}
        self._prefix_limit = max(map(len, self._prefixes), default=0)

    @classmethod
    def from_environment(cls, secrets: Iterable[str] = ()) -> "SecretMasker":
        env_keys = [
            value for name, value in os.environ.items() if name == "API_KEY" or name.endswith("_API_KEY")
        ]
        return cls([*secrets, *env_keys])

    def mask(self, text: str) -> str:
        return self._pattern.sub(lambda _: _REDACTED, text)

    def mask_record(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.mask(value)
        if isinstance(value, list):
            return [self.mask_record(item) for item in value]
        if isinstance(value, dict):
            return {self.mask(key): self.mask_record(item) for key, item in value.items()}
        return value

    def split_stream(self, text: str) -> tuple[str, str]:
        """Mask the available prefix and retain anything a later chunk can complete."""
        cutoff = len(text)
        suffix = _KEY_SUFFIX.search(text)
        if suffix:
            cutoff = suffix.start()
        for size in range(min(len(text), self._prefix_limit), 0, -1):
            if text[-size:] in self._prefixes:
                cutoff = min(cutoff, len(text) - size)
                break
        for match in self._pattern.finditer(text):
            if match.start() < cutoff < match.end():
                cutoff = match.start()
                break
        return self.mask(text[:cutoff]), text[cutoff:]


class JsonlLogger:
    def __init__(self, path: Path, masker: SecretMasker) -> None:
        self.path = path
        self.masker = masker

    def write(self, record: dict[str, Any]) -> None:
        line = json.dumps(self.masker.mask_record(record), ensure_ascii=False)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as log:
                log.write(line + "\n")
        except OSError:
            raise NonRetryableProviderError("Could not write the request log.") from None


class LoggedProvider:
    """Log the canonical payload and response for each provider attempt."""

    def __init__(
        self, provider: BaseProvider, logger: JsonlLogger, *, name: str, model: str | None,
    ) -> None:
        self.provider = provider
        self.logger = logger
        self.name = name
        self.model = model

    async def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[StreamEvent]:
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "provider": self.name,
            "model": self.model,
            "request": {
                "messages": [message.model_dump(mode="json") for message in messages],
                "tools": [tool.model_dump(mode="json") for tool in tools],
            },
            "outcome": "incomplete",
        }
        text_fragments: list[str] = []
        pending: dict[int, ToolCallBuffer] = {}
        ready: dict[int, ToolUseBlock] = {}
        done = None
        try:
            async for event in self.provider.stream(messages, tools, cancel_event):
                if isinstance(event, TextDelta):
                    text_fragments.append(event.text)
                elif isinstance(event, ToolCallDelta):
                    if event.index not in pending:
                        pending[event.index] = ToolCallBuffer()
                    pending[event.index].append(event)
                elif isinstance(event, ToolCallReady):
                    ready[event.index] = event.call
                elif isinstance(event, MessageDone):
                    done = event
                yield event
            if done is not None:
                record["outcome"] = "complete"
        except asyncio.CancelledError:
            record["outcome"] = "cancelled"
            raise
        except Exception as error:
            record["outcome"] = "error"
            record["error"] = str(error)
            raise
        finally:
            calls = {
                index: {"call_id": call.call_id, "name": call.name, "raw_arguments": call.raw_arguments}
                for index, call in pending.items()
            }
            calls.update({index: call.model_dump(mode="json") for index, call in ready.items()})
            record["response"] = {
                "text": "".join(text_fragments),
                "tool_calls": [{"index": index, **calls[index]} for index in sorted(calls)],
                "finish_reason": done.finish_reason if done else None,
                "usage": done.usage.model_dump() if done and done.usage else None,
            }
            await asyncio.to_thread(self.logger.write, record)
