import json
from collections import deque
from hashlib import sha256
from typing import Literal

from mini_agent.schema.message import ToolUseBlock
from mini_agent.schema.tool_input import decode_tool_input

LoopDecision = Literal["warn", "stop"]
_Fingerprint = tuple[str, str]
_Pattern = tuple[_Fingerprint, ...]


def _fingerprint(call: ToolUseBlock) -> _Fingerprint:
    arguments = call.parsed_args
    if arguments is None:
        try:
            arguments = decode_tool_input(call.raw_arguments)
        except (ValueError, RecursionError):
            raw = call.raw_arguments.strip().encode("utf-8", errors="backslashreplace")
            return call.name, sha256(b"invalid:" + raw).hexdigest()
    normalized = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return call.name, sha256(normalized.encode("ascii")).hexdigest()


class LoopDetector:
    """Find repeated actions or periods of two or three within one user turn."""

    def __init__(self, repeat_limit: int = 3) -> None:
        if repeat_limit < 2:
            raise ValueError("repeat_limit must be at least 2.")
        self._repeat_limit = repeat_limit
        self._recent: deque[_Fingerprint] = deque(maxlen=max(6, repeat_limit))
        self._warned: _Pattern | None = None

    def observe(self, call: ToolUseBlock) -> LoopDecision | None:
        self._recent.append(_fingerprint(call))
        pattern = self._repeating_suffix(tuple(self._recent))
        if pattern is None:
            self._warned = None
            return None
        if pattern == self._warned:
            return "stop"
        self._warned = pattern
        return "warn"

    def _repeating_suffix(self, recent: _Pattern) -> _Pattern | None:
        if len(recent) >= self._repeat_limit and recent[-self._repeat_limit:] == (recent[-1],) * self._repeat_limit:
            return (recent[-1],)
        for period in (2, 3):
            if len(recent) < 2 * period:
                continue
            cycle = recent[-period:]
            if len(set(cycle)) > 1 and recent[-2 * period:-period] == cycle:
                # A replay of the same cycle can start on any of its actions.
                return min(cycle[index:] + cycle[:index] for index in range(period))
        return None
