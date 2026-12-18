import codecs
from dataclasses import replace

from mini_agent.tools.base import OutputLimits, ToolOutput


def _bounded_prefix(chunk: bytes | bytearray, limits: OutputLimits) -> bytes | bytearray:
    if not limits.lines:
        return b""
    head = chunk[:limits.bytes]
    parts = head.split(b"\n", limits.lines)
    if len(parts) > limits.lines:
        return b"\n".join(parts[:-1]) + b"\n"
    return head


class OutputBuffer:
    """Keep a limited prefix while counting all input lines, including discarded data."""

    def __init__(self, limits: OutputLimits) -> None:
        self.limits = limits
        self._prefix = bytearray()
        self._kept_newlines = 0
        self._total_newlines = 0
        self._last_byte = b""
        self.truncated = False

    def append(self, chunk: bytes) -> None:
        if not chunk:
            return
        self._total_newlines += chunk.count(b"\n")
        self._last_byte = chunk[-1:]
        if self.truncated:
            return
        head = _bounded_prefix(chunk, OutputLimits(
            lines=self.limits.lines - self._kept_newlines,
            bytes=self.limits.bytes - len(self._prefix),
        ))
        self._prefix.extend(head)
        self._kept_newlines += head.count(b"\n")
        self.truncated = len(head) < len(chunk)

    def append_line(self, line: str) -> None:
        self.append((line + "\n").encode("utf-8", errors="replace"))

    @property
    def retained(self) -> OutputLimits:
        ends_mid_line = bool(self._prefix) and not self._prefix.endswith(b"\n")
        return OutputLimits(lines=self._kept_newlines + int(ends_mid_line), bytes=len(self._prefix))

    def render(
        self, *, retry_hint: str = "可使用 read_file 指定行号范围继续读取", limits: OutputLimits | None = None,
    ) -> ToolOutput:
        prefix = self._prefix if limits is None else _bounded_prefix(self._prefix, limits)
        truncated = self.truncated or len(prefix) < len(self._prefix)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        content = decoder.decode(prefix, final=not truncated)
        if truncated:
            total_lines = self._total_newlines + int(self._last_byte not in (b"", b"\n"))
            note = f"[输出已截断，共 {total_lines} 行，{retry_hint}]"
            content = content.rstrip("\n") + "\n" + note if content else note
        return ToolOutput(content=content, truncated=truncated, source_limits=limits or self.limits)


def truncate_tool_output(output: ToolOutput, limits: OutputLimits) -> ToolOutput:
    source = output.source_limits
    if source is not None and source.lines <= limits.lines and source.bytes <= limits.bytes:
        return output
    buffer = OutputBuffer(limits)
    buffer.append(output.content.encode("utf-8", errors="replace"))
    if not buffer.truncated:
        return output
    return replace(buffer.render(), is_error=output.is_error)
