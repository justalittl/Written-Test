import asyncio
import io
import os
import re
import stat
from collections.abc import Callable
from dataclasses import dataclass
from difflib import unified_diff
from fnmatch import fnmatch
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from pydantic import Field, model_validator

from mini_agent.tools.base import BaseTool, ConfirmedTool, PreparedAction, ToolArguments, ToolError, ToolOutput
from mini_agent.tools.output import OutputBuffer, OutputLimits
from mini_agent.tools.sandbox import WorkspaceSandbox, open_regular_file

PathArgument = Annotated[str, Field(min_length=1, description="Path relative to the workspace root.")]


class ListFilesArguments(ToolArguments):
    path: PathArgument = "."
    glob: str | None = Field(default=None, min_length=1, description="Relative glob such as **/*.py.")


class ReadFileArguments(ToolArguments):
    path: PathArgument
    start_line: int = Field(default=1, ge=1, description="First line to return, inclusive and one-based.")
    end_line: int | None = Field(default=None, ge=1, description="Last line to return, inclusive.")

    @model_validator(mode="after")
    def validate_range(self) -> "ReadFileArguments":
        if self.end_line is not None and self.end_line < self.start_line:
            raise ValueError("end_line must be at least start_line.")
        return self


class WriteFileArguments(ToolArguments):
    path: PathArgument
    content: str = Field(description="Complete UTF-8 text to write to the file.")


class EditFileArguments(ToolArguments):
    path: PathArgument
    old_string: str = Field(min_length=1, description="Exact text that must occur once in the file.")
    new_string: str = Field(description="Replacement text, which can be empty.")


class GrepArguments(ToolArguments):
    pattern: str = Field(description="Python regular expression to search for in each line.")
    path: PathArgument = "."


def _matches_glob(parts: tuple[str, ...], pattern: tuple[str, ...]) -> bool:
    if not pattern:
        return not parts
    if pattern[0] == "**":
        return any(_matches_glob(parts[offset:], pattern[1:]) for offset in range(len(parts) + 1))
    return bool(parts) and fnmatch(parts[0], pattern[0]) and _matches_glob(parts[1:], pattern[1:])


class ListFilesTool(BaseTool[ListFilesArguments]):
    name = "list_files"
    description = "List entries in a workspace directory, optionally matching a relative glob."
    args_model = ListFilesArguments

    def __init__(self, sandbox: WorkspaceSandbox, limits: OutputLimits = OutputLimits()) -> None:
        self.sandbox = sandbox
        self.limits = limits

    async def run(self, arguments: ListFilesArguments) -> ToolOutput:
        return await asyncio.to_thread(self._list, arguments)

    def _list(self, arguments: ListFilesArguments) -> ToolOutput:
        directory = self.sandbox.resolve_path(arguments.path)
        if not directory.is_dir():
            raise ToolError(f"Expected a directory: {arguments.path}")
        glob = Path(arguments.glob) if arguments.glob else None
        if glob is not None and (glob.anchor or ".." in glob.parts or not glob.parts):
            raise ToolError("The glob must be relative to the requested directory.")
        pattern = glob.parts if glob is not None else ()
        recursive = len(pattern) > 1 or pattern == ("**",)
        output = OutputBuffer(self.limits)
        for path, is_dir in self.sandbox.entries(directory, recursive=recursive):
            if not pattern or _matches_glob(path.relative_to(directory).parts, pattern):
                suffix = "/" if is_dir else ""
                output.append_line(path.relative_to(self.sandbox.root).as_posix() + suffix)
        return output.render(retry_hint="可缩小 list_files 的目录或 glob 范围")


class ReadFileTool(BaseTool[ReadFileArguments]):
    name = "read_file"
    description = "Read UTF-8 workspace text with line numbers, optionally within an inclusive line range."
    args_model = ReadFileArguments

    def __init__(self, sandbox: WorkspaceSandbox, limits: OutputLimits = OutputLimits()) -> None:
        self.sandbox = sandbox
        self.limits = limits

    async def run(self, arguments: ReadFileArguments) -> ToolOutput:
        return await asyncio.to_thread(self._read, arguments)

    def _read(self, arguments: ReadFileArguments) -> ToolOutput:
        path = self.sandbox.resolve_path(arguments.path)
        output = OutputBuffer(self.limits)
        with self.sandbox.open_file(path) as file, io.TextIOWrapper(file, encoding="utf-8") as lines:
            for number, line in enumerate(lines, start=1):
                if number >= arguments.start_line:
                    text = line.removesuffix("\n")
                    output.append_line(f"{number}: {text}")
                if number == arguments.end_line:
                    break
        return output.render()


class GrepTool(BaseTool[GrepArguments]):
    name = "grep"
    description = "Search workspace text for a regular expression and return matching paths and line numbers."
    args_model = GrepArguments

    def __init__(self, sandbox: WorkspaceSandbox, limits: OutputLimits = OutputLimits()) -> None:
        self.sandbox = sandbox
        self.limits = limits

    async def run(self, arguments: GrepArguments) -> ToolOutput:
        return await asyncio.to_thread(self._grep, arguments)

    def _grep(self, arguments: GrepArguments) -> ToolOutput:
        try:
            regex = re.compile(arguments.pattern)
        except re.error as error:
            raise ToolError(f"Invalid regular expression: {error}") from None

        base = self.sandbox.resolve_path(arguments.path)
        if base.is_dir():
            files = (path for path, is_dir in self.sandbox.entries(base, recursive=True) if not is_dir)
        elif base.is_file():
            files = iter((base,))
        else:
            raise ToolError(f"Expected a file or directory: {arguments.path}")
        output = OutputBuffer(self.limits)
        for path in files:
            label = path.relative_to(self.sandbox.root).as_posix()
            try:
                with self.sandbox.open_file(path) as file, io.TextIOWrapper(file, encoding="utf-8") as lines:
                    for number, line in enumerate(lines, start=1):
                        text = line.removesuffix("\n")
                        if "\x00" in text:
                            break
                        if regex.search(text):
                            output.append_line(f"{label}:{number}: {text}")
            except (OSError, UnicodeDecodeError, ToolError):
                if path == base:
                    raise
        return output.render()


@dataclass(frozen=True)
class _Snapshot:
    content: bytes
    mode: int
    revision: tuple[int, int, int]


def _snapshot(path: Path, fd: int | None) -> _Snapshot | None:
    try:
        with open_regular_file(path, fd) as file:
            info = os.fstat(file.fileno())
            return _Snapshot(file.read(), stat.S_IMODE(info.st_mode) & 0o777,
                             (info.st_dev, info.st_ino, info.st_mtime_ns))
    except FileNotFoundError:
        return None


def _diff(before: _Snapshot | None, after: str, label: str) -> str:
    old = ""
    note = ""
    if before is not None:
        try:
            old = before.content.decode("utf-8")
        except UnicodeDecodeError:
            note = f"Replace {len(before.content)} bytes of non-UTF-8 content.\n"
    lines = unified_diff(
        old.splitlines(keepends=True), after.splitlines(keepends=True),
        fromfile=f"a/{label}" if before is not None else "/dev/null", tofile=f"b/{label}",
    )
    return note + "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines)


def _replace(path: Path, fd: int | None, content: bytes, before: _Snapshot | None) -> None:
    temporary = f".mini-agent-{uuid4().hex}.tmp"
    temp_path = temporary if fd is not None else path.parent / temporary
    target = path.name if fd is not None else path
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    temp_fd = os.open(temp_path, flags, 0o600, dir_fd=fd)
    try:
        with os.fdopen(temp_fd, "wb") as file:
            file.write(content)
            if before is not None:
                if fd is not None:
                    os.fchmod(file.fileno(), before.mode)
                else:
                    os.chmod(temp_path, before.mode)
        if _snapshot(path, fd) != before:
            raise ToolError("The file changed after preview. Read it and try again.")
        os.replace(temp_path, target, src_dir_fd=fd, dst_dir_fd=fd)
    finally:
        try:
            os.unlink(temp_path, dir_fd=fd)
        except FileNotFoundError:
            pass


def _prepare_change(
    sandbox: WorkspaceSandbox, user_path: str, operation: str,
    update: Callable[[_Snapshot | None], str],
) -> PreparedAction:
    target = sandbox.resolve_path(user_path)
    if target == sandbox.root:
        raise ToolError("The workspace root is a directory.")
    try:
        with sandbox.directory(target.parent) as fd:
            before = _snapshot(target, fd)
    except FileNotFoundError:
        before = None
    after = update(before)
    content = after.encode("utf-8")
    label = target.relative_to(sandbox.root).as_posix()
    diff = _diff(before, after, label)
    preview = f"{operation} {target}\n{diff}" if diff else f"{operation} {target} (no text changes)"

    def apply() -> str:
        if sandbox.resolve_path(user_path) != target:
            raise ToolError("The target path changed after preview. Read it and try again.")
        with sandbox.directory(target.parent, create=before is None) as fd:
            if _snapshot(target, fd) != before:
                raise ToolError("The file changed after preview. Read it and try again.")
            _replace(target, fd, content, before)
        return f"{operation} {label} ({len(content)} bytes)."

    async def execute() -> str:
        return await asyncio.to_thread(apply)

    return PreparedAction(preview=preview, execute=execute)


class WriteFileTool(ConfirmedTool[WriteFileArguments]):
    name = "write_file"
    description = "Create or replace a workspace file with UTF-8 text, creating parent directories as needed."
    args_model = WriteFileArguments

    def __init__(self, sandbox: WorkspaceSandbox) -> None:
        self.sandbox = sandbox

    async def prepare(self, arguments: WriteFileArguments) -> PreparedAction:
        return await asyncio.to_thread(
            _prepare_change, self.sandbox, arguments.path, "Write", lambda _: arguments.content,
        )


class EditFileTool(ConfirmedTool[EditFileArguments]):
    name = "edit_file"
    description = "Replace one exact occurrence of text in a workspace file."
    args_model = EditFileArguments

    def __init__(self, sandbox: WorkspaceSandbox) -> None:
        self.sandbox = sandbox

    async def prepare(self, arguments: EditFileArguments) -> PreparedAction:
        def replace_text(before: _Snapshot | None) -> str:
            if before is None:
                raise ToolError(f"File does not exist: {arguments.path}")
            text = before.content.decode("utf-8")
            position = text.find(arguments.old_string)
            if position < 0:
                raise ToolError("old_string was not found in the file.")
            if text.find(arguments.old_string, position + 1) >= 0:
                raise ToolError("old_string matches multiple locations in the file.")
            return text.replace(arguments.old_string, arguments.new_string, 1)

        return await asyncio.to_thread(_prepare_change, self.sandbox, arguments.path, "Edit", replace_text)
