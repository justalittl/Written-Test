import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from mini_agent.tools.base import ToolError


IGNORED_NAMES = frozenset({".git", "node_modules", "__pycache__", ".venv", ".pytest_cache"})
_READ_FLAGS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
_BINARY = getattr(os, "O_BINARY", 0)


class WorkspaceSandbox:
    def __init__(self, root: Path) -> None:
        self._launch_path = root.absolute()
        try:
            self.root = self._launch_path.resolve(strict=True)
            if not self.root.is_dir():
                raise ToolError("The workspace must be an existing directory.")
        except (OSError, RuntimeError, ValueError) as error:
            raise ToolError("The workspace must be an accessible directory.") from error

    def resolve_path(self, user_path: str | Path) -> Path:
        path = Path(user_path)
        if path.is_absolute():
            for root in (self.root, self._launch_path):
                if path.is_relative_to(root):
                    path = path.relative_to(root)
                    break
            else:
                raise ToolError(f"Path is outside the workspace: {user_path}")
        elif path.anchor:
            raise ToolError(f"Path must be relative to the workspace or fully qualified: {user_path}")

        current = self.root
        try:
            for part in path.parts:
                current = (current / part).resolve()
                if not current.is_relative_to(self.root):
                    raise ToolError(f"Path is outside the workspace: {user_path}")
        except (OSError, RuntimeError, ValueError) as error:
            raise ToolError(f"Cannot resolve workspace path: {user_path}") from error
        return current

    @contextmanager
    def directory(self, path: Path, *, create: bool = False) -> Iterator[int | None]:
        """Open a resolved directory by its workspace-relative path where supported."""
        if not path.is_relative_to(self.root):
            raise ToolError(f"Path is outside the workspace: {path}")
        parts = path.relative_to(self.root).parts
        if ".." in parts:
            raise ToolError(f"Directory must be a resolved workspace path: {path}")
        if os.open not in os.supports_dir_fd:
            if self.resolve_path(path) != path:
                raise ToolError("The workspace directory changed before it could be opened.")
            if create:
                path.mkdir(parents=True, exist_ok=True)
            yield None
            return

        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(self.root, flags)
        try:
            for part in parts:
                if create:
                    try:
                        os.mkdir(part, dir_fd=fd)
                    except FileExistsError:
                        pass
                child = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = child
            yield fd
        finally:
            os.close(fd)

    @contextmanager
    def open_file(self, path: Path) -> Iterator[BinaryIO]:
        with self.directory(path.parent) as parent_fd:
            with open_regular_file(path, parent_fd) as file:
                yield file

    def entries(self, base: Path, *, recursive: bool) -> Iterator[tuple[Path, bool]]:
        pending = [base]
        while pending:
            directory = pending.pop()
            with self.directory(directory) as fd:
                with os.scandir(fd if fd is not None and os.scandir in os.supports_fd else directory) as items:
                    children = sorted(
                        (entry.name, entry.is_dir(follow_symlinks=False))
                        for entry in items if entry.name not in IGNORED_NAMES and not entry.is_symlink()
                    )
            if recursive:
                pending.extend(directory / name for name, is_dir in reversed(children) if is_dir)
            for name, is_dir in children:
                yield directory / name, is_dir


def open_regular_file(path: Path, parent_fd: int | None) -> BinaryIO:
    target = path.name if parent_fd is not None else path
    if parent_fd is None and path.is_symlink():
        raise ToolError(f"The file changed before it could be opened: {path.name}")
    fd = os.open(target, _READ_FLAGS | _BINARY, dir_fd=parent_fd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ToolError(f"Expected a regular file: {path.name}")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
