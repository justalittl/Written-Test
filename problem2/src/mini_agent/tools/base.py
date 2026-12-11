from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict

ArgsT = TypeVar("ArgsT", bound=BaseModel)


class ToolSpec(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]


class ToolError(Exception):
    """An expected tool failure that can be reported to the model."""


class ToolArguments(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


@dataclass(frozen=True)
class OutputLimits:
    lines: int = 200
    bytes: int = 12 * 1024


@dataclass(frozen=True)
class ToolOutput:
    content: str
    is_error: bool = False
    truncated: bool = False
    source_limits: OutputLimits | None = None


@dataclass(frozen=True)
class PreparedAction:
    preview: str
    execute: Callable[[], Awaitable[str | ToolOutput]]
    interruptible: bool = False


class BaseTool(ABC, Generic[ArgsT]):
    name: str
    description: str
    args_model: type[ArgsT]

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_schema=self.args_model.model_json_schema(),
        )

    @abstractmethod
    async def run(self, arguments: ArgsT) -> str | ToolOutput:
        """Execute with validated arguments and return content for the model."""


class ConfirmedTool(BaseTool[ArgsT]):
    @abstractmethod
    async def prepare(self, arguments: ArgsT) -> PreparedAction:
        """Describe an action without changing the workspace or launching a command."""

    async def run(self, arguments: ArgsT) -> str | ToolOutput:
        action = await self.prepare(arguments)
        return await action.execute()


class ToolRegistry:
    def __init__(self, tools: Iterable[BaseTool[Any]] = ()) -> None:
        self._tools: dict[str, BaseTool[Any]] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: BaseTool[Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool[Any] | None:
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        return [tool.spec() for tool in self._tools.values()]
