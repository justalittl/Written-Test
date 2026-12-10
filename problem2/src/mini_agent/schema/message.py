from datetime import datetime, timezone
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


class TextBlock(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ToolUseBlock(BaseModel):
    type: Literal["tool_use"] = "tool_use"
    call_id: str
    name: str
    raw_arguments: str
    parsed_args: dict[str, Any] | None = None
    source: Literal["native", "text_fallback"] = "native"


class ToolResultBlock(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    call_id: str
    name: str
    content: str
    is_error: bool = False
    status: Literal["ok", "error", "rejected", "cancelled"] = "ok"
    truncated: bool = False
    compacted: bool = False


ContentBlock = Annotated[TextBlock | ToolUseBlock | ToolResultBlock, Field(discriminator="type")]


class TokenUsage(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


class Message(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    role: Literal["system", "user", "assistant"]
    blocks: list[ContentBlock] = Field(min_length=1)
    status: Literal["complete", "interrupted", "truncated"] = "complete"
    finish_reason: str | None = None
    usage: TokenUsage | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def validate_block_roles(self) -> "Message":
        if self.role != "assistant" and self.tool_calls:
            raise ValueError("Tool calls must be in an assistant message.")
        if self.tool_results and (
            self.role != "user" or len(self.tool_results) != len(self.blocks)
        ):
            raise ValueError("Tool results must be grouped in a dedicated user message.")
        return self

    @property
    def text(self) -> str:
        return "".join(block.text for block in self.blocks if isinstance(block, TextBlock))

    @property
    def tool_calls(self) -> list[ToolUseBlock]:
        return [block for block in self.blocks if isinstance(block, ToolUseBlock)]

    @property
    def tool_results(self) -> list[ToolResultBlock]:
        return [block for block in self.blocks if isinstance(block, ToolResultBlock)]


# A text message, or an assistant tool-call message with its complete results message.
AtomicUnit = tuple[Message] | tuple[Message, Message]
