from typing import Annotated, Literal

from pydantic import BaseModel, Field

from mini_agent.schema.message import TokenUsage, ToolUseBlock


class TextDelta(BaseModel):
    type: Literal["text_delta"] = "text_delta"
    text: str
    index: int | None = Field(default=None, ge=0)


class ToolCallDelta(BaseModel):
    type: Literal["tool_call_delta"] = "tool_call_delta"
    index: int = Field(ge=0)
    arguments_delta: str = ""
    call_id: str | None = None
    name: str | None = None


class ToolCallReady(BaseModel):
    """The complete call, which takes precedence over deltas at its index."""

    type: Literal["tool_call_ready"] = "tool_call_ready"
    index: int = Field(ge=0)
    call: ToolUseBlock


class MessageDone(BaseModel):
    type: Literal["message_done"] = "message_done"
    finish_reason: str | None = None
    usage: TokenUsage | None = None


StreamEvent = Annotated[
    TextDelta | ToolCallDelta | ToolCallReady | MessageDone, Field(discriminator="type")
]
