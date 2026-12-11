import json
import re
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from mini_agent.schema.message import Message, ToolUseBlock
from mini_agent.schema.tool_input import decode_tool_input
from mini_agent.tools.base import BaseTool, ToolError, ToolRegistry

_JSON_FENCE = re.compile(r"```json[ \t]*\r?\n(?P<body>.*?)\r?\n```", re.IGNORECASE | re.DOTALL)
_TOKEN_LIMIT_REASONS = {"length", "max_tokens"}


def normalize_text_tool_call(message: Message, registry: ToolRegistry) -> Message:
    """Accept a tool envelope only when it is the entire text response."""
    if message.tool_calls or message.status != "complete":
        return message
    text = message.text.strip()
    fence = _JSON_FENCE.fullmatch(text)
    candidate = fence["body"] if fence else text
    if not candidate.lstrip().startswith("{"):
        return message
    try:
        envelope = decode_tool_input(candidate)
    except (ValueError, RecursionError):
        return message

    keys = set(envelope)
    if keys not in ({"name", "arguments"}, {"name", "input"}):
        return message
    name = envelope["name"]
    arguments = envelope["arguments"] if "arguments" in envelope else envelope["input"]
    if not isinstance(name, str) or registry.get(name) is None or not isinstance(arguments, dict):
        return message
    call = ToolUseBlock(
        call_id=f"call_{uuid4().hex}", name=name,
        raw_arguments=json.dumps(arguments, ensure_ascii=False), source="text_fallback",
    )
    return message.model_copy(update={"blocks": [call]})


@dataclass(frozen=True)
class BoundToolCall:
    tool: BaseTool[Any]
    arguments: BaseModel


def _invalid_json(finish_reason: str | None, detail: str) -> ToolError:
    if finish_reason in _TOKEN_LIMIT_REASONS:
        return ToolError(
            f"Tool arguments were truncated at the model's token limit ({finish_reason}). "
            "Split the work into smaller tool calls or reduce the amount of content in one call. "
            "Retry with a complete JSON object."
        )
    return ToolError(f"Invalid JSON tool arguments. {detail} Retry with a complete JSON object.")


def validation_details(error: ValidationError) -> str:
    return "\n".join(
        f"{'.'.join(map(str, issue['loc'])) or 'arguments'}: {issue['msg']}"
        for issue in error.errors(include_input=False, include_context=False, include_url=False)
    )


def bind_tool_call(call: ToolUseBlock, registry: ToolRegistry, finish_reason: str | None) -> BoundToolCall:
    tool = registry.get(call.name)
    if tool is None:
        raise ToolError(f"Unknown tool: {call.name}. Choose a tool from the provided tool definitions.")
    try:
        decoded = decode_tool_input(call.raw_arguments)
    except json.JSONDecodeError as error:
        raise _invalid_json(finish_reason, f"{error.msg} at line {error.lineno}, column {error.colno}.") from None
    except (ValueError, RecursionError):
        raise _invalid_json(finish_reason, "Use one JSON object with unique fields and valid JSON values.") from None

    call.parsed_args = decoded
    try:
        model = tool.args_model.model_validate(decoded)
    except ValidationError as error:
        details = validation_details(error)
        raise ToolError(f"Invalid arguments for {call.name}. Follow the tool's parameter schema.\n{details}") from None
    call.parsed_args = model.model_dump(mode="json")
    return BoundToolCall(tool, model)
