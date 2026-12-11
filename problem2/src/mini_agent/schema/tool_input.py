import json
from typing import Any


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("JSON object contains duplicate fields.")
    return fields


def decode_tool_input(raw: str) -> dict[str, Any]:
    data = json.loads(raw, object_pairs_hook=_unique_fields)
    if not isinstance(data, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    # Reject nonfinite numbers and unpaired surrogates before logging or replaying them.
    json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return data
