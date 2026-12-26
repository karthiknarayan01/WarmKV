"""Find out which tool the model just asked for."""

import re

# Llama writes a tool call as JSON. For example {"name": "search", "parameters": {...}}
TOOL_CALL = re.compile(r'"name"\s*:\s*"([^"]+)"')


def find_tool_name(reply: str) -> str | None:
    match = TOOL_CALL.search(reply)
    return match.group(1) if match else None
