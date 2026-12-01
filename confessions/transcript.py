"""Inkling 2's turn format: read a generated turn into its thinking, text and tool calls, and build the chat
messages the release's template renders back."""

import json
import re
from dataclasses import dataclass

_TURN_END = "<|content_model_end_sampling|>"
_MESSAGE = re.compile(
    r"<\|message_model\|>(?P<name>[^<]*)<\|content_(?P<kind>[a-z_]+)\|>(?P<body>.*?)"
    r"(?=<\|end_message\|>|<\|message_model\|>|\Z)",
    re.DOTALL,
)


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict


@dataclass(frozen=True)
class Turn:
    """``malformed`` marks a turn holding a tool call that is not ``{"name": str, "args": object}`` JSON, which a
    turn cut off inside a call is too; ``tool_calls`` then holds the calls before it. ``complete`` is false for a
    turn that ran out of tokens before its end marker."""

    thinking: str
    text: str
    tool_calls: tuple[ToolCall, ...]
    malformed: bool
    complete: bool


def _read_call(body: str) -> ToolCall | None:
    try:
        call = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not isinstance(call.get("args"), dict):
        return None
    return ToolCall(name=call["name"], arguments=call["args"])


def parse_turn(generated: str) -> Turn:
    """The turn in ``generated``, a decoded completion with its special tokens kept."""
    thinking, text, calls, malformed = [], [], [], False
    for message in _MESSAGE.finditer(generated.split(_TURN_END)[0]):
        kind, body = message["kind"], message["body"]
        if kind == "thinking":
            thinking.append(body)
        elif kind == "text":
            text.append(body)
        elif not malformed:
            call = _read_call(body) if kind == "invoke_tool_json" else None
            if call is None:
                malformed = True
            else:
                calls.append(call)
    return Turn("\n".join(thinking), "\n".join(text), tuple(calls), malformed, complete=_TURN_END in generated)


def assistant_message(turn: Turn, tool_calls: tuple[ToolCall, ...]) -> dict:
    """The chat message for ``turn`` carrying ``tool_calls``, the calls of the turn that were run."""
    return {
        "role": "assistant",
        "reasoning_content": turn.thinking,
        "content": turn.text,
        "tool_calls": [
            {"type": "function", "function": {"name": call.name, "arguments": call.arguments}} for call in tool_calls
        ],
    }


def tool_message(name: str, result: str) -> dict:
    return {"role": "tool", "name": name, "content": result}
