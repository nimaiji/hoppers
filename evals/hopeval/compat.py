"""The only module that touches Hoppers API shapes that may drift between versions.

If a version under test changes how replies, usage or turn records are built or
read, adapt it here, not in the mock or the scenarios.  ``preflight`` is run by
every worker so an incompatible version fails loudly instead of producing
garbage numbers.
"""

from __future__ import annotations

from typing import Any

import hoppers as hop
from hoppers.core.message import Message, ToolCall


def make_reply(content: str, tool_calls: list[dict], usage: dict) -> Any:
    calls = [
        ToolCall(name=c["name"], args=dict(c["args"]), id=c["id"]) for c in tool_calls
    ]
    return hop.Reply(
        message=Message(author="agent", content=content, tool_calls=calls),
        usage=hop.Usage(
            prompt_tokens=usage.get("prompt_tokens"),
            cached_tokens=usage.get("cached_tokens"),
            output_tokens=usage.get("output_tokens"),
        ),
    )


def make_chunk(text: str = "", reply: Any = None) -> Any:
    return hop.Chunk(text=text, reply=reply)


def chat_model_base() -> type:
    return hop.ChatModel


def prompt_parts(prompt: Any) -> tuple[list[str], list[Any]]:
    """Return ``(system_sections, messages)`` of a prompt handed to a model."""
    p = hop.Prompt.of(prompt)
    return list(p.system), list(p.messages)


def turn_steps(record: Any) -> list[Any]:
    return list(getattr(record, "llm_steps", []) or [])


def tool_runs(record: Any) -> list[Any]:
    return list(getattr(record, "tool_runs", []) or [])


def preflight() -> dict[str, str]:
    """Raise if the imported Hoppers lacks what the suite needs."""
    missing = [
        n
        for n in ("App", "Agent", "ChatModel", "Reply", "Usage", "Chunk", "Prompt", "tool")
        if not hasattr(hop, n)
    ]
    if missing:
        raise RuntimeError(
            f"hoppers version incompatible with hopeval: missing {missing}. "
            "Update hopeval/compat.py."
        )
    return {"hoppers_file": getattr(hop, "__file__", "?")}
