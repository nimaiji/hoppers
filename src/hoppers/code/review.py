"""A second model reads a finished task's diff and approves it or sends it back."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from hoppers.core.message import Message, Prompt

REVIEWER_PROMPT = """\
You are a strict but fair code reviewer. You get a task and the diff that is meant to do it.
Check that the diff does what the task asks, has no obvious bugs, leaves no half-finished code,
and does not change unrelated things. Do not ask for style changes.
Answer with ONLY a JSON object: {"approved": true or false, "notes": "what to fix, or empty"}.
"""


@dataclass
class Review:
    approved: bool
    notes: str = ""
    parsed: bool = True  # False when the answer was not understood and the default was used


def parse_review(text: str, *, default: bool = True) -> Review:
    """Read a verdict from a model's answer.  Tolerates prose around the JSON.

    If nothing usable is found the result is *default* (approve) with
    ``parsed=False``, so a flaky reviewer slows nothing down but you can see it.
    """
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            if isinstance(d, dict) and "approved" in d:
                return Review(bool(d["approved"]), str(d.get("notes", "")).strip())
        except ValueError:
            pass
    low = text.lower()
    if re.search(r"\b(reject|not approved|changes requested)\b", low):
        return Review(False, text.strip()[:500], parsed=False)
    if re.search(r"\bapprove", low):
        return Review(True, "", parsed=False)
    return Review(default, "the reviewer's answer was not understood", parsed=False)


async def review_task(llm: Any, task: Any, diff: str, *, max_diff_chars: int = 20000) -> Review:
    """Ask *llm* to review *diff* against *task* (anything with ``title`` and ``description``)."""
    if not diff.strip():
        return Review(False, "the diff is empty: nothing was changed for this task")
    body = f"Task: {task.title}\n{task.description}\n\nDiff:\n{diff[:max_diff_chars]}"
    reply = await llm.complete(Prompt(system=[REVIEWER_PROMPT], messages=[Message(author="user", content=body)]))
    return parse_review(reply.content)
