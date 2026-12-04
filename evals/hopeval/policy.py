"""The scripted "model": a pure function of the conversation.

Messages are neutral dicts ``{"role": system|user|assistant|tool, "content": str,
"tool_calls": [{"id","name","args"}]}`` so the same policy serves the in-process
Hoppers mock and the HTTP server every framework talks to.

Protocol
--------
``LOOKUP key=K``  -> call tool ``lookup(key=K)`` (``tools_per_turn`` times, extra
                    calls use ``K.1``, ``K.2``...), then ``ANSWER key=K value=V1,V2``
                    (``ERR`` when a tool result starts with ``ERROR``).
``RECALL n=i``    -> ``RECALLED key=K``: key of the i-th LOOKUP earlier in the
                    conversation (tests that history is carried correctly).
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any

_LOOKUP = re.compile(r"LOOKUP key=(\S+)")
_RECALL = re.compile(r"RECALL n=(\d+)")


def value_for(key: str) -> str:
    return hashlib.sha1(key.encode()).hexdigest()[:8]


def rng_for(*parts: Any) -> random.Random:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def decide(
    messages: list[dict], tools_per_turn: int = 1
) -> tuple[str, list[dict], str, int]:
    """Return ``(content, tool_calls, key, step)``; step = assistant msgs so far."""
    step = sum(1 for m in messages if m["role"] == "assistant")
    lu = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    if lu < 0:
        return "NO_INPUT", [], "", step
    text = messages[lu]["content"]
    after = messages[lu + 1 :]
    rm = _RECALL.search(text)
    if rm:
        n = int(rm.group(1))
        keys = []
        for m in messages[:lu]:
            if m["role"] == "user":
                km = _LOOKUP.search(m["content"])
                if km:
                    keys.append(km.group(1))
        k = keys[n - 1] if 0 < n <= len(keys) else "MISSING"
        tag = re.search(r"tag=(\S+)", text)
        return f"RECALLED key={k}", [], (tag.group(1) if tag else k), step
    km = _LOOKUP.search(text)
    key = km.group(1) if km else "?"
    results = [x for x in after if x["role"] == "tool"]
    if not results:
        calls = [
            {
                "id": f"call_{key}_{j}",
                "name": "lookup",
                "args": {"key": key if j == 0 else f"{key}.{j}"},
            }
            for j in range(tools_per_turn)
        ]
        return "", calls, key, step
    vals = []
    for r in results:
        c = r["content"].strip()
        vals.append("ERR" if c.startswith("ERROR") else c.split("VALUE:", 1)[-1].strip())
    return f"ANSWER key={key} value={','.join(vals)}", [], key, step


def expected_answer(key: str, tools_per_turn: int, fail_keys: set[str]) -> str:
    vals = []
    for j in range(tools_per_turn):
        k = key if j == 0 else f"{key}.{j}"
        vals.append("ERR" if k in fail_keys else value_for(k))
    return f"ANSWER key={key} value={','.join(vals)}"
