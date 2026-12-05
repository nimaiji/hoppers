"""Stop an agent that keeps making the same tool call."""

from __future__ import annotations

import json
import threading
from typing import Any, Sequence

from hoppers.tools import Tool


def guard_loops(tools: Sequence[Tool], *, max_repeats: int = 3) -> list[Tool]:
    """Wrap *tools* so the same call made *max_repeats* times in a row is refused.

    Small models sometimes repeat one failing call forever.  The refusal tells the model to
    change approach, which usually breaks the loop; a different call resets the count.  State
    is per returned list, so build one list per agent or session.
    """
    last: list[Any] = [None, 0]
    lock = threading.Lock()
    wrapped = []
    for t in tools:
        wrapped.append(_wrap(t, last, lock, max_repeats))
    return wrapped


def _wrap(t: Tool, last: list[Any], lock: threading.Lock, limit: int) -> Tool:
    async def run(**kwargs: Any) -> Any:
        key = (t.name, json.dumps(kwargs, sort_keys=True, default=str))
        with lock:
            if last[0] == key:
                last[1] += 1
            else:
                last[0], last[1] = key, 1
            n = last[1]
        if n >= limit:
            raise RuntimeError(f"you have made this exact {t.name} call {n} times in a row without progress. Try something different: read the code again, change the arguments, or call board_block if you are stuck.")
        return await t.run(kwargs)

    return Tool(run, name=t.name, description=t.description, parameters=t.parameters)
