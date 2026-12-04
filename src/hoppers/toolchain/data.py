"""CSV and JSON tools. Standard library only."""

from __future__ import annotations

import asyncio
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any

from hoppers.toolchain._common import Sandbox, truncate
from hoppers.tools import Tool

_COND = re.compile(r"^\s*(.+?)\s*(==|!=|>=|<=|>|<|~)\s*(.*?)\s*$")


def _num(x: str) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _match(row: dict[str, str], cond: str) -> bool:
    m = _COND.match(cond)
    if not m:
        raise ValueError(f"cannot read filter {cond!r}; use 'column op value' with ==, !=, >, >=, <, <=, ~")
    col, op, val = m.groups()
    if col not in row:
        raise ValueError(f"no column {col!r}; columns are {list(row)}")
    cell = row[col]
    if op == "~":
        return val.lower() in cell.lower()
    a, b = _num(cell), _num(val)
    left, right = (a, b) if a is not None and b is not None else (cell, val)
    return {
        "==": left == right, "!=": left != right, ">": left > right,  # type: ignore[operator]
        ">=": left >= right, "<": left < right, "<=": left <= right,  # type: ignore[operator]
    }[op]


def _table(rows: list[dict[str, str]], cols: list[str]) -> str:
    return "\n".join([",".join(cols)] + [",".join(r.get(c, "") for c in cols) for r in rows])


class DataTools:
    """``read_csv``, ``csv_stats`` and ``json_query`` for files under a root."""

    def __init__(self, root: str | Path = ".", *, max_rows: int = 200, max_chars: int = 20_000) -> None:
        self.box = Sandbox(root)
        self.max_rows = max_rows
        self.max_chars = max_chars

    def _load(self, path: str) -> tuple[list[str], list[dict[str, str]]]:
        p = self.box.resolve(path)
        with p.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            return list(reader.fieldnames or []), list(reader)

    async def read_csv(
        self,
        path: str,
        columns: list[str] | None = None,
        where: list[str] | None = None,
        sort_by: str | None = None,
        descending: bool = False,
        limit: int = 20,
    ) -> str:
        """Read rows from a CSV file. `where` is a list of filters like 'age > 30' or 'city ~ par' (~ means contains); all must match."""

        def work() -> str:
            fields, rows = self._load(path)
            for cond in where or []:
                rows = [r for r in rows if _match(r, cond)]
            if sort_by:
                if sort_by not in fields:
                    raise ValueError(f"no column {sort_by!r}; columns are {fields}")
                rows.sort(
                    key=lambda r: (_num(r[sort_by]) is None, _num(r[sort_by]) or 0, r[sort_by]),
                    reverse=descending,
                )
            cols = columns or fields
            bad = [c for c in cols if c not in fields]
            if bad:
                raise ValueError(f"unknown columns {bad}; columns are {fields}")
            n = min(limit, self.max_rows)
            out = _table(rows[:n], cols)
            return truncate(f"{out}\n[{len(rows)} matching rows, showing {min(n, len(rows))}]", self.max_chars)

        return await asyncio.to_thread(work)

    async def csv_stats(self, path: str, column: str | None = None) -> str:
        """Summarise a CSV: row count and column names, or min/max/mean/median for one numeric column."""

        def work() -> str:
            fields, rows = self._load(path)
            if column is None:
                return f"{len(rows)} rows\ncolumns: {', '.join(fields)}"
            if column not in fields:
                raise ValueError(f"no column {column!r}; columns are {fields}")
            nums = [n for r in rows if (n := _num(r[column])) is not None]
            if not nums:
                vals: dict[str, int] = {}
                for r in rows:
                    vals[r[column]] = vals.get(r[column], 0) + 1
                top = sorted(vals.items(), key=lambda kv: -kv[1])[:10]
                return f"{len(rows)} rows, {len(vals)} distinct values\ntop: " + ", ".join(f"{k} ({v})" for k, v in top)
            return (
                f"count={len(nums)} min={min(nums):g} max={max(nums):g} "
                f"mean={statistics.fmean(nums):.6g} median={statistics.median(nums):.6g} sum={sum(nums):.6g}"
            )

        return await asyncio.to_thread(work)

    async def json_query(self, path: str, query: str = "") -> str:
        """Read a JSON file and pick a part with a dotted path like 'users.0.name'. An empty query shows the top level structure."""

        def work() -> str:
            data: Any = json.loads(self.box.resolve(path).read_text(encoding="utf-8"))
            for part in [p for p in query.split(".") if p]:
                if isinstance(data, list):
                    data = data[int(part)]
                elif isinstance(data, dict):
                    if part not in data:
                        raise KeyError(f"no key {part!r}; keys are {list(data)[:30]}")
                    data = data[part]
                else:
                    raise ValueError(f"cannot step into a {type(data).__name__} with {part!r}")
            if not query and isinstance(data, dict):
                return "keys: " + ", ".join(data)[:2000]
            return truncate(json.dumps(data, indent=1, ensure_ascii=False), self.max_chars)

        return await asyncio.to_thread(work)

    def tools(self) -> list[Tool]:
        return [Tool(f, name=f.__name__) for f in (self.read_csv, self.csv_stats, self.json_query)]
