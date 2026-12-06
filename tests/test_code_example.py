"""Runs examples/code_project.py end to end with a scripted model (no network)."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Sequence

import hoppers as hop
from hoppers.core.message import Message, Prompt, ToolCall
from hoppers.llm import ChatModel, Reply

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "code_project.py"


def load_example():
    spec = importlib.util.spec_from_file_location("code_project", EXAMPLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reply(text: str = "", calls: Sequence[ToolCall] = ()) -> Reply:
    return Reply(message=Message(author="agent", content=text, tool_calls=list(calls)))


FILES = {
    1: ("calc.py", "def add(a, b):\n    return a + b\n"),
    2: ("test_calc.py", "from calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"),
}


class ScriptedDev(ChatModel):
    provider = "fake"

    def __init__(self, skip_report: bool = False, reject_first: bool = False, replan_reply: str = "[]") -> None:
        super().__init__("fake")
        self.skip_report = skip_report
        self.reject_first = reject_first
        self.reviews = 0
        self.replans = 0
        self.replan_reply = replan_reply

    async def complete(self, prompt: Any, tools: Sequence[Any] = ()) -> Reply:
        p = Prompt.of(prompt)
        if "You plan small software projects" in str(p.system):
            return reply('Here you go: [{"title": "Write calc.py", "description": "add()"}, {"title": "Write tests", "description": "test add"}]')
        if "You design small software projects" in str(p.system):
            return reply("calc.py: add(a, b) -> sum\ntest_calc.py: test_add")
        if "You replan" in str(p.system):
            self.replans += 1
            return reply(self.replan_reply)
        if "code reviewer" in str(p.system):
            self.reviews += 1
            if self.reject_first and self.reviews == 1:
                return reply('{"approved": false, "notes": "add a docstring"}')
            return reply('{"approved": true, "notes": ""}')
        first = next(m.content for m in p.messages if m.author == "user")
        tid = int(re.search(r"Task id (\d+)", first).group(1))
        n = sum(1 for m in p.messages if m.author == "tool")
        name, body = FILES.get(tid, ("extra.py", "X = 1\n"))
        if n == 0:
            return reply(calls=[ToolCall(name="write_file", id="a", args={"path": name, "content": body})])
        if n == 1 and not self.skip_report:
            return reply(calls=[ToolCall(name="board_complete", id="b", args={"id": tid, "result": f"wrote {name}"})])
        return reply("finished")


def test_parse_tasks():
    ex = load_example()
    assert ex.parse_tasks('ok [{"title": "A one", "description": "d"}, "B two"]', 5) == [("A one", "d"), ("B two", "")]
    assert ex.parse_tasks("1. Write the parser\n2) Write the tests now\n", 5) == [("Write the parser", ""), ("Write the tests now", "")]
    assert len(ex.parse_tasks('["a","b","c"]', 2)) == 2


async def test_builds_project_from_board(tmp_path):
    ex = load_example()
    logs: list[str] = []
    out = await ex.build(ScriptedDev(), "a calculator", tmp_path, workers=1, log=logs.append)
    assert out == {"done": 2, "tasks": 2, "blocked": [], "unfinished": [], "tests_passed": True, "tokens": None}
    assert (tmp_path / "calc.py").exists() and (tmp_path / "test_calc.py").exists()
    assert (tmp_path / ".git").exists() and (tmp_path / "board.db").exists()
    assert any("planned 2 tasks" in line for line in logs)


async def test_two_workers_split_the_board(tmp_path):
    ex = load_example()
    out = await ex.build(ScriptedDev(), "a calculator", tmp_path, workers=2, log=lambda s: None)
    assert out["done"] == 2 and out["tests_passed"]


async def test_task_is_blocked_when_model_never_reports(tmp_path):
    ex = load_example()
    out = await ex.build(ScriptedDev(skip_report=True), "a calculator", tmp_path, log=lambda s: None)
    assert out["done"] == 0
    assert {"Write calc.py", "Write tests", "Fix: Write calc.py", "Fix: Write tests"} == set(out["blocked"])  # retried, then a fix task each


async def test_isolated_checked_reviewed_build(tmp_path):
    ex = load_example()
    logs: list[str] = []
    out = await ex.build(ScriptedDev(), "a calculator", tmp_path, isolate=True, review=True, check='python3 -c "import calc"', log=logs.append)
    assert out == {"done": 2, "tasks": 2, "blocked": [], "unfinished": [], "tests_passed": True, "tokens": None}
    assert (tmp_path / "calc.py").exists() and (tmp_path / "test_calc.py").exists()  # merged into main
    import subprocess
    merges = subprocess.run(["git", "log", "--merges", "--oneline"], cwd=tmp_path, capture_output=True, text=True).stdout.splitlines()
    assert len(merges) == 2  # one merge commit per task
    assert sum("approved" in line for line in logs) == 2


async def test_review_sends_task_back_once(tmp_path):
    ex = load_example()
    model = ScriptedDev(reject_first=True)
    logs: list[str] = []
    out = await ex.build(model, "a calculator", tmp_path, isolate=True, review=True, log=logs.append)
    assert out["done"] == 2 and out["tests_passed"]
    assert any("sent back" in line and "docstring" in line for line in logs)
    assert model.reviews == 3  # task 1 twice, task 2 once


async def test_failing_check_blocks_task_and_adds_fix_task(tmp_path):
    ex = load_example()
    logs: list[str] = []
    out = await ex.build(ScriptedDev(), "a calculator", tmp_path, check='python3 -c "raise SystemExit(1)"', log=logs.append)
    assert out["done"] == 0
    assert any(t.startswith("Fix:") for t in out["blocked"]) and any("added" in line and "Fix:" in line for line in logs)


async def test_replan_adds_tasks_when_blocked(tmp_path):
    ex = load_example()
    model = ScriptedDev(skip_report=True, replan_reply='[{"title": "Another route", "description": "try again"}]')
    logs: list[str] = []
    out = await ex.build(model, "a calculator", tmp_path, replans=1, log=logs.append)
    assert model.replans == 1 and any("replanned" in line for line in logs)
    assert "Another route" in out["blocked"]
    out = await ex.build(ScriptedDev(skip_report=True), "a calculator", tmp_path / "none", replans=0, log=lambda s: None)
    assert not any("Another" in t for t in out["blocked"])


async def test_report_and_contracts_are_written(tmp_path):
    ex = load_example()
    await ex.build(ScriptedDev(), "a calculator", tmp_path, log=lambda s: None)
    assert "# Task report" in (tmp_path / "REPORT.md").read_text() and "2 done" in (tmp_path / "REPORT.md").read_text()
    assert "calc.py: add(a, b)" in (tmp_path / "CONTRACTS.md").read_text()


async def test_time_limit_then_resume(tmp_path):
    ex = load_example()
    first = await ex.build(ScriptedDev(), "a calculator", tmp_path, max_minutes=1e-9, log=lambda s: None)
    assert first["done"] == 0 and len(first["unfinished"]) == 2
    logs: list[str] = []
    second = await ex.build(ScriptedDev(), "a calculator", tmp_path, resume=True, log=logs.append)
    assert second["done"] == 2 and second["tests_passed"] and any("resuming" in line for line in logs)


async def test_resume_puts_back_tasks_a_crashed_run_held(tmp_path):
    ex = load_example()
    from hoppers.code import TaskBoard
    await ex.build(ScriptedDev(), "a calculator", tmp_path, max_minutes=1e-9, log=lambda s: None)
    b = TaskBoard(tmp_path / "board.db")
    b.claim("ghost")  # a worker that died while holding a task
    b.close()
    out = await ex.build(ScriptedDev(), "a calculator", tmp_path, resume=True, log=lambda s: None)
    assert out["done"] == 2


async def test_token_budget_stops_the_run_and_resume_finishes(tmp_path):
    from hoppers.llm import Usage

    ex = load_example()

    class Metered(ScriptedDev):
        async def complete(self, prompt, tools=()):
            r = await super().complete(prompt, tools)
            return Reply(message=r.message, usage=Usage(prompt_tokens=100, output_tokens=20))

    logs: list[str] = []
    first = await ex.build(Metered(), "a calculator", tmp_path, max_tokens=500, log=logs.append)
    assert first["tokens"] >= 500 and first["unfinished"] and any("stopping" in line for line in logs)
    second = await ex.build(Metered(), "a calculator", tmp_path, resume=True, log=lambda s: None)
    assert second["tests_passed"] and not second["unfinished"]
