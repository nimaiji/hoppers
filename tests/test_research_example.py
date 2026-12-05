"""Runs examples/research_report.py end to end with a scripted model (no network)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Sequence

import pytest

import hoppers as hop
from hoppers.core.message import Message, Prompt, ToolCall
from hoppers.llm import ChatModel, Reply

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "research_report.py"


def load_example():
    spec = importlib.util.spec_from_file_location("research_report", EXAMPLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reply(text: str = "", calls: Sequence[ToolCall] = ()) -> Reply:
    return Reply(message=Message(author="agent", content=text, tool_calls=list(calls)))


class RoutingModel(ChatModel):
    """Answers by role (read from the system text) and by how many tool results are in the prompt."""

    provider = "fake"

    def __init__(self) -> None:
        super().__init__("fake")

    async def complete(self, prompt: Any, tools: Sequence[Any] = ()) -> Reply:
        p = Prompt.of(prompt)
        system = str(p.system)
        msgs = p.messages
        n = sum(1 for m in msgs if m.author == "tool")
        first = next(m.content for m in msgs if m.author == "user")
        if "You plan research" in system:
            return reply(json.dumps(["What is A?", "What is B?"]))
        if "web researcher" in system:
            num = "1" if "number is 1" in system else "2"
            if n == 0:
                return reply(calls=[ToolCall(name="kv_set", id="c1", args={
                    "key": f"notes/{num}", "value": f"- fact about {first} (https://ex.test/{num})"})])
            return reply(f"Saved notes {num}.")
        # writer
        if n == 0:
            return reply(calls=[ToolCall(name="kv_list", id="w1", args={"prefix": "notes/"})])
        if n == 1:
            return reply(calls=[ToolCall(name="write_file", id="w2", args={
                "path": "report.md", "content": "# Report\n\n## A\n- fact\n\n## B\n- fact\n"})])
        if n == 2:
            return reply(calls=[ToolCall(name="markdown_to_pdf", id="w3", args={
                "source": "report.md", "output": "report.pdf"})])
        return reply("Wrote report.md and report.pdf.")


def test_parse_subtopics():
    ex = load_example()
    assert ex.parse_subtopics('Sure: ["a b c", "d e f"]', 5) == ["a b c", "d e f"]
    assert ex.parse_subtopics("1. First thing\n- Second thing\n", 5) == ["First thing", "Second thing"]
    assert ex.parse_subtopics('["x1 y", "x2 y", "x3 y"]', 2) == ["x1 y", "x2 y"]


async def test_pipeline_makes_notes_report_and_pdf(tmp_path):
    ex = load_example()
    logs: list[str] = []
    out = await ex.research(RoutingModel(), "demo topic", tmp_path, questions=2, log=logs.append)
    assert out == tmp_path / "report.pdf" and out.read_bytes().startswith(b"%PDF")
    notes = json.loads((tmp_path / "notes.json").read_text())
    assert set(notes) == {"notes/1", "notes/2"}
    assert "What is A?" in notes["notes/1"] and "What is B?" in notes["notes/2"]
    assert (tmp_path / "report.md").read_text().startswith("# Report")
    assert any("in parallel" in line for line in logs)


async def test_missing_report_is_an_error(tmp_path):
    ex = load_example()

    class Lazy(RoutingModel):
        async def complete(self, prompt, tools=()):
            if "You write the final report" in str(Prompt.of(prompt).system):
                return reply("done")  # never writes anything
            return await super().complete(prompt, tools)

    with pytest.raises(RuntimeError, match="report.md"):
        await ex.research(Lazy(), "t", tmp_path, questions=2, log=lambda s: None)
