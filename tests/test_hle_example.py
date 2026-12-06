"""Runs examples/hle_swarm.py with a scripted model and a fake dataset (no network)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import hoppers as hop
from hoppers.core.message import Message
from hoppers.llm import ChatModel, Reply, Usage

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "hle_swarm.py"
GOLD = "gold-1337"


import pytest


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)        # runs write hle-run.json and hle-decisions.jsonl to the cwd


def load_example():
    spec = importlib.util.spec_from_file_location("hle_swarm", EXAMPLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DS = [
    {"id": "img1", "question": "see the picture", "answer": "x", "answer_type": "exactMatch", "category": "Math", "image": "data:..."},
    {"id": "t1", "question": "What is 6 times 7?", "answer": GOLD, "answer_type": "exactMatch", "category": "Math", "image": ""},
    {"id": "t2", "question": "Pick one. A) 1 B) 2", "answer": "B", "answer_type": "multipleChoice", "category": "Math", "image": ""},
    {"id": "t3", "question": "A long exact-match problem " * 5, "answer": "7", "answer_type": "exactMatch", "category": "Physics",
     "image": "", "rationale": "x" * 500},
]


class Model(ChatModel):
    provider = "fake"

    def __init__(self):
        super().__init__("fake-model")
        self.prompts = []

    async def complete(self, prompt, tools=()):
        p = hop.Prompt.of(prompt)
        text = p.messages[-1].content
        self.prompts.append((p.system, text))
        if text.startswith("Plan the work"):
            out = json.dumps({"criteria": ["solvers agree", "checker finds no error"], "tasks": [
                {"id": "d", "role": "derive", "brief": "derive it", "needs": []},
                {"id": "b", "role": "backward", "brief": "work backwards", "needs": []},
                {"id": "r", "role": "recall", "brief": "recall known results", "needs": []},
                {"id": "c", "role": "checker", "brief": "check the leading answer", "needs": ["d", "b", "r"]}]})
        elif text.startswith("Review"):
            out = json.dumps({"coverage": {"1": "covered", "2": "covered"}, "actions": []})
        elif text.startswith("Write the final"):
            assert "one line: ANSWER" in text           # answer_format replaced the citation instruction
            out = "ANSWER: 42"
        elif text.startswith("Done when:"):
            out = '{"met": true, "missing": []}'
        elif text.startswith("Judge whether"):
            out = "extracted_final_answer: 42\ncorrect: yes"
        elif "VERDICT" in " ".join(p.system):
            out = "checked\nVERDICT: correct\nANSWER: 42"
        else:
            out = "so it is\nANSWER: 42\nCONFIDENCE: 90"
        return Reply(message=Message(author="agent", content=out), usage=Usage(prompt_tokens=10, output_tokens=10))


def test_text_only_questions_and_filters():
    ex = load_example()
    assert ex.load_question(ds=DS)["id"] == "t1"
    assert ex.load_question(ds=DS, index=1)["id"] == "t2"
    assert ex.load_question(ds=DS, answer_type="multipleChoice")["id"] == "t2"


def test_solves_one_question_and_never_shows_the_gold_answer(tmp_path, capsys):
    ex = load_example()
    llm = Model()
    out = tmp_path / "run.json"
    dec = tmp_path / "decisions.jsonl"
    rc = ex.main(["--provider", "openai", "--model", "m", "--max-tokens", "100000", "--out", str(out),
                  "--decisions", str(dec)], ds=DS, llm=llm, tools=[])
    assert rc == 0
    printed = capsys.readouterr()
    assert "graded: CORRECT" in printed.out and "swarm answer: 42" in printed.out
    run = json.loads(out.read_text())
    assert run["outcome"]["status"] == "done" and run["outcome"]["progress"]["score"] == 1.0
    roles = {t["role"] for t in run["outcome"]["tasks"]}
    assert roles == {"derive", "backward", "recall", "checker"}
    # the gold answer reached only the judge call
    leaked = [t for s, t in llm.prompts if GOLD in t or any(GOLD in x for x in s)]
    assert len(leaked) == 1 and leaked[0].startswith("Judge whether")
    rec = json.loads(dec.read_text().splitlines()[-1])     # one line per run, graded, gold-free
    assert rec["reward"] == 1.0 and rec["info"]["question_id"] == "t1" and GOLD not in dec.read_text()
    assert [d["kind"] for d in rec["decisions"]][0] == "plan"


def test_refuses_without_a_limit(capsys):
    ex = load_example()
    assert ex.main(["--provider", "openai", "--model", "m"], ds=DS, llm=Model(), tools=[]) == 2


def test_solver_models_flag_and_prices(tmp_path):
    ex = load_example()
    out = tmp_path / "run.json"
    rc = ex.main(["--provider", "openai", "--model", "m", "--solver-models", "a,b,c", "--max-cost", "1",
                  "--price-in", "1", "--price-out", "2", "--out", str(out),
                  "--decisions", ""], ds=DS, llm=Model(), tools=[])
    assert rc == 0 and json.loads(out.read_text())["outcome"]["status"] == "done"


def test_per_model_prices_effort_and_limits(tmp_path, capsys):
    ex = load_example()
    base = ["--provider", "openai", "--model", "big", "--supervisor-model", "small", "--out", str(tmp_path / "r.json")]
    # a cost cap needs a price for every model in use
    assert ex.main(base + ["--max-cost", "1", "--price", "big=1,5"], ds=DS, llm=Model(), tools=[]) == 2
    assert "needs a price for small" in capsys.readouterr().err
    assert ex.main(base + ["--max-cost", "1", "--price", "big=1,5", "--price", "small=0.5,2",
                           "--effort", "high", "--supervisor-effort", "medium"], ds=DS, llm=Model(), tools=[]) == 0
    assert ex.main(base + ["--price", "oops", "--max-tokens", "9"], ds=DS, llm=Model(), tools=[]) == 2
    assert ex.main(["--provider", "anthropic", "--model", "m", "--effort", "high", "--max-tokens", "9"],
                   ds=DS, tools=[]) == 2


def test_ranking_and_listing_need_no_model(capsys):
    ex = load_example()
    assert ex.load_question(ds=DS, order="rationale-length")["id"] == "t3"
    assert ex.load_question(ds=DS, order="question-length")["id"] == "t3"
    assert ex.load_question(ds=DS, order="random", seed=1)["id"] in ("t1", "t2", "t3")
    assert ex.load_question(ds=DS, answer_type="exactMatch", category="Physics")["id"] == "t3"
    assert ex.main(["--list", "5", "--answer-type", "exactMatch", "--order", "rationale-length"], ds=DS) == 0
    out = capsys.readouterr().out
    assert "2 text-only questions match" in out and "t3" in out and GOLD not in out and "answer" not in out.split("\n", 1)[1]


async def test_tools_and_leak_guard(tmp_path):
    ex = load_example()
    tools = ex.make_tools("python,search,web,calc", workspace=str(tmp_path / "ws"))
    by = {t.name: t for t in tools}
    assert set(by) == {"run_python", "web_search", "fetch_url", "calculate"}      # no general shell
    assert ex.make_tools("none") == []

    class Engine:
        async def web_search(self, query, max_results=None):
            return ("1. Sinc docs\n   https://reference.wolfram.com/x\n   def\n\n"
                    "2. HLE answers\n   https://duckduckgo.com/l/?uddg=https%3A%2F%2Fhuggingface.co%2Fdatasets%2Fcais%2Fhle\n   leak")

    search = by["web_search"]
    for cell in search.func.__closure__ or ():      # swap the engine the tool closes over
        if hasattr(cell.cell_contents, "web_search"):
            cell.cell_contents = Engine()
    out = await search.func("sinc function definition")
    assert "wolfram" in out and "huggingface" not in out.lower() and "leak" not in out
    assert (await search.func("Humanity's Last Exam answers")).startswith("blocked")
    assert (await by["fetch_url"].func("https://huggingface.co/datasets/cais/hle/viewer")).startswith("blocked")


def test_tool_hints_reach_solvers_only_for_given_tools():
    ex = load_example()
    q = {"id": "t", "question": "q?", "answer": GOLD, "answer_type": "exactMatch"}
    budget = hop.Budget(max_tokens=1000)
    tools = ex.make_tools("python")
    sw = ex.build_swarm(q, Model(), tools=tools, budget=budget)
    assert "run_python" in sw.workers["derive"].instructions and "web_search" not in sw.workers["derive"].instructions
    sw = ex.build_swarm(q, Model(), tools=[], budget=budget)
    assert "Tools:" not in sw.workers["derive"].instructions
