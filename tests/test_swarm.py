import asyncio
import json

import pytest

import hoppers as hop
from hoppers.llm import ChatModel, Reply, Usage
from hoppers.core.message import Message


def reply(text, p=10, o=10):
    return Reply(message=Message(author="agent", content=text), usage=Usage(prompt_tokens=p, output_tokens=o))


class Scripted(ChatModel):
    """Answers by what the prompt asks for.  *fn(kind, text)* returns the reply text."""

    provider = "fake"

    def __init__(self, fn, delay=0.0):
        super().__init__("fake-model")
        self.fn, self.delay, self.seen, self.tool_names = fn, delay, [], []

    async def complete(self, prompt, tools=()):
        text = hop.Prompt.of(prompt).messages[-1].content
        kind = ("plan" if text.startswith("Plan the work") else
                "pivot" if text.startswith("Pivot") else
                "review" if text.startswith("Review") else
                "write" if text.startswith("Write the final") else
                "verify" if text.startswith("Done when:") else "work")
        self.seen.append((kind, text))
        self.tool_names.append([x.name for x in tools])
        if self.delay:
            await asyncio.sleep(self.delay)
        out = self.fn(kind, text)
        if isinstance(out, BaseException):
            raise out
        return reply(out)


def tasks(*specs):
    return json.dumps({"tasks": [{"id": i, "role": "r", "brief": b, "needs": n} for i, b, n in specs]})


def make(fn, delay=0.0, **kw):
    llm = Scripted(fn, delay)
    sup = hop.Agent("sup", llm=llm)
    return hop.Swarm("find X", workers={"r": hop.Agent("worker", llm=llm)}, supervisor=sup, tick=0.01, **kw), llm


def basic(kind, text):
    if kind == "plan":
        return tasks(("a", "search alpha papers", []), ("b", "search beta studies", []), ("c", "combine findings", ["a", "b"]))
    if kind == "review":
        return '{"on_goal": true, "actions": []}'
    if kind == "write":
        return "Answer [@s1] and [@s2]."
    if kind == "verify":
        return '{"met": true, "missing": []}'
    return "found it [@s1]"


async def test_happy_path_runs_dag_and_cites():
    sw, llm = make(basic, done_when="cited")
    out = await sw.run()
    assert out.status == "done"
    assert all(t["status"] == "done" for t in out.tasks)
    assert out.citations == ["s1", "s2"]
    assert any("unsupported citations: s2" in n for n in out.notes)
    # c ran after a and b and saw their results
    work = [t for k, t in llm.seen if k == "work"]
    assert "[result of a]" in work[-1] and "[result of b]" in work[-1]
    assert out.spend["calls"] == len(llm.seen)


async def test_events_stream_ends():
    sw, _ = make(basic)
    t = asyncio.create_task(sw.run())
    kinds = [e.kind async for e in sw.events()]
    await t
    assert kinds[0] == "task_added" and kinds[-1] == "finished" and "task_done" in kinds


async def test_bad_plan_rejected_pieces_and_empty_plan_stops():
    def fn(kind, text):
        if kind == "plan":
            return json.dumps({"tasks": [
                {"id": "a", "role": "ghost", "brief": "x", "needs": []},
                {"id": "b", "role": "r", "brief": "ok task", "needs": ["zzz"]},
            ]})
        return basic(kind, text)
    sw, _ = make(fn)
    out = await sw.run()
    assert out.status == "stopped"
    assert any("unknown role" in n for n in out.notes)


async def test_plan_invalid_json_retries_once():
    n = {"plans": 0}

    def fn(kind, text):
        if kind == "plan":
            n["plans"] += 1
            return "sorry" if n["plans"] == 1 else tasks(("a", "only task here", []))
        return basic(kind, text)
    sw, _ = make(fn)
    assert (await sw.run()).status == "done"
    assert n["plans"] == 2


async def test_review_adds_tasks_cancels_and_drops_unknown_actions():
    state = {"reviewed": False}

    def fn(kind, text):
        if kind == "plan":
            return tasks(("a", "first thing to do", []), ("b", "second thing to do", []),
                         ("c", "third thing to do", []), ("d", "fourth thing to do", []), ("e", "fifth", ["d"]))
        if kind == "review" and not state["reviewed"]:
            state["reviewed"] = True
            return json.dumps({"on_goal": False, "actions": [
                {"type": "add_tasks", "tasks": [{"id": "g", "role": "r", "brief": "fill the gap in coverage", "needs": []}]},
                {"type": "delete_everything"},
            ]})
        return basic(kind, text)
    sw, _ = make(fn, review_every=4)
    out = await sw.run()
    ids = {t["id"] for t in out.tasks}
    assert "g" in ids and out.status == "done"
    assert any("drifted" in n for n in out.notes) and any("dropped action" in n for n in out.notes)


async def test_duplicate_tasks_are_cancelled():
    def fn(kind, text):
        if kind == "plan":
            return tasks(("a", "search for peer review status of theory", []),
                         ("b", "search for peer review status of theory", []))
        return basic(kind, text)
    sw, _ = make(fn)
    out = await sw.run()
    assert [t["status"] for t in out.tasks] == ["done"] or len(out.tasks) == 1
    assert any("duplicates" in n for n in out.notes)


async def test_review_finish_cancels_remaining():
    def fn(kind, text):
        if kind == "plan":
            return tasks(*[(f"t{i}", f"distinct topic number {i} words{i}", ["t0"] if i else []) for i in range(6)])
        if kind == "review":
            return '{"actions": [{"type": "finish"}]}'
        return basic(kind, text)
    sw, _ = make(fn, review_every=1, max_agents=1)
    out = await sw.run()
    st = [t["status"] for t in out.tasks]
    assert out.status == "done" and "cancelled" in st and "done" in st


async def test_verify_adds_fix_tasks_then_partial():
    def fn(kind, text):
        if kind == "plan":
            return tasks(("a", "only a task", []))
        if kind == "verify":
            return '{"met": false, "missing": ["cover the second theory"]}'
        return basic(kind, text)
    sw, _ = make(fn, done_when="covers both")
    out = await sw.run()
    assert out.status == "partial"
    assert any(t["id"].startswith("fix") for t in out.tasks)
    assert any(n.startswith("not met") for n in out.notes)


async def test_failed_task_retries_once_then_dependents_still_run():
    def fn(kind, text):
        if kind == "work" and "search alpha" in text:
            return RuntimeError("boom")
        return basic(kind, text)
    sw, _ = make(fn)
    out = await sw.run()
    by = {t["id"]: t for t in out.tasks}
    assert by["a"]["status"] == "failed" and by["a"]["attempts"] == 2
    assert by["c"]["status"] == "done"


async def test_budget_stops_swarm():
    sw, _ = make(basic, budget=hop.Budget(max_tokens=60))
    out = await sw.run()
    assert out.status == "over_budget"
    assert all(t["status"] != "running" for t in out.tasks)


async def test_deadline_and_cancel():
    sw, _ = make(basic, delay=0.2, deadline=0.05)
    out = await sw.run()
    assert out.status == "stopped" and any("deadline" in n for n in out.notes)
    sw2, _ = make(basic, delay=0.1)
    t = asyncio.create_task(sw2.run())
    await asyncio.sleep(0.15)
    sw2.cancel()
    out2 = await t
    assert out2.status == "stopped"


async def test_max_agents_limits_parallelism():
    live = {"n": 0, "max": 0}

    class Counting(Scripted):
        async def complete(self, prompt, tools=()):
            text = hop.Prompt.of(prompt).messages[-1].content
            if text.startswith("Overall goal"):
                live["n"] += 1
                live["max"] = max(live["max"], live["n"])
                await asyncio.sleep(0.03)
                live["n"] -= 1
            return await super().complete(prompt, tools)

    def fn(kind, text):
        if kind == "plan":
            return tasks(*[(f"t{i}", f"unique job {i} tag{i}", []) for i in range(6)])
        return basic(kind, text)
    llm = Counting(fn)
    sw = hop.Swarm("g", workers={"r": hop.Agent("w", llm=llm)}, max_agents=2, tick=0.01)
    assert (await sw.run()).status == "done"
    assert live["max"] == 2


async def test_resume_from_state_skips_done_tasks():
    sw, llm = make(basic)
    await sw.run()
    st = sw.state()
    st["tasks"][2]["status"] = "running"          # interrupted mid-task
    sw2, llm2 = make(basic, state=st)
    out = await sw2.run()
    assert out.status == "done"
    assert [k for k, _ in llm2.seen].count("plan") == 0
    assert [k for k, _ in llm2.seen].count("work") == 1


def test_supervisor_name_reserved():
    llm = Scripted(basic)
    with pytest.raises(ValueError):
        hop.Swarm("g", workers={"supervisor": hop.Agent("w", llm=llm)})


async def test_research_template_uses_tools_and_roles():
    from hoppers.tools import Tool

    calls = []

    async def web_search(query: str) -> str:
        """Search the web."""
        calls.append(query)
        return "result [https://x.test/a]"

    def fn(kind, text):
        if kind == "plan":
            assert "researcher (" in text and "checker (" in text      # roles are described to the planner
            return json.dumps({"tasks": [
                {"id": "r1", "role": "researcher", "brief": "find evidence", "needs": []},
                {"id": "c1", "role": "checker", "brief": "check r1", "needs": ["r1"]}]})
        if kind == "review":
            return "I have no JSON for you"      # a broken review must not stop the swarm
        if kind == "write":
            return "Yes [@https://x.test/a]"
        if kind == "verify":
            return '{"met": true}'
        return "- finding :: \"q\" [@https://x.test/a]"

    llm = Scripted(fn)
    sw = hop.research_swarm("is X true", llm, tools=[Tool(web_search, name="web_search")], tick=0.01)
    out = await sw.run()
    assert out.status == "done" and out.citations == ["https://x.test/a"]
    assert any("review skipped" in n for n in out.notes)
    assert not any("unsupported" in n for n in out.notes)


def test_cli_runs_with_injected_model(capsys, monkeypatch):
    from hoppers.cli import main
    from hoppers.swarm_cli import main as swarm_main

    def fn(kind, text):
        if kind == "plan":
            return json.dumps({"tasks": [{"id": "r1", "role": "researcher", "brief": "look", "needs": []}]})
        if kind == "review":
            return '{"actions": []}'
        if kind == "write":
            return "Answer [@u1]"
        if kind == "verify":
            return '{"met": true}'
        return "- f :: \"q\" [@u1]"

    rc = swarm_main(["goal here", "--provider", "openai", "--model", "m", "--max-tokens", "100000", "--json", "-q"],
                    llm=Scripted(fn), tools=[])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["status"] == "done" and out["citations"] == ["u1"]
    # a swarm without any limit is refused, and the main command routes to it
    assert main(["swarm", "run", "g", "--provider", "openai", "--model", "m"]) == 2
    assert "needs a limit" in capsys.readouterr().err
    assert main(["swarm", "run", "g", "--provider", "openai", "--model", "m", "--max-cost", "1"]) == 2


async def test_empty_answer_is_retried_and_citation_lists_parse():
    n = {"work": 0}

    def fn(kind, text):
        if kind == "plan":
            return tasks(("a", "only task here", []))
        if kind == "work":
            n["work"] += 1
            return "" if n["work"] == 1 else "found [@u1]"
        if kind == "write":
            return "Yes [@u1; @u2] and [@u3, @u4]"
        return basic(kind, text)
    sw, _ = make(fn)
    out = await sw.run()
    assert out.tasks[0]["attempts"] == 2 and out.tasks[0]["status"] == "done"
    assert out.citations == ["u1", "u2", "u3", "u4"]


async def test_fix_tasks_may_exceed_cap_and_no_room_ends_partial():
    def fn(kind, text):
        if kind == "plan":
            return tasks(("a", "task one alpha", []), ("b", "task two beta", []))
        if kind == "verify":
            return '{"met": false, "missing": ["gap one", "gap two", "gap three"]}'
        return basic(kind, text)
    sw, _ = make(fn, done_when="x", max_tasks=2)
    out = await sw.run()
    assert out.status == "partial"
    assert any(t["id"].startswith("fix1") for t in out.tasks)


async def test_bare_urls_count_as_known_and_unmatched_numbers_are_flagged():
    def fn(kind, text):
        if kind == "plan":
            return tasks(("a", "only task here", []))
        if kind == "work":
            return 'found 85% gain "x" [https://s.test/a]'
        if kind == "write":
            return "Gain of 85% [@https://s.test/a]\nGain of 40x [@https://s.test/a]"
        return basic(kind, text)
    sw, _ = make(fn)
    out = await sw.run()
    assert not any("unsupported" in n for n in out.notes)
    flagged = [n for n in out.notes if n.startswith("numbers not found")]
    assert len(flagged) == 1 and "40" in flagged[0]


def plan_with(criteria, *specs):
    return json.dumps({"criteria": criteria, "tasks": [
        {"id": i, "role": "r", "brief": b, "needs": n} for i, b, n in specs]})


async def test_all_criteria_covered_finishes_early():
    reviews = {"n": 0}

    def fn(kind, text):
        if kind == "plan":
            return plan_with(["alpha", "beta"], *[(f"t{i}", f"distinct subject {i} word{i}", ["t0"] if i else []) for i in range(8)])
        if kind == "review":
            reviews["n"] += 1
            assert "Criteria" in text
            cov = {"1": "covered", "2": "partial"} if reviews["n"] == 1 else {"1": "covered", "2": "covered"}
            return json.dumps({"coverage": cov, "actions": []})
        return basic(kind, text)
    sw, _ = make(fn, review_every=2, max_agents=1)
    out = await sw.run()
    st = [t["status"] for t in out.tasks]
    assert out.status == "done" and "cancelled" in st
    assert out.progress["score"] == 1.0
    assert [h["progress"] for h in out.progress["history"]] == [0.75, 1.0]
    assert any("all criteria covered" in n for n in out.notes)


async def test_no_gain_in_progress_stops_as_stalled():
    def fn(kind, text):
        if kind == "plan":
            return plan_with(["alpha", "beta"], *[(f"t{i}", f"distinct subject {i} word{i}", ["t0"] if i else []) for i in range(10)])
        if kind == "review":
            return json.dumps({"coverage": {"1": "partial", "2": "missing"}, "actions": []})
        return basic(kind, text)
    sw, _ = make(fn, review_every=2, max_agents=1, patience=2)
    out = await sw.run()
    assert out.status == "partial"
    assert any(n.startswith("stalled") for n in out.notes)
    assert sum(t["status"] == "done" for t in out.tasks) < 10
    assert out.progress["score"] == 0.25


async def test_repeated_searches_cancel_the_later_task_and_rewire_dependents():
    from tests.fakes import ai
    from hoppers.tools import Tool

    async def search(q: str) -> str:
        """Search."""
        await asyncio.sleep(0.03)
        return f"hits for {q}"

    class Searcher(Scripted):
        async def complete(self, prompt, tools=()):
            msgs = hop.Prompt.of(prompt).messages
            if msgs[0].content.startswith("Overall goal"):
                brief = msgs[0].content
                n = sum(1 for m in msgs if m.author == "tool")
                if n < 6:
                    return ai("", [{"name": "search", "args": {"q": f"caching speedup {n}"}}])
                return reply("found [@u1]")
            return await super().complete(prompt, tools)

    def fn(kind, text):
        if kind == "plan":
            return tasks(("a", "look into kv caching", []), ("b", "investigate prompt reuse", []),
                         ("c", "write up", ["b"]))
        return basic(kind, text)
    llm = Searcher(fn)
    sw = hop.Swarm("g", workers={"r": hop.Agent("w", llm=llm)}, tools=[Tool(search, name="search")],
                   tick=0.005, max_agents=4, review_every=50)
    out = await sw.run()
    by = {t["id"]: t for t in out.tasks}
    assert by["b"]["status"] == "cancelled" and "duplicate work" in by["b"]["error"]
    assert by["a"]["status"] == "done" and by["c"]["status"] == "done"
    assert by["c"]["needs"] == ["a"]
    assert out.overlap and out.overlap[0]["kind"] == "repeat"


async def test_source_overlap_is_reported():
    def fn(kind, text):
        if kind == "plan":
            return tasks(("a", "first approach to it", []), ("b", "second angle on the matter", []))
        if kind == "work":
            return "x [https://s.test/1] [https://s.test/2] [https://s.test/3] [https://s.test/4]"
        return basic(kind, text)
    sw, _ = make(fn)
    out = await sw.run()
    assert [o["kind"] for o in out.overlap] == ["sources"] and out.overlap[0]["share"] == 1.0


def chain(n):
    return [(f"t{i}", f"distinct subject {i} word{i}", ["t0"] if i else []) for i in range(n)]


async def test_stall_pivots_to_a_new_approach_instead_of_stopping():
    st = {"pivoted": False, "pivot_prompt": ""}

    def fn(kind, text):
        if kind == "plan":
            return plan_with(["alpha", "beta"], *chain(10))
        if kind == "pivot":
            st["pivoted"], st["pivot_prompt"] = True, text
            return json.dumps({"diagnosis": "blogs only", "approach": "go to primary papers", "keep": [],
                               "tasks": [{"id": "p1", "role": "r", "brief": "search arxiv for primary measurements", "needs": []},
                                         {"id": "p2", "role": "r", "brief": "read benchmark tables in conference papers", "needs": []}]})
        if kind == "review":
            cov = {"1": "covered", "2": "covered"} if st["pivoted"] and "p1 [r, done]" in text else {"1": "partial", "2": "missing"}
            return json.dumps({"coverage": cov, "actions": []})
        return basic(kind, text)
    sw, _ = make(fn, review_every=2, max_agents=1, patience=2)
    out = await sw.run()
    by = {t["id"]: t for t in out.tasks}
    assert out.status == "done" and out.progress["score"] == 1.0
    assert len(out.progress["pivots"]) == 1 and out.progress["pivots"][0]["approach"] == "go to primary papers"
    assert by["p1"]["status"] == "done"
    assert any(t["error"] == "dropped by pivot" for t in out.tasks)
    assert "t0" in st["pivot_prompt"]                       # the pivot sees what was tried
    assert any(n.startswith("pivot 1") for n in out.notes) and not any("stalled" in n for n in out.notes)


async def test_pivots_run_out_then_partial():
    n = {"p": 0}

    def fn(kind, text):
        if kind == "plan":
            return plan_with(["alpha", "beta"], *chain(12))
        if kind == "pivot":
            n["p"] += 1
            return json.dumps({"diagnosis": "d", "approach": f"approach {n['p']}", "tasks": [
                {"id": f"q{n['p']}a", "role": "r", "brief": f"new angle number {n['p']} alpha{n['p']}", "needs": []},
                {"id": f"q{n['p']}b", "role": "r", "brief": f"other source kind {n['p']} beta{n['p']}", "needs": []},
                {"id": f"q{n['p']}c", "role": "r", "brief": f"third wording {n['p']} gamma{n['p']}", "needs": []}]})
        if kind == "review":
            return json.dumps({"coverage": {"1": "partial", "2": "missing"}, "actions": []})
        return basic(kind, text)
    sw, _ = make(fn, review_every=2, max_agents=2, patience=1, max_pivots=2)
    out = await sw.run()
    assert out.status == "partial" and n["p"] == 2
    assert len(out.progress["pivots"]) == 2
    assert any(x.startswith("stalled") for x in out.notes)


async def test_pivot_without_usable_tasks_stops_as_stalled():
    def fn(kind, text):
        if kind == "plan":
            return plan_with(["alpha"], *chain(8))
        if kind == "pivot":
            return json.dumps({"diagnosis": "d", "approach": "a", "tasks": []})
        if kind == "review":
            return json.dumps({"coverage": {"1": "missing"}, "actions": []})
        return basic(kind, text)
    sw, _ = make(fn, review_every=2, max_agents=1, patience=1)
    out = await sw.run()
    assert out.status == "partial" and out.progress["pivots"] == []
    assert any("pivot gave no usable tasks" in x for x in out.notes)


async def test_no_pivot_when_budget_is_nearly_spent():
    def fn(kind, text):
        if kind == "plan":
            return plan_with(["alpha"], *chain(12))
        if kind == "pivot":
            raise AssertionError("must not pivot")
        if kind == "review":
            return json.dumps({"coverage": {"1": "missing"}, "actions": []})
        return basic(kind, text)
    # each call costs 20 tokens; the stall is seen after ~10 calls, past 70% of 150
    sw, _ = make(fn, review_every=2, max_agents=1, patience=1, budget=hop.Budget(max_tokens=150))
    out = await sw.run()
    assert out.status in ("partial", "over_budget")


async def test_verifier_sees_findings_and_its_own_fix_tasks_are_used():
    seen = {"verify": [], "n": 0}

    def fn(kind, text):
        if kind == "plan":
            return tasks(("a", "solve it one way", []))
        if kind == "work":
            return "a long derivation " * 30 + "\nANSWER: E"
        if kind == "verify":
            seen["verify"].append(text)
            seen["n"] += 1
            if seen["n"] == 1:
                return json.dumps({"met": False, "missing": ["no second opinion"], "tasks": [
                    {"id": "x1", "role": "r", "brief": "solve it a second, different way", "needs": []},
                    {"id": "x2", "role": "r", "brief": "check the first answer", "needs": ["x1"]}]})
            return '{"met": true}'
        return basic(kind, text)
    sw, _ = make(fn, done_when="two agree")
    out = await sw.run()
    assert "ANSWER: E" in seen["verify"][0]                 # the tail of a long result reaches the verifier
    by = {t["id"]: t for t in out.tasks}
    assert by["fix1-x1"]["status"] == "done" and by["fix1-x2"]["needs"] == ["fix1-x1"]
    assert out.status == "done"


async def test_calls_carry_no_tools_unless_given_and_never_change_role():
    sw, llm = make(basic)
    await sw.run()
    assert llm.tool_names and all(n == [] for n in llm.tool_names)      # models that refuse function tools can run
    from hoppers.tools import Tool

    async def lookup(q: str) -> str:
        """Look up."""
        return "x"

    llm2 = Scripted(basic)
    sw2 = hop.Swarm("g", workers={"r": hop.Agent("w", llm=llm2)}, tools=[Tool(lookup, name="lookup")], tick=0.01)
    await sw2.run()
    kinds = [k for k, _ in llm2.seen]
    for kind, names in zip(kinds, llm2.tool_names):
        assert names == (["lookup"] if kind == "work" else []), kind   # the supervisor never gets worker tools
    assert "work" in kinds and "plan" in kinds


def test_registry_can_leave_out_change_role():
    assert [t.name for t in hop.ToolRegistry().tools] == ["change_role"]
    assert hop.ToolRegistry(change_role=False).tools == []


async def test_review_can_ask_for_a_pivot_even_when_scores_look_complete():
    st = {"pivot_text": "", "reviews": 0}

    def fn(kind, text):
        if kind == "plan":
            return plan_with(["answer found"], ("a", "solve it", []), ("b", "solve it another way", []))
        if kind == "review":
            st["reviews"] += 1
            if st["reviews"] == 1:
                return json.dumps({"coverage": {"1": "covered"},
                                   "actions": [{"type": "pivot", "reason": "everyone says the task is impossible"}]})
            return json.dumps({"coverage": {"1": "covered"}, "actions": []})
        if kind == "pivot":
            st["pivot_text"] = text
            return json.dumps({"diagnosis": "gave up", "approach": "find the intended definitions",
                               "tasks": [{"id": "p1", "role": "r", "brief": "look up the named library functions", "needs": []}]})
        return basic(kind, text)
    sw, _ = make(fn, review_every=2)
    out = await sw.run()
    assert "everyone says the task is impossible" in st["pivot_text"]
    piv = out.progress["pivots"]
    assert len(piv) == 1 and piv[0]["trigger"] == "supervisor"
    assert {t["id"]: t["status"] for t in out.tasks}["p1"] == "done"
    assert out.status == "done"


async def test_pivot_request_is_refused_when_none_are_left():
    def fn(kind, text):
        if kind == "plan":
            return plan_with(["x"], ("a", "solve it", []))
        if kind == "review":
            return json.dumps({"coverage": {"1": "covered"}, "actions": [{"type": "pivot", "reason": "r"}]})
        if kind == "pivot":
            raise AssertionError("no pivots allowed")
        return basic(kind, text)
    sw, _ = make(fn, review_every=1, max_pivots=0)
    out = await sw.run()
    assert out.status == "done" and any("no pivots or budget are left" in n for n in out.notes)


async def test_task_out_of_steps_writes_up_its_work_without_tools():
    from hoppers.core.message import ToolCall
    from hoppers.tools import Tool

    async def lookup(q: str) -> str:
        """Look up."""
        return "the value is 42"

    class Loopy(Scripted):
        """Workers call the tool forever while tools are offered."""

        async def complete(self, prompt, tools=()):
            text = hop.Prompt.of(prompt).messages[-1].content
            if tools and not text.startswith(("Plan", "Review", "Write the final", "Done when")):
                self.tool_names.append([x.name for x in tools])
                return Reply(message=Message(author="agent", content="", tool_calls=[
                    ToolCall(name="lookup", args={"q": "x"}, id=f"c{len(self.tool_names)}")]),
                    usage=Usage(prompt_tokens=1, output_tokens=1))
            return await super().complete(prompt, tools)

    llm = Loopy(basic)
    sw = hop.Swarm("g", workers={"r": hop.Agent("w", llm=llm)}, supervisor=hop.Agent("s", llm=llm),
                   tools=[Tool(lookup, name="lookup")], tick=0.01, app_options={"max_steps": 3})
    out = await sw.run()
    assert out.status == "done", out.notes
    wraps = [t for k, t in llm.seen if "used all your tool steps" in t]
    assert wraps and "the value is 42" in wraps[0] and "CALL lookup" in wraps[0]
    assert all(t.status == "done" for t in out.tasks) if hasattr(out.tasks[0], "status") else True


async def test_budget_stop_keeps_a_reserve_and_writes_what_was_found():
    # each call costs 20 tokens; plan + 2 workers = 60 of 65 -> past 90% -> stop before c, then write from the reserve
    sw, llm = make(basic, delay=0.01, budget=hop.Budget(max_tokens=65), max_agents=2)
    out = await sw.run()
    assert out.status == "over_budget"
    assert any(k == "write" for k, _ in llm.seen) and out.answer
    with pytest.raises(ValueError):
        make(basic, reserve=1.0)


async def test_pivot_hints_reach_review_and_pivot_prompts():
    st = {"reviews": 0}

    def fn(kind, text):
        if kind == "plan":
            return json.dumps({"criteria": ["a"], "tasks": [{"id": "a", "role": "r", "brief": "do a", "needs": []},
                                                            {"id": "b", "role": "r", "brief": "do b", "needs": []}]})
        if kind == "review":
            st["reviews"] += 1
            act = [{"type": "pivot", "reason": "dead end"}] if st["reviews"] == 1 else []
            return json.dumps({"coverage": {"1": "covered" if st["reviews"] > 1 else "missing"}, "actions": act})
        if kind == "pivot":
            return json.dumps({"diagnosis": "d", "approach": "x", "tasks": [{"id": "p1", "role": "r", "brief": "new angle", "needs": []}]})
        return basic(kind, text)

    sw, llm = make(fn, review_every=1, pivot_hints="try papers not blogs")
    out = await sw.run()
    assert any(k == "review" and "try papers not blogs" in t for k, t in llm.seen)
    assert any(k == "pivot" and "try papers not blogs" in t for k, t in llm.seen)
    kinds = [d["kind"] for d in sw.decisions]
    assert kinds[0] == "plan" and "review" in kinds and "pivot" in kinds
    rev = next(d for d in sw.decisions if d["kind"] == "review")
    assert rev["applied"]["want_pivot"] and rev["applied"]["pivot_trigger"] == "supervisor"
    piv = next(d for d in sw.decisions if d["kind"] == "pivot")
    assert piv["applied"]["ok"] and "p1" in piv["applied"]["added"]
    assert piv["action"]["approach"] == "x" and piv["prompt"].startswith("Pivot") and piv["reply"]
    assert piv["state"]["pivots_used"] == 0 and piv["state"]["tasks"]
    traj = sw.trajectory(reward=1.0, question="q1")
    json.dumps(traj)
    assert traj["reward"] == 1.0 and traj["outcome"]["status"] == out.status and traj["info"] == {"question": "q1"}


async def test_decisions_can_be_turned_off():
    sw, _ = make(basic, record_decisions=False)
    await sw.run()
    assert sw.decisions == [] and sw.trajectory()["decisions"] == []
