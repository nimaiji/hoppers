import asyncio
import subprocess
import threading

import httpx
import pytest

from hoppers.code import BoardError, CodeKit, CodeTools, GitHubTools, GitTools, PlanTools, TaskBoard, TodoList


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def proj(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("import os\n\nLIMIT = 3\n\nclass Foo:\n    def bar(self, x):\n        return x + 1\n\nasync def run(a, b):\n    pass\n")
    (tmp_path / "pkg" / "b.py").write_text("from pkg.a import Foo\nprint(Foo().bar(1))\n")
    (tmp_path / "README.md").write_text("hello\n")
    (tmp_path / ".env").write_text("SECRET=1\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "x.py").write_text("Foo\n")
    return tmp_path


def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(proj):
    git(proj, "init", "-b", "main")
    git(proj, "config", "user.email", "t@example.com")
    git(proj, "config", "user.name", "T")
    git(proj, "add", "-A")
    git(proj, "commit", "-m", "init")
    return proj


# -- files -----------------------------------------------------------------


def test_read_and_search(proj):
    t = CodeTools(proj)
    out = run(t.read_file("pkg/a.py", 3, 2))
    assert "LIMIT = 3" in out and "[lines 3-4 of 10]" in out
    g = run(t.grep("Foo"))
    assert "pkg/b.py:1" in g and "node_modules" not in g
    assert "pkg/a.py" not in run(t.grep("Foo", glob="b.py")).replace("pkg/b.py", "")
    assert run(t.glob("**/*.py")).splitlines() == ["pkg/a.py", "pkg/b.py"]
    assert run(t.glob("*.md")) == "README.md"
    assert run(t.grep("zzzz")) == "no matches"


def test_grep_python_fallback(proj, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    t = CodeTools(proj)
    out = run(t.grep("bar", context=1))
    assert "pkg/a.py:6:" in out and "pkg/a.py-5-" in out
    assert "no matches" == run(t.grep("SECRET"))


def test_outline_and_symbol(proj):
    t = CodeTools(proj)
    o = run(t.outline("pkg/a.py"))
    assert "class Foo" in o and "def bar(x)" in o and "async def run(a, b)" in o and "LIMIT" in o
    assert "pkg/a.py:5" in run(t.find_symbol("Foo"))
    assert "pkg/b.py" not in run(t.find_symbol("Foo"))
    (proj / "x.ts").write_text("export async function go() {}\nexport class K {}\n")
    assert "function go" in run(t.outline("x.ts"))


def test_edit_rules(proj):
    t = CodeTools(proj)
    with pytest.raises(PermissionError, match="read"):
        run(t.edit_file("pkg/a.py", "LIMIT = 3", "LIMIT = 4"))
    run(t.read_file("pkg/a.py"))
    with pytest.raises(ValueError, match="not found"):
        run(t.edit_file("pkg/a.py", "nope", "x"))
    with pytest.raises(ValueError, match="2 times"):
        run(t.edit_file("pkg/a.py", "x", "y"))
    out = run(t.edit_file("pkg/a.py", "LIMIT = 3", "LIMIT = 4"))
    assert "+LIMIT = 4" in out
    assert "LIMIT = 4" in (proj / "pkg" / "a.py").read_text()


def test_stale_read_is_refused(proj):
    t = CodeTools(proj)
    run(t.read_file("README.md"))
    p = proj / "README.md"
    p.write_text("changed elsewhere\n")
    import os
    os.utime(p, (1, 1))
    with pytest.raises(PermissionError, match="changed since"):
        run(t.edit_file("README.md", "changed", "x"))


def test_multi_edit_is_atomic_and_undo(proj):
    t = CodeTools(proj)
    run(t.read_file("pkg/a.py"))
    before = (proj / "pkg" / "a.py").read_text()
    with pytest.raises(ValueError, match="edit 2"):
        run(t.multi_edit("pkg/a.py", [{"old": "LIMIT = 3", "new": "LIMIT = 9"}, {"old": "missing", "new": "x"}]))
    assert (proj / "pkg" / "a.py").read_text() == before
    run(t.multi_edit("pkg/a.py", [{"old": "LIMIT = 3", "new": "LIMIT = 9"}, {"old": "x + 1", "new": "x + 2"}]))
    assert "LIMIT = 9" in (proj / "pkg" / "a.py").read_text()
    assert "Restored" in run(t.undo())
    assert (proj / "pkg" / "a.py").read_text() == before


def test_write_new_file_and_undo_removes(proj):
    t = CodeTools(proj)
    assert "Created" in run(t.write_file("new/dir/f.txt", "hi\n"))
    assert (proj / "new" / "dir" / "f.txt").read_text() == "hi\n"
    run(t.undo())
    assert not (proj / "new" / "dir" / "f.txt").exists()
    with pytest.raises(PermissionError):
        run(t.write_file("README.md", "overwrite blindly"))


def test_protection(proj):
    t = CodeTools(proj)
    with pytest.raises(PermissionError, match="secrets"):
        run(t.read_file(".env"))
    with pytest.raises(PermissionError, match="outside"):
        run(t.read_file("../x"))
    with pytest.raises(PermissionError, match=".git"):
        run(t.write_file(".git/config", "x"))
    assert "SECRET" not in run(t.grep("SECRET"))
    ro = CodeTools(proj, read_only=True)
    assert "edit_file" not in [x.name for x in ro.tools()]
    with pytest.raises(PermissionError):
        run(ro.write_file("a.txt", "x"))


# -- plan / todo -----------------------------------------------------------


def test_plan_gate_blocks_until_approved(proj):
    plan = PlanTools()
    t = CodeTools(proj, gate=plan.gate)
    with pytest.raises(PermissionError, match="no plan yet"):
        run(t.write_file("a.txt", "x"))
    plan.submit_plan("add a file", ["write a.txt"])
    with pytest.raises(PermissionError, match="waiting for approval"):
        run(t.write_file("a.txt", "x"))
    run(t.read_file("README.md"))  # reading is never gated
    plan.reject("too vague")
    with pytest.raises(PermissionError, match="too vague"):
        run(t.write_file("a.txt", "x"))
    plan.submit_plan("add a file", ["write a.txt"])
    plan.approve()
    run(t.write_file("a.txt", "x"))
    assert (proj / "a.txt").exists()


def test_auto_plan_and_validation():
    p = PlanTools(auto_approve=True)
    assert p.gate() is not None
    with pytest.raises(ValueError):
        p.submit_plan("", [])
    p.submit_plan("g", ["s1", "s2"])
    assert p.gate() is None and "1. s1" in p.render()
    with pytest.raises(ValueError):
        PlanTools().approve()


def test_todo():
    t = TodoList()
    t.todo_add(["a", "b"])
    assert "[ ] 1. a" in t.render()
    assert "[~] 1. a" in t.todo_update(1, "doing")
    t.todo_update(1, "done")
    left = t.todo_clear_done()
    assert "[ ] 2. b" in left and "1." not in left
    with pytest.raises(ValueError):
        t.todo_update(2, "weird")
    with pytest.raises(KeyError):
        t.todo_update(99, "done")


# -- git -------------------------------------------------------------------


def test_git_status_diff_patch(repo):
    g = GitTools(repo)
    assert run(g.git_status()).startswith("## main")
    assert run(g.git_diff()) == "no changes"
    (repo / "README.md").write_text("hello\nworld\n")
    d = run(g.git_diff())
    assert "+world" in d
    assert "README.md" in run(g.git_diff(stat_only=True))
    patch = d
    (repo / "README.md").write_text("hello\n")
    assert run(g.apply_patch(patch, check_only=True)) == "patch applies cleanly"
    assert (repo / "README.md").read_text() == "hello\n"
    run(g.apply_patch(patch))
    assert (repo / "README.md").read_text() == "hello\nworld\n"
    with pytest.raises(RuntimeError):
        run(g.apply_patch(patch))  # no longer fits
    assert "init" in run(g.git_log())


def test_patch_cannot_escape_or_touch_git(repo):
    g = GitTools(repo)
    evil = "--- a/../x\n+++ b/../x\n@@ -0,0 +1 @@\n+x\n"
    with pytest.raises(PermissionError):
        run(g.apply_patch(evil))
    with pytest.raises(PermissionError, match=".git"):
        run(g.apply_patch("--- a/.git/hooks/x\n+++ b/.git/hooks/x\n@@ -0,0 +1 @@\n+x\n"))


def test_commit_rules(repo):
    ro = GitTools(repo)
    assert "git_commit" not in [t.name for t in ro.tools()]
    g = GitTools(repo, allow_commit=True)
    (repo / "README.md").write_text("new\n")
    with pytest.raises(PermissionError, match="protected"):
        run(g.git_commit("x"))
    run(g.git_branch("feat/x"))
    assert "msg" in run(g.git_commit("msg"))
    log = subprocess.run(["git", "log", "-1", "--format=%B"], cwd=repo, capture_output=True, text=True).stdout
    assert "Co-Authored-By" not in log
    with pytest.raises(ValueError):
        run(g.git_show("--output=/tmp/x"))
    with pytest.raises(ValueError):
        run(g.git_branch("-bad"))


def test_gate_blocks_git_changes(repo):
    plan = PlanTools()
    g = GitTools(repo, gate=plan.gate)
    with pytest.raises(PermissionError, match="no plan"):
        run(g.apply_patch("x"))


# -- github ----------------------------------------------------------------


def make_gh(handler, **kw):
    return GitHubTools("o/r", token="t", transport=httpx.MockTransport(handler), **kw)


def test_github_reads():
    seen = []

    def handler(req):
        seen.append((req.method, req.url.path, req.headers.get("authorization")))
        if req.url.path == "/repos/o/r/pulls":
            return httpx.Response(200, json=[{"number": 3, "state": "open", "title": "T", "head": {"ref": "f"}, "base": {"ref": "main"}, "user": {"login": "u"}}])
        if req.url.path == "/repos/o/r/issues":
            return httpx.Response(200, json=[{"number": 1, "state": "open", "title": "bug", "labels": [{"name": "x"}]}, {"number": 3, "state": "open", "title": "pr", "labels": [], "pull_request": {}}])
        return httpx.Response(404, json={"message": "Not Found"})

    gh = make_gh(handler)
    assert "#3 [open] T  (f -> main) by u" in run(gh.gh_list_prs())
    assert run(gh.gh_list_issues()) == "#1 [open] bug  x"
    assert seen[0][2] == "Bearer t"
    with pytest.raises(RuntimeError, match="404"):
        run(gh.gh_repo_info())
    with pytest.raises(ValueError):
        run(gh.gh_list_prs("bogus"))


def test_github_write_is_opt_in():
    def handler(req):
        if req.method == "GET":
            return httpx.Response(200, json={"default_branch": "main"})
        import json
        body = json.loads(req.content)
        assert body["draft"] is True and body["base"] == "main"
        return httpx.Response(201, json={"number": 9, "html_url": "https://github.com/o/r/pull/9"})

    assert "gh_create_pr" not in [t.name for t in make_gh(handler).tools()]
    gh = make_gh(handler, allow_write=True)
    names = [t.name for t in gh.tools()]
    assert "gh_create_pr" in names and not any("merge" in n or "delete" in n for n in names)
    assert "pull/9" in run(gh.gh_create_pr("t", "b", "feat"))


def test_github_repo_detection(repo):
    git(repo, "remote", "add", "origin", "git@github.com:nimaiji/hoppers.git")
    assert GitHubTools(root=repo, token="x").repo == "nimaiji/hoppers"
    with pytest.raises(ValueError):
        GitHubTools("not a repo", token="x")


# -- board -----------------------------------------------------------------


def test_board_claim_priority_and_dependencies():
    b = TaskBoard()
    a = b.add("write parser", priority=1)
    t = b.add("test parser", depends_on=[a.id], priority=5)
    c = b.add("docs")
    assert b.claim("w1").id == a.id  # t is higher priority but not ready
    assert b.claim("w2").id == c.id
    assert b.claim("w3") is None
    with pytest.raises(BoardError, match="waiting on"):
        b.claim("w3", t.id)
    with pytest.raises(BoardError, match="not claimed by"):
        b.complete("w2", a.id)
    b.complete("w1", a.id, "done in parser.py")
    assert b.claim("w3").id == t.id
    assert b.get(a.id).result == "done in parser.py"
    with pytest.raises(BoardError):
        b.add("x", depends_on=[999])


def test_board_release_block_and_lease_expiry():
    b = TaskBoard(lease_seconds=0.05)
    t = b.add("job")
    b.claim("w1")
    with pytest.raises(BoardError, match="claimed by w1"):
        b.claim("w2", t.id)
    import time
    time.sleep(0.1)
    assert b.claim("w2").assignee == "w2"  # lease expired, taken over
    with pytest.raises(BoardError):
        b.complete("w1", t.id)
    b.block("w2", t.id, "needs API key")
    assert b.get(t.id).status == "blocked" and b.claim("w3") is None
    b.unblock(t.id)
    b.claim("w3")
    b.release("w3", t.id, "try later")
    assert b.get(t.id).status == "todo"


def test_board_no_double_claim_under_threads():
    b = TaskBoard()
    for i in range(40):
        b.add(f"t{i}")
    got = []
    lock = threading.Lock()

    def worker(name):
        while (t := b.claim(name)) is not None:
            with lock:
                got.append(t.id)

    ths = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(8)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert sorted(got) == list(range(1, 41))


def test_board_shared_across_connections(tmp_path):
    path = tmp_path / "board.db"
    b1, b2 = TaskBoard(path), TaskBoard(path)
    t = b1.add("shared")
    assert b2.claim("other").id == t.id
    assert b1.claim("me") is None


def test_board_tools_bound_to_agent():
    b = TaskBoard()
    b.add("one", "details here")
    tools = {t.name: t for t in b.tools("alice")}
    assert "board_add" not in {t.name for t in b.tools("alice", can_add=False)}
    out = run(tools["board_claim"].run({}))
    assert "Claimed #1" in out and "details here" in out
    assert "@alice" in run(tools["board_list"].run({}))
    assert "Completed" in run(tools["board_complete"].run({"id": 1, "result": "ok"}))
    assert run(tools["board_claim"].run({})) == "no task available to claim"


# -- kit -------------------------------------------------------------------


def test_kit_default_requires_plan_then_edits(repo):
    kit = CodeKit(repo)
    names = {t.name for t in kit.tools()}
    assert {"read_file", "grep", "git_diff", "submit_plan", "todo_add"} <= names
    assert not names & {"run_command", "gh_repo_info", "git_commit", "board_claim"}
    by = {t.name: t for t in kit.tools()}
    with pytest.raises(PermissionError):
        run(by["write_file"].run({"path": "x.txt", "content": "x"}))
    run(by["submit_plan"].run({"goal": "g", "steps": ["s"]}))
    run(by["write_file"].run({"path": "x.txt", "content": "x"}))
    assert "?? x.txt" in run(by["git_status"].run({}))


def test_kit_review_mode_and_context(repo):
    b = TaskBoard()
    b.add("job")
    kit = CodeKit(repo, plan="review", board=b, agent="bot", shell=True, github="o/r", allow_commit=True)
    names = {t.name for t in kit.tools()}
    assert {"board_claim", "run_command", "gh_get_pr", "git_commit"} <= names
    kit.plan.submit_plan("g", ["s"])
    assert kit.plan.gate() is not None
    kit.plan.approve()
    assert kit.plan.gate() is None
    assert "approval" in CodeKit(repo, plan="review").instructions()
    assert "board_claim" in kit.instructions()
    assert "job" in kit.context() and "approved" in kit.context()
    assert {t.name for t in kit.plan.tools(reviewer=True)} == {"show_plan", "approve_plan", "reject_plan"}


def test_kit_read_only(repo):
    kit = CodeKit(repo, read_only=True, github="o/r", github_write=True)
    names = {t.name for t in kit.tools()}
    assert not names & {"edit_file", "write_file", "apply_patch", "submit_plan", "gh_create_pr", "undo"}
    assert "grep" in names


def test_shell_allowlist(repo):
    kit = CodeKit(repo, shell=("echo",))
    rc = {t.name: t for t in kit.tools()}["run_command"]
    assert "hi" in run(rc.run({"command": "echo hi"}))
    with pytest.raises(PermissionError):
        run(rc.run({"command": "rm -rf x"}))
