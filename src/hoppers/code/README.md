# hoppers.code

A coding harness for Hoppers agents: sandboxed file tools, fast search, git
diff and patching, GitHub, a plan-first gate, a todo list, and a shared task
board that several agents pull work from.

It follows `hoppers.toolchain`: every group is a class whose `.tools()`
returns ordinary `hoppers.Tool` objects. It needs no extra install. `git` and
(optionally) `rg` (ripgrep) are used when they are on the PATH.

```python
from hoppers.code import CodeKit

kit = CodeKit("./project", plan="review", shell=True)
tools = kit.tools()                 # hand these to your agent
prompt = kit.instructions()         # a system prompt that matches the tools
kit.plan.approve()                  # you approve the agent's plan
print(kit.context())                # plan, todos and board as text
```

## CodeKit options

| Option | Meaning |
| --- | --- |
| `root` | Project folder. Everything is confined to it. |
| `agent` | Name used for board claims. |
| `read_only` | Reads, search, diff and GitHub reads only. |
| `plan` | `"auto"` (default): the agent must record a plan first, approved at once. `"review"`: you or a reviewer agent approve it. `False`: no gate. |
| `git`, `allow_commit` | Git tools. `allow_commit` adds `git_branch` and `git_commit`. |
| `github`, `github_write`, `github_token` | `True` (uses `origin`) or `"owner/name"`. Writes are opt-in. |
| `board` | A `TaskBoard` shared by several agents. |
| `shell` | `True` allows test runners and build tools; a list of programs; or a `DockerTools` to run commands in a container. |
| `todo` | Per-task todo list (default on). |
| `check` | A `CommandCheck`: `board_complete` refuses until it passes. |
| `loop_guard` | Refuse the same tool call this many times in a row (default 3). |

## Tools

**Files** (`CodeTools`): `read_file` (numbered lines, paged), `glob`, `grep`
(ripgrep if installed, pure Python otherwise; context lines), `outline`
(classes and functions with line numbers, exact for Python), `find_symbol`,
`edit_file`, `multi_edit` (all or nothing), `write_file`, `undo` (50 steps).

- An existing file must be read before it is changed, and not changed by
  anything else since. `edit_file` must match exactly once.
- Edits come back as a short diff so the agent sees what it did.
- `.git` and secret files (`.env`, `*.pem`, `*.key`, ...) are refused.
  `node_modules`, `.venv` and similar are skipped by search.

**Git** (`GitTools`): `git_status`, `git_diff` (working tree, staged, or
against a base branch), `git_log`, `git_show`, `apply_patch` (dry run with
`check_only`, all or nothing, paths checked against the root). With
`allow_commit`: `git_branch`, `git_commit` (refuses on `main` and `master`).
Pushing is never offered.

**GitHub** (`GitHubTools`): `gh_repo_info`, `gh_list_branches`, `gh_list_prs`,
`gh_get_pr` (with diff), `gh_pr_checks`, `gh_pr_comments`, `gh_list_issues`,
`gh_get_issue`, `gh_search_code`. With `allow_write`: `gh_create_pr` (draft by
default), `gh_create_issue`, `gh_comment`. The token comes from the argument,
`GITHUB_TOKEN`, `GH_TOKEN` or `gh auth token`. Merge, close and delete do not
exist. Use a fine-grained token limited to one repository.

**Plan** (`PlanTools`): `submit_plan`, `show_plan`. Wire `plan.gate` into the
file and git tools (`CodeKit` does) and they refuse changes until the plan is
approved. `plan.tools(reviewer=True)` gives a second agent `approve_plan` and
`reject_plan`.

**Todos** (`TodoList`): `todo_add`, `todo_update`, `todo_list`,
`todo_clear_done`. `kit.context()` renders them for the agent's context.

**Task board** (`TaskBoard`): `board_list`, `board_get`, `board_claim`,
`board_complete`, `board_release`, `board_block`, `board_heartbeat`,
`board_add`. Claims are atomic, ordered by priority, and respect
`depends_on`. A claim is a lease (`lease_seconds`, default 15 minutes): if an
agent vanishes, the task can be taken over. Give each agent its own
`board.tools("name")`.

```python
from hoppers.code import TaskBoard, CodeKit

board = TaskBoard("board.db")            # a file shares it across processes
parse = board.add("write the parser", priority=2)
board.add("test the parser", depends_on=[parse.id])

writer = CodeKit("./project", agent="writer", board=board)
tester = CodeKit("./project", agent="tester", board=board)
```

## Bigger projects

Three pieces keep a long, multi-agent build honest. All are optional.

**Verify before done** (`CommandCheck`). A task counts as done only when a
command passes, and the *program* runs it, not the model. Give it a default
(`CommandCheck("pytest -q")`) or set one per task (`board.add(..., check="pytest tests/test_parser.py -q")`).
Pass it to `CodeKit(check=...)` or `board.tools(agent, check=..., cwd=...)`, and
`board_complete` refuses with the command's output until it passes. Each
failure is counted on the task (`failures`) and its output is kept in `result`.
Only allowlisted programs run (override with `allowed=`).

**One branch per task** (`Worktrees`). `create(task_id)` gives a task its own
git branch and folder, so parallel workers never touch the same files.
`land(task_id)` commits it and merges it into the main branch. If main moved and
the merge conflicts, the conflict is left in the task's folder for the worker to
resolve, and `land` is called again. `diff(task_id)` shows what the task changed.
`Worktrees.init_repo(path)` makes a repository with a first commit.

**Review** (`review_task`). A second model reads the diff against the task and
answers approved or not, with notes. An unreadable answer is treated as
approved (and flagged `parsed=False`) so a flaky reviewer does not stall a run.
`board.reopen(id, note)` sends a rejected task back with the notes, and counts
as a failed attempt.

**Long runs.**
- `project_map` (a `CodeTools` tool) gives a worker the whole project at a glance: each source file with its classes and functions, and which project files it imports. Tests are listed last, so a long map keeps the real code.
- Loop guard: `CodeKit` refuses a tool call repeated with identical arguments 3 times in a row (`loop_guard=None` turns it off, `guard_loops(tools)` wraps any tool list). The refusal tells the model to change approach.
- `TaskBoard.recover()` puts every claimed task back to `todo` after a crash, and `TaskBoard.report()` writes a markdown summary of all tasks, outcomes and failed attempts. The board file is the run's state, so a stopped run resumes from it.
- Token and cost limits come from `hoppers.Budget` on each `App`; share one `Budget` across the apps of a run.

**Commands in a container** (`DockerTools`). `CodeKit(shell=DockerTools(folder, image=...))` runs `run_command` in a throwaway container: the project at `/work`, no network, memory and CPU caps, read-only root, no capabilities, your user id. The image must contain your test tools. The library's tests check the exact `docker run` line and run it through a fake `docker`, but have not run it against a real daemon.

## Safety

These are guard rails, not a sandbox. The path confinement, protected files,
read-before-edit, plan gate and command allowlist stop mistakes and most
prompt-driven misbehaviour, but a program on the allowlist (`python`, `node`,
`make`) can run any code as your user. For untrusted work run the whole
process in a container or a throwaway checkout, and keep GitHub tokens
narrow. Several agents editing the same project folder at once can conflict:
give each its own git worktree, or let the board assign them different files.
