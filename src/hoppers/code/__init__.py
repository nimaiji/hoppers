"""A coding harness for Hoppers agents.

``hoppers.code`` gives an agent what a coding assistant needs: sandboxed
file tools, fast search, git diff and patching, GitHub, a plan-first gate,
a todo list, and a shared task board that several agents pull work from.

Every group is a class whose ``tools()`` returns ordinary :class:`hoppers.Tool`
objects, like :mod:`hoppers.toolchain`.  :class:`CodeKit` wires them together::

    import hoppers as hop
    from hoppers.code import CodeKit

    kit = CodeKit("./project", plan="review", shell=True)
    app = hop.App(...)                      # agent tools = kit.tools()
    instructions = kit.instructions()       # a ready coding-agent prompt
    kit.plan.approve()                      # you approve the agent's plan

========  ===========================================================  ===========
Group     Tools                                                        Needs
========  ===========================================================  ===========
files     read_file glob grep outline find_symbol edit_file            -
          multi_edit write_file undo
git       git_status git_diff git_log git_show apply_patch             git
          (git_branch git_commit opt-in)
github    gh_repo_info gh_list_branches gh_list_prs gh_get_pr          token
          gh_pr_checks gh_pr_comments gh_list_issues gh_get_issue
          gh_search_code (gh_create_pr gh_create_issue gh_comment opt-in)
plan      submit_plan show_plan                                        -
todo      todo_add todo_update todo_list todo_clear_done               -
board     board_list board_get board_claim board_complete              -
          board_release board_block board_heartbeat board_add
shell     run_command (opt-in, allowlist)                              -
========  ===========================================================  ===========

For larger projects: ``CommandCheck`` makes a task count as done only when a
command passes, ``Worktrees`` gives each task its own git branch and folder and
merges it back, ``review_task`` has a second model review the diff, ``DockerTools``
runs commands in a container, and ``project_map`` / ``guard_loops`` / ``TaskBoard.report``
help on long runs.

``ripgrep`` (``rg``) is used for ``grep`` when installed; otherwise a
pure-Python search runs.  Nothing here is a security boundary: see the
README.
"""

from hoppers.code.board import BoardError, BoardTask, CheckFailed, TaskBoard
from hoppers.code.git import GitTools
from hoppers.code.github import GitHubTools
from hoppers.code.kit import CODING_PROMPT, CodeKit
from hoppers.code.loopguard import guard_loops
from hoppers.code.plan import PlanTools, TodoItem, TodoList
from hoppers.code.sandbox import DockerTools
from hoppers.code.review import Review, parse_review, review_task
from hoppers.code.verify import CheckResult, CommandCheck
from hoppers.code.workspace import CodeTools
from hoppers.code.worktree import GitError, Landing, Worktrees

__all__ = [
    "BoardError",
    "BoardTask",
    "CheckFailed",
    "CheckResult",
    "CommandCheck",
    "GitError",
    "Landing",
    "Review",
    "Worktrees",
    "guard_loops",
    "parse_review",
    "review_task",
    "CODING_PROMPT",
    "CodeKit",
    "CodeTools",
    "DockerTools",
    "GitHubTools",
    "GitTools",
    "PlanTools",
    "TaskBoard",
    "TodoItem",
    "TodoList",
]
