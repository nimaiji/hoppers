"""One git worktree and branch per task, merged back when the task is done."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path


class GitError(RuntimeError):
    pass


@dataclass
class Landing:
    """Outcome of :meth:`Worktrees.land`."""

    ok: bool
    conflicts: list[str] = field(default_factory=list)
    output: str = ""


class Worktrees:
    """Give each task its own checkout so parallel workers never touch the same files.

    ``create(task_id)`` makes a branch ``task/<id>-<slug>`` from the base
    branch in a separate folder.  The worker edits only that folder.  When the
    task is done, ``land`` commits it and merges it into the base branch.  If
    the base moved in the meantime and the merge conflicts, ``land`` leaves the
    task's folder holding the conflict so the worker can resolve it, then call
    ``land`` again.  Merges are serialised by a lock.

    Parameters
    ----------
    repo:
        The main checkout (must be a git repository with at least one commit;
        use :meth:`init_repo` to make one).  The base branch stays checked out
        here, so keep it free of uncommitted work you care about.
    base_dir:
        Where task folders go.  Default: ``<repo>/.hoppers-worktrees`` (excluded from git).
    identity:
        ``(name, email)`` used for commits made here.  Never adds a co-author.
    """

    def __init__(self, repo: str | Path, *, base_dir: str | Path | None = None, identity: tuple[str, str] = ("Hoppers", "hoppers@localhost")) -> None:
        self.repo = Path(repo).resolve()
        self.base_dir = Path(base_dir).resolve() if base_dir else self.repo / ".hoppers-worktrees"
        self.identity = identity
        self._lock = threading.Lock()
        self.base = self._git(self.repo, "rev-parse", "--abbrev-ref", "HEAD").strip()
        if self.base == "HEAD":
            raise GitError("the repository is on a detached HEAD; check out a branch first")
        exclude = self.repo / ".git" / "info" / "exclude"
        if exclude.parent.is_dir():
            have = exclude.read_text() if exclude.exists() else ""
            if ".hoppers-worktrees/" not in have:
                exclude.write_text(have + ("" if have.endswith("\n") or not have else "\n") + ".hoppers-worktrees/\n")

    @staticmethod
    def init_repo(path: str | Path, identity: tuple[str, str] = ("Hoppers", "hoppers@localhost")) -> None:
        """``git init`` with an initial empty commit so worktrees can branch from it."""
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        if (p / ".git").exists():
            return
        subprocess.run(["git", "init", "-q", "-b", "main"], cwd=p, check=True)
        subprocess.run(["git", "-c", f"user.name={identity[0]}", "-c", f"user.email={identity[1]}", "commit", "-q", "--allow-empty", "-m", "Start project"], cwd=p, check=True)

    # -- helpers --------------------------------------------------------

    def _git(self, cwd: Path, *args: str, check: bool = True) -> str:
        git = shutil.which("git")
        if not git:
            raise GitError("git is not installed")
        p = subprocess.run(
            [git, "-c", f"user.name={self.identity[0]}", "-c", f"user.email={self.identity[1]}", *args],
            cwd=cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C", "GIT_EDITOR": "true"},
        )
        out = p.stdout + p.stderr
        if check and p.returncode != 0:
            raise GitError(out.strip() or f"git {args[0]} failed")
        return out if check else f"{p.returncode}\n{out}"

    def branch_name(self, task_id: int, title: str = "") -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:30].strip("-")
        return f"task/{task_id}" + (f"-{slug}" if slug else "")

    def path(self, task_id: int) -> Path:
        return self.base_dir / f"task-{task_id}"

    # -- lifecycle ------------------------------------------------------

    def create(self, task_id: int, title: str = "") -> Path:
        """Make (or reuse) the task's branch and folder; returns the folder."""
        path = self.path(task_id)
        with self._lock:
            if path.exists():
                return path
            self.base_dir.mkdir(parents=True, exist_ok=True)
            branch = self.branch_name(task_id, title)
            exists = self._git(self.repo, "rev-parse", "--verify", "-q", branch, check=False).startswith("0\n")
            if exists:
                self._git(self.repo, "worktree", "add", str(path), branch)
            else:
                self._git(self.repo, "worktree", "add", "-b", branch, str(path), self.base)
        return path

    def branch_of(self, task_id: int) -> str:
        return self._git(self.path(task_id), "rev-parse", "--abbrev-ref", "HEAD").strip()

    def commit(self, task_id: int, message: str) -> bool:
        """Commit everything in the task folder.  False if there was nothing to commit."""
        path = self.path(task_id)
        self._git(path, "add", "-A")
        if not self._git(path, "status", "--porcelain").strip():
            return False
        self._git(path, "commit", "-q", "-m", message)
        return True

    def land(self, task_id: int, message: str = "") -> Landing:
        """Commit the task and merge it into the base branch.

        On conflict the task folder is left in the merging state with the
        conflict markers in place, and ``Landing.conflicts`` lists the files.
        Resolve them, then call ``land`` again.
        """
        path = self.path(task_id)
        if not path.exists():
            raise GitError(f"task {task_id} has no worktree")
        branch = self.branch_of(task_id)
        with self._lock:
            merging = (path / ".git").exists() and self._git(path, "rev-parse", "-q", "--verify", "MERGE_HEAD", check=False).startswith("0\n")
            unresolved = [f for f in self._git(path, "diff", "--name-only", "--diff-filter=U").split() if _has_markers(path / f)]
            if unresolved:
                return Landing(False, unresolved, "conflict markers are still in these files")
            if merging:
                self._git(path, "add", "-A")
                self._git(path, "commit", "-q", "--no-edit")
            elif self.commit(task_id, message or f"Task {task_id}"):
                pass
            # bring the base into the task branch first, so a conflict is fixed in the task folder
            r = self._git(path, "merge", "--no-edit", self.base, check=False)
            if not r.startswith("0\n"):
                conflicts = self._git(path, "diff", "--name-only", "--diff-filter=U").split()
                if conflicts:
                    return Landing(False, conflicts, r[2:].strip())
                self._git(path, "merge", "--abort", check=False)
                return Landing(False, [], r[2:].strip())
            m = self._git(self.repo, "merge", "--no-ff", "--no-edit", "-m", message or f"Merge {branch}", branch, check=False)
            if not m.startswith("0\n"):
                self._git(self.repo, "merge", "--abort", check=False)
                return Landing(False, [], m[2:].strip())
            return Landing(True, [], m[2:].strip())

    def diff(self, task_id: int, max_chars: int = 20000) -> str:
        """The task's changes against the base branch."""
        path = self.path(task_id)
        self._git(path, "add", "-N", ".")  # so new files show up in the diff
        mb = self._git(path, "merge-base", self.base, "HEAD").strip()
        out = self._git(path, "diff", mb, "--no-color")
        return out if len(out) <= max_chars else out[:max_chars] + f"\n[... diff truncated, {len(out) - max_chars} more characters]"

    def remove(self, task_id: int, delete_branch: bool = False) -> None:
        path = self.path(task_id)
        with self._lock:
            branch = self.branch_of(task_id) if path.exists() else ""
            if path.exists():
                self._git(self.repo, "worktree", "remove", "--force", str(path))
            if delete_branch and branch:
                self._git(self.repo, "branch", "-D", branch, check=False)


def _has_markers(p: Path) -> bool:
    try:
        return any(ln.startswith(("<<<<<<< ", ">>>>>>> ")) or ln == "=======" for ln in p.read_text(encoding="utf-8", errors="replace").splitlines())
    except OSError:
        return False
