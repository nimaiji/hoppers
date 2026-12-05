"""``hoppers install skills``: put the Hoppers guide where a coding agent reads it."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Callable

MARK = "hoppers-managed"
BEGIN = "<!-- hoppers:begin (managed by `hoppers install skills`) -->"
END = "<!-- hoppers:end -->"
DESCRIPTION = (
    "Build apps with the Hoppers Python library: sessions, agents, tools, "
    "queues, serving and deployment. Use when code imports hoppers or the user asks about it."
)


def guide_text() -> str:
    return resources.files("hoppers.skills").joinpath("guide.md").read_text(encoding="utf-8")


@dataclass(frozen=True)
class AgentSpec:
    label: str
    project_path: str
    global_path: str | None
    kind: str  # "file" (we own it) or "block" (shared file: managed block)
    render: Callable[[str], str]


def _q(text: str) -> str:
    """Quote for YAML front matter (the description contains a colon)."""
    return json.dumps(text)


def _claude(body: str) -> str:
    return f"---\nname: hoppers\ndescription: {_q(DESCRIPTION)}\n---\n<!-- {MARK} -->\n\n# Building with Hoppers\n\n{body}"


def _cursor(body: str) -> str:
    return (
        f'---\ndescription: {_q(DESCRIPTION)}\nglobs: "**/*.py"\nalwaysApply: false\n---\n'
        f"<!-- {MARK} -->\n\n# Building with Hoppers\n\n{body}"
    )


def _windsurf(body: str) -> str:
    return f"---\ntrigger: model_decision\ndescription: {_q(DESCRIPTION)}\n---\n<!-- {MARK} -->\n\n# Building with Hoppers\n\n{body}"


def _block(body: str) -> str:
    return f"{BEGIN}\n## Building with Hoppers\n\n{body.rstrip()}\n{END}\n"


AGENTS: dict[str, AgentSpec] = {
    "claude-code": AgentSpec("Claude Code", ".claude/skills/hoppers/SKILL.md", ".claude/skills/hoppers/SKILL.md", "file", _claude),
    "cursor": AgentSpec("Cursor", ".cursor/rules/hoppers.mdc", None, "file", _cursor),
    "windsurf": AgentSpec("Windsurf", ".windsurf/rules/hoppers.md", None, "file", _windsurf),
    "codex": AgentSpec("OpenAI Codex", "AGENTS.md", ".codex/AGENTS.md", "block", _block),
    "copilot": AgentSpec("GitHub Copilot", ".github/copilot-instructions.md", None, "block", _block),
    "gemini": AgentSpec("Gemini CLI", "GEMINI.md", ".gemini/GEMINI.md", "block", _block),
}


class InstallError(RuntimeError):
    pass


def target_path(agent: str, *, root: Path, global_: bool) -> Path:
    spec = AGENTS[agent]
    if global_:
        if spec.global_path is None:
            raise InstallError(f"{spec.label} has no user-wide location; install it into a project instead")
        return Path.home() / spec.global_path
    return root / spec.project_path


def _merge_block(existing: str, block: str) -> str:
    pattern = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END) + r"\n?", re.S)
    if pattern.search(existing):
        return pattern.sub(lambda _: block, existing)
    sep = "" if not existing else ("\n" if existing.endswith("\n") else "\n\n")
    return existing + sep + ("\n" if existing else "") + block


def install(agent: str, *, root: Path, global_: bool = False, force: bool = False, dry_run: bool = False) -> str:
    """Install the guide for ``agent`` and return a one-line description of what happened."""
    if agent not in AGENTS:
        raise InstallError(f"unknown agent {agent!r}; choose from {', '.join(AGENTS)}")
    spec = AGENTS[agent]
    path = target_path(agent, root=root, global_=global_)
    content = spec.render(guide_text())
    if spec.kind == "file":
        if path.exists() and MARK not in path.read_text(encoding="utf-8") and not force:
            return f"skipped {path}: exists and was not installed by hoppers (use --force to replace)"
        new = content
    else:
        old = path.read_text(encoding="utf-8") if path.exists() else ""
        new = _merge_block(old, content)
    if path.exists() and path.read_text(encoding="utf-8") == new:
        return f"up to date {path}"
    if not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(new, encoding="utf-8")
    return f"{'would write' if dry_run else 'wrote'} {path}"


def uninstall(agent: str, *, root: Path, global_: bool = False, dry_run: bool = False) -> str:
    spec = AGENTS[agent]
    path = target_path(agent, root=root, global_=global_)
    if not path.exists():
        return f"nothing at {path}"
    text = path.read_text(encoding="utf-8")
    if spec.kind == "file":
        if MARK not in text:
            return f"skipped {path}: not installed by hoppers"
        if not dry_run:
            path.unlink()
        return f"{'would remove' if dry_run else 'removed'} {path}"
    pattern = re.compile(r"\n?" + re.escape(BEGIN) + r".*?" + re.escape(END) + r"\n?", re.S)
    if not pattern.search(text):
        return f"nothing to remove in {path}"
    if not dry_run:
        path.write_text(pattern.sub("", text), encoding="utf-8")
    return f"{'would clean' if dry_run else 'cleaned'} {path}"


def _choose() -> list[str]:
    names = list(AGENTS)
    print("Which coding agent do you use?")
    for i, n in enumerate(names, 1):
        print(f"  {i}. {AGENTS[n].label} ({n})")
    print("  a. all of them")
    pick = input("Choice (numbers separated by commas): ").strip().lower()
    if pick == "a":
        return names
    try:
        return [names[int(p) - 1] for p in pick.split(",") if p.strip()]
    except (ValueError, IndexError):
        raise InstallError("not a valid choice") from None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hoppers install skills")
    p.add_argument("--agent", action="append", choices=[*AGENTS, "all"], help="repeat to pick several")
    p.add_argument("--global", dest="global_", action="store_true", help="install for your user instead of this project")
    p.add_argument("--dir", default=".", help="project directory (default: current)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="replace a file that hoppers did not create")
    p.add_argument("--uninstall", action="store_true")
    a = p.parse_args(argv)
    try:
        agents = a.agent
        if not agents:
            if not sys.stdin.isatty():
                raise InstallError(f"pass --agent ({', '.join(AGENTS)}, or all)")
            agents = _choose()
        if "all" in agents:
            agents = list(AGENTS)
        for name in dict.fromkeys(agents):
            try:
                if a.uninstall:
                    print(uninstall(name, root=Path(a.dir), global_=a.global_, dry_run=a.dry_run))
                else:
                    print(install(name, root=Path(a.dir), global_=a.global_, force=a.force, dry_run=a.dry_run))
            except InstallError as e:
                print(f"{name}: {e}", file=sys.stderr)
    except InstallError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
