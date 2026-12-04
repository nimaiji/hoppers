"""Freeze a Hoppers source tree into the run directory.

Specs: ``current`` (the working tree: copied, so later edits cannot change a
run), ``git:<rev>`` (``git archive``), or a directory containing
``hoppers/`` or ``src/hoppers/``.  The result is a directory to put on
PYTHONPATH plus a content hash recorded in the run metadata.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import tarfile
from pathlib import Path

from .env import sha256_files


def repo_root(start: Path | None = None) -> Path:
    p = (start or Path(__file__)).resolve()
    for d in [p, *p.parents]:
        if (d / "src" / "hoppers").is_dir():
            return d
    raise RuntimeError("could not find a repo containing src/hoppers; pass --repo")


def _find_pkg(root: Path) -> Path:
    for cand in (root / "hoppers", root / "src" / "hoppers"):
        if (cand / "__init__.py").exists():
            return cand
    raise FileNotFoundError(f"no hoppers package under {root}")


def snapshot(spec: str, dest: Path, repo: Path) -> dict:
    """Materialise *spec* under ``dest/hoppers`` and return its description."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    if spec in ("current", "working", "."):
        shutil.copytree(_find_pkg(repo), dest / "hoppers", ignore=ignore)
        origin = f"working tree of {repo}"
    elif spec.startswith("git:"):
        rev = spec[4:]
        data = subprocess.run(["git", "archive", rev, "src/hoppers"], cwd=repo,
                              capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            tf.extractall(dest / "_x", filter="data")
        shutil.move(str(dest / "_x" / "src" / "hoppers"), str(dest / "hoppers"))
        shutil.rmtree(dest / "_x")
        origin = f"git {rev}"
    else:
        src = Path(spec).expanduser().resolve()
        shutil.copytree(_find_pkg(src), dest / "hoppers", ignore=ignore)
        origin = f"directory {src}"
    files = [p for p in (dest / "hoppers").rglob("*.py")]
    return {"spec": spec, "origin": origin, "path": str(dest),
            "hash": sha256_files(files, dest / "hoppers"), "n_files": len(files)}
