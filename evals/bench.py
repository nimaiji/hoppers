#!/usr/bin/env python
"""Launcher: ../.venv/bin/python evals/bench.py run --suite smoke --reps 5"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hopeval.cli import main  # noqa: E402

sys.exit(main())
