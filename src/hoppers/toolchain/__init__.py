"""Built-in tools for Hoppers agents.

Every group is a small class whose ``tools()`` returns ordinary
:class:`hoppers.Tool` objects, so they drop straight into ``App(tools=...)``
or a :class:`~hoppers.ToolRegistry`::

    import hoppers as hop
    from hoppers import toolchain

    tools = toolchain.default_tools("./workspace")           # safe set
    tools += toolchain.ShellTools("./workspace", allow_execution=True).tools()

Groups:

========  ==========================================  ==================
Group     Tools                                       Needs
========  ==========================================  ==================
files     read_file write_file edit_file list_dir     -
          find_files grep (delete_file opt-in)
shell     run_command run_python  (opt-in)            -
web       fetch_url                                   ``[web]`` for selector
http      http_request                                -
search    web_search                                  API key (brave/tavily)
pdf       markdown_to_pdf read_pdf                    ``[pdf]``
data      read_csv csv_stats json_query               -
calc      calculate roll_dice                         -
clock     current_time convert_time add_time          -
kv        kv_set kv_get kv_list kv_delete             -
========  ==========================================  ==================
"""

from __future__ import annotations

from pathlib import Path

from hoppers.tools import Tool
from hoppers.toolchain._common import BlockedURL, MissingExtra, Sandbox
from hoppers.toolchain.calc import CalcTools, safe_eval
from hoppers.toolchain.clock import ClockTools
from hoppers.toolchain.data import DataTools
from hoppers.toolchain.fs import FileTools
from hoppers.toolchain.http import HttpTools, SearchTools
from hoppers.toolchain.kv import KeyValueStore
from hoppers.toolchain.pdf import PdfTools
from hoppers.toolchain.shell import ShellTools
from hoppers.toolchain.web import WebTools


def default_tools(
    root: str | Path = ".",
    *,
    files: bool = True,
    web: bool = True,
    pdf: bool = True,
    data: bool = True,
    calc: bool = True,
    clock: bool = True,
    read_only: bool = False,
) -> list[Tool]:
    """The safe default set: no shell, no arbitrary API calls, no search key needed.

    Shell, ``http_request``, ``web_search`` and the key-value store are
    left out because each needs a decision from you (see their classes).
    The PDF tools are skipped when the ``pdf`` extra is not installed.
    """
    out: list[Tool] = []
    if files:
        out += FileTools(root, read_only=read_only).tools()
    if web:
        out += WebTools().tools()
    if pdf and not read_only:
        try:
            out += PdfTools(root).tools()
        except MissingExtra:
            pass
    if data:
        out += DataTools(root).tools()
    if calc:
        out += CalcTools().tools()
    if clock:
        out += ClockTools().tools()
    return out


__all__ = [
    "BlockedURL",
    "CalcTools",
    "ClockTools",
    "DataTools",
    "FileTools",
    "HttpTools",
    "KeyValueStore",
    "MissingExtra",
    "PdfTools",
    "Sandbox",
    "SearchTools",
    "ShellTools",
    "WebTools",
    "default_tools",
    "safe_eval",
]
