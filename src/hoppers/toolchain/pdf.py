"""Markdown to PDF, and PDF text extraction.

Needs the ``pdf`` extra: ``pip install 'hoppers[pdf]'``
(markdown-it-py, reportlab, pypdf).  All pure Python, no system libraries.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from hoppers.toolchain._common import Sandbox, need, truncate
from hoppers.tools import Tool


def _inline(children: list[Any] | None) -> str:
    """Render inline tokens as reportlab paragraph markup."""
    out: list[str] = []
    for t in children or []:
        k = t.type
        if k == "text":
            out.append(escape(t.content))
        elif k == "code_inline":
            out.append(f'<font face="Courier">{escape(t.content)}</font>')
        elif k in ("strong_open", "strong_close"):
            out.append("<b>" if k.endswith("open") else "</b>")
        elif k in ("em_open", "em_close"):
            out.append("<i>" if k.endswith("open") else "</i>")
        elif k in ("s_open", "s_close"):
            out.append("<strike>" if k.endswith("open") else "</strike>")
        elif k == "link_open":
            out.append(f'<link href="{escape(t.attrGet("href") or "", {chr(34): "&quot;"})}" color="blue">')
        elif k == "link_close":
            out.append("</link>")
        elif k in ("softbreak",):
            out.append(" ")
        elif k == "hardbreak":
            out.append("<br/>")
        elif k == "image":
            out.append(f"[image: {escape(t.content or t.attrGet('src') or '')}]")
        elif k == "html_inline":
            out.append(escape(t.content))
    return "".join(out)


def markdown_to_flowables(markdown: str) -> list[Any]:
    """Convert Markdown text to a list of reportlab flowables."""
    md_mod = need("markdown_it", "pdf")
    rl_styles = need("reportlab.lib.styles", "pdf")
    platypus = need("reportlab.platypus", "pdf")
    colors = need("reportlab.lib.colors", "pdf")

    styles = rl_styles.getSampleStyleSheet()
    Paragraph, Spacer, XPre, HR, Table, TableStyle = (
        platypus.Paragraph, platypus.Spacer, platypus.XPreformatted,
        platypus.HRFlowable, platypus.Table, platypus.TableStyle,
    )
    ParagraphStyle = rl_styles.ParagraphStyle
    code_style = ParagraphStyle(
        "Code", parent=styles["Code"], backColor=colors.whitesmoke, borderPadding=4, leading=11
    )
    quote_style = ParagraphStyle(
        "Quote", parent=styles["BodyText"], leftIndent=18, textColor=colors.HexColor("#555555")
    )
    heading = {i: styles[f"Heading{i}"] for i in range(1, 7)}

    tokens = md_mod.MarkdownIt("commonmark").enable("table").enable("strikethrough").parse(markdown)
    flow: list[Any] = []
    lists: list[dict[str, Any]] = []  # stack of {"ordered": bool, "n": int}
    quote = 0
    i = 0
    while i < len(tokens):
        t = tokens[i]
        k = t.type
        if k == "heading_open":
            level = min(int(t.tag[1]), 6)
            flow.append(Paragraph(_inline(tokens[i + 1].children), heading[level]))
            i += 2
        elif k == "paragraph_open":
            inline = _inline(tokens[i + 1].children)
            if lists:
                ctx = lists[-1]
                bullet = f"{ctx['n']}." if ctx["ordered"] else "•"
                style = ParagraphStyle(
                    "Item", parent=styles["BodyText"], leftIndent=18 * len(lists) + 6,
                    bulletIndent=18 * (len(lists) - 1) + 4, spaceAfter=2,
                )
                flow.append(Paragraph(inline, style, bulletText=bullet))
            else:
                flow.append(Paragraph(inline, quote_style if quote else styles["BodyText"]))
            i += 2
        elif k in ("bullet_list_open", "ordered_list_open"):
            lists.append({"ordered": k.startswith("ordered"), "n": int(t.attrGet("start") or 1) - 1})
        elif k in ("bullet_list_close", "ordered_list_close"):
            lists.pop()
            if not lists:
                flow.append(Spacer(1, 4))
        elif k == "list_item_open":
            lists[-1]["n"] += 1
        elif k == "blockquote_open":
            quote += 1
        elif k == "blockquote_close":
            quote -= 1
        elif k in ("fence", "code_block"):
            flow.append(XPre(escape(t.content.rstrip("\n")), code_style))
            flow.append(Spacer(1, 6))
        elif k == "hr":
            flow.append(HR(width="100%", thickness=0.5, color=colors.grey, spaceBefore=6, spaceAfter=6))
        elif k == "table_open":
            rows: list[list[Any]] = []
            j = i + 1
            while tokens[j].type != "table_close":
                if tokens[j].type == "tr_open":
                    rows.append([])
                elif tokens[j].type in ("th_open", "td_open"):
                    rows[-1].append(Paragraph(_inline(tokens[j + 1].children), styles["BodyText"]))
                j += 1
            tbl = Table(rows, repeatRows=1, hAlign="LEFT")
            tbl.setStyle(
                TableStyle(
                    [
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ]
                )
            )
            flow += [tbl, Spacer(1, 8)]
            i = j
        i += 1
    return flow


def render_pdf(markdown: str, out_path: Path, *, title: str = "", page_size: str = "A4") -> int:
    """Write *markdown* as a PDF at *out_path*. Returns the page count."""
    platypus = need("reportlab.platypus", "pdf")
    pagesizes = need("reportlab.lib.pagesizes", "pdf")
    size = {"A4": pagesizes.A4, "LETTER": pagesizes.LETTER}.get(page_size.upper())
    if size is None:
        raise ValueError("page_size must be 'A4' or 'Letter'")
    flow = markdown_to_flowables(markdown) or [platypus.Spacer(1, 1)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = platypus.SimpleDocTemplate(
        str(out_path), pagesize=size, title=title, leftMargin=54, rightMargin=54, topMargin=54, bottomMargin=54
    )
    doc.build(flow)
    return doc.page  # type: ignore[no-any-return]


def _page_numbers(spec: str, total: int) -> list[int]:
    pages: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        lo, hi = int(a), int(b or a)
        pages += [p for p in range(lo, hi + 1) if 1 <= p <= total]
    return pages


class PdfTools:
    """``markdown_to_pdf`` and ``read_pdf``, for files under a root."""

    def __init__(self, root: str | Path = ".", *, max_chars: int = 20_000) -> None:
        need("markdown_it", "pdf")
        need("reportlab", "pdf")
        need("pypdf", "pdf")
        self.box = Sandbox(root)
        self.max_chars = max_chars

    async def markdown_to_pdf(
        self,
        output: str,
        markdown: str | None = None,
        source: str | None = None,
        title: str = "",
        page_size: str = "A4",
    ) -> str:
        """Create a PDF from Markdown. Give either `markdown` text or `source` (path of a .md file). Supports headings, lists, tables, code, quotes, bold, italic and links."""
        if (markdown is None) == (source is None):
            raise ValueError("give exactly one of markdown or source")
        out = self.box.resolve(output, write=True)
        if out.suffix.lower() != ".pdf":
            raise ValueError("output must end in .pdf")
        src = markdown if markdown is not None else self.box.resolve(source or "").read_text(encoding="utf-8")
        pages = await asyncio.to_thread(render_pdf, src, out, title=title, page_size=page_size)
        return f"Wrote {self.box.rel(out)} ({pages} page{'s' if pages != 1 else ''}, {out.stat().st_size} bytes)"

    async def read_pdf(self, path: str, pages: str = "1-10") -> str:
        """Extract text from a PDF. `pages` is like '1-5' or '1,3,7-9' (1-based)."""
        pypdf = need("pypdf", "pdf")
        p = self.box.resolve(path)

        def work() -> str:
            reader = pypdf.PdfReader(str(p))
            total = len(reader.pages)
            chosen = _page_numbers(pages, total)
            text = "\n\n".join(f"--- page {n} ---\n{reader.pages[n - 1].extract_text() or ''}" for n in chosen)
            return truncate(text, self.max_chars, note="PDF text") + f"\n[{total} pages in file]"

        return await asyncio.to_thread(work)

    def tools(self) -> list[Tool]:
        return [Tool(self.markdown_to_pdf, name="markdown_to_pdf"), Tool(self.read_pdf, name="read_pdf")]
