"""Notion tools."""

from __future__ import annotations

import json
from typing import Any

import httpx

from hoppers.integrate._base import Api, Connector, Secret, truncate


def _title(obj: dict[str, Any]) -> str:
    props = obj.get("properties", {})
    for p in props.values():
        if p.get("type") == "title":
            return "".join(t.get("plain_text", "") for t in p["title"]) or "(untitled)"
    if obj.get("object") == "database":
        return "".join(t.get("plain_text", "") for t in obj.get("title", [])) or "(untitled)"
    return "(untitled)"


def _plain(block: dict[str, Any]) -> str:
    kind = block.get("type", "")
    rich = (block.get(kind) or {}).get("rich_text") or []
    text = "".join(t.get("plain_text", "") for t in rich)
    prefix = {"heading_1": "# ", "heading_2": "## ", "heading_3": "### ", "bulleted_list_item": "- ",
              "numbered_list_item": "1. ", "to_do": "[ ] ", "quote": "> "}.get(kind, "")
    return f"{prefix}{text}" if text else ""


def _paragraphs(text: str) -> list[dict[str, Any]]:
    return [{"object": "block", "type": "paragraph", "paragraph": {"rich_text": [{"type": "text", "text": {"content": p[:2000]}}]}}
            for p in text.split("\n\n") if p.strip()][:90]


class NotionTools(Connector):
    """Notion pages and databases.  Share pages with the integration first, or it sees nothing."""

    name = "notion"

    def __init__(self, token: str | None = None, *, allow_write: bool = False, version: str = "2022-06-28",
                 base_url: str = "https://api.notion.com/v1", transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._token = Secret(token, env="NOTION_TOKEN", what="Notion integration token")
        self._api = Api(base_url, secrets=[self._token], transport=transport,
                        headers={"Authorization": f"Bearer {self._token.reveal()}", "Notion-Version": version})
        self.allow_write = allow_write

    async def notion_search(self, query: str, limit: int = 10) -> str:
        """Search pages and databases shared with the integration."""
        r = await self._api.post("search", json={"query": query, "page_size": min(limit, 50)})
        return "\n".join(f"{o['id']} | {o['object']} | {_title(o)} | {o.get('url', '')}" for o in r["results"]) or "no results"

    async def notion_read_page(self, page_id: str) -> str:
        """Read a page's text content (top-level blocks)."""
        out, cursor = [], None
        for _ in range(5):
            r = await self._api.get(f"blocks/{page_id}/children", params={"page_size": 100, **({"start_cursor": cursor} if cursor else {})})
            out += [t for b in r["results"] if (t := _plain(b))]
            if not r.get("has_more"):
                break
            cursor = r["next_cursor"]
        return truncate("\n".join(out), 30_000) or "(empty page)"

    async def notion_query_database(self, database_id: str, filter_json: str = "", limit: int = 25) -> str:
        """List rows of a database.  *filter_json* is an optional Notion filter object as JSON."""
        body: dict[str, Any] = {"page_size": min(limit, 100)}
        if filter_json:
            body["filter"] = json.loads(filter_json)
        r = await self._api.post(f"databases/{database_id}/query", json=body)
        return "\n".join(f"{o['id']} | {_title(o)} | {o.get('url', '')}" for o in r["results"]) or "no rows"

    async def notion_create_page(self, parent_id: str, title: str, content: str = "", parent_is_database: bool = False) -> str:
        """Create a page under a page (or as a row in a database) with plain-text content."""
        parent = {"database_id": parent_id} if parent_is_database else {"page_id": parent_id}
        props = {"title": {"title": [{"text": {"content": title}}]}}
        r = await self._api.post("pages", json={"parent": parent, "properties": props, "children": _paragraphs(content)})
        return f"created {r['id']} {r.get('url', '')}".strip()

    async def notion_append(self, page_id: str, text: str) -> str:
        """Add paragraphs to the end of a page."""
        await self._api.request("PATCH", f"blocks/{page_id}/children", json={"children": _paragraphs(text)})
        return "appended"

    def read_tools(self):
        return [self.notion_search, self.notion_read_page, self.notion_query_database]

    def write_tools(self):
        return [self.notion_create_page, self.notion_append]
