"""Google Drive and Google Calendar tools (REST, no SDK)."""

from __future__ import annotations

import json
import time
from typing import Any, Collection

import httpx

from hoppers.integrate._base import Api, Connector, IntegrationError, MissingCredential, Secret, truncate

TOKEN_URL = "https://oauth2.googleapis.com/token"


class GoogleAuth:
    """OAuth credentials for Google APIs.

    Pass either a short-lived *access_token*, or a *refresh_token* with
    *client_id* and *client_secret* (read from ``GOOGLE_REFRESH_TOKEN``,
    ``GOOGLE_CLIENT_ID``, ``GOOGLE_CLIENT_SECRET``), which refreshes itself.
    Create them in Google Cloud Console; grant only the scopes you need
    (``drive.readonly`` or ``drive.file``, ``calendar.readonly`` or ``calendar.events``).
    """

    def __init__(self, access_token: str | None = None, *, refresh_token: str | None = None,
                 client_id: str | None = None, client_secret: str | None = None, token_url: str = TOKEN_URL,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        import os
        self._access = Secret(access_token, what="") if access_token else None
        rt = refresh_token or os.environ.get("GOOGLE_REFRESH_TOKEN")
        if self._access is None and not rt:
            raise MissingCredential("give access_token, or refresh_token with client_id and client_secret")
        self._refresh = Secret(rt, what="refresh token") if rt else None
        self._client_id = client_id or os.environ.get("GOOGLE_CLIENT_ID", "")
        self._client_secret = Secret(client_secret, env="GOOGLE_CLIENT_SECRET", what="client secret") if self._refresh else None
        self._expires = float("inf") if self._access and not self._refresh else 0.0
        self._url = token_url
        self._transport = transport

    @property
    def secrets(self) -> list[Secret]:
        return [s for s in (self._access, self._refresh, self._client_secret) if s]

    async def token(self) -> str:
        if self._access is not None and time.time() < self._expires - 60:
            return self._access.reveal()
        assert self._refresh and self._client_secret
        api = Api(self._url, secrets=self.secrets, transport=self._transport)
        try:
            r = await api.post(self._url, data={
                "grant_type": "refresh_token", "refresh_token": self._refresh.reveal(),
                "client_id": self._client_id, "client_secret": self._client_secret.reveal()})
        finally:
            await api.aclose()
        self._access = Secret(r["access_token"])
        self._expires = time.time() + float(r.get("expires_in", 3600))
        return self._access.reveal()


class _Google(Connector):
    def __init__(self, auth: GoogleAuth | str, base_url: str, *, allow_write: bool,
                 transport: httpx.AsyncBaseTransport | None) -> None:
        self.auth = auth if isinstance(auth, GoogleAuth) else GoogleAuth(auth, transport=transport)
        self._api = Api(base_url, secrets=self.auth.secrets, transport=transport)
        self.allow_write = allow_write

    async def _req(self, method: str, path: str, **kw: Any) -> Any:
        h = {"Authorization": f"Bearer {await self.auth.token()}", **kw.pop("headers", {})}
        self._api.secrets = self.auth.secrets  # the token may have just been refreshed
        return await self._api.request(method, path, headers=h, **kw)


class DriveTools(_Google):
    """Google Drive: search, list, read (Docs and Sheets are exported as text), upload."""

    name = "drive"
    EXPORT = {
        "application/vnd.google-apps.document": "text/plain",
        "application/vnd.google-apps.spreadsheet": "text/csv",
        "application/vnd.google-apps.presentation": "text/plain",
    }

    def __init__(self, auth: GoogleAuth | str, *, allow_write: bool = False, max_chars: int = 30_000,
                 base_url: str = "https://www.googleapis.com", transport: httpx.AsyncBaseTransport | None = None) -> None:
        super().__init__(auth, base_url, allow_write=allow_write, transport=transport)
        self.max_chars = max_chars

    @staticmethod
    def _rows(r: dict[str, Any]) -> str:
        return "\n".join(f"{f['id']} | {f['name']} | {f['mimeType']} | {f.get('modifiedTime', '')}" for f in r.get("files", [])) or "no files"

    async def drive_search(self, query: str, limit: int = 20) -> str:
        """Find files whose name or text contains the query."""
        q = query.replace("\\", "\\\\").replace("'", "\\'")
        r = await self._req("GET", "drive/v3/files", params={
            "q": f"(name contains '{q}' or fullText contains '{q}') and trashed = false",
            "pageSize": min(limit, 100), "fields": "files(id,name,mimeType,modifiedTime)"})
        return self._rows(r)

    async def drive_list(self, folder_id: str = "root", limit: int = 50) -> str:
        """List the files in a folder (default: My Drive root)."""
        fid = folder_id.replace("'", "")
        r = await self._req("GET", "drive/v3/files", params={
            "q": f"'{fid}' in parents and trashed = false", "pageSize": min(limit, 200),
            "fields": "files(id,name,mimeType,modifiedTime)"})
        return self._rows(r)

    async def drive_read(self, file_id: str) -> str:
        """Read a file's text.  Docs, Sheets and Slides are exported; binary files are refused."""
        meta = await self._req("GET", f"drive/v3/files/{file_id}", params={"fields": "id,name,mimeType,size"})
        mime = meta["mimeType"]
        if mime in self.EXPORT:
            r = await self._req("GET", f"drive/v3/files/{file_id}/export", params={"mimeType": self.EXPORT[mime]}, raw=True)
        elif mime.startswith("text/") or mime in ("application/json", "application/xml", "application/x-yaml"):
            r = await self._req("GET", f"drive/v3/files/{file_id}", params={"alt": "media"}, raw=True)
        else:
            raise ValueError(f"{meta['name']} is {mime}; only text-like files and Google Docs/Sheets/Slides can be read")
        return f"# {meta['name']}\n{truncate(r.text, self.max_chars)}"

    async def drive_upload(self, name: str, content: str, folder_id: str = "", mime_type: str = "text/plain") -> str:
        """Create a new file from text (never overwrites an existing file)."""
        meta: dict[str, Any] = {"name": name}
        if folder_id:
            meta["parents"] = [folder_id]
        boundary = "hoppers-boundary-7f3a"
        body = (f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n{json.dumps(meta)}\r\n"
                f"--{boundary}\r\nContent-Type: {mime_type}\r\n\r\n{content}\r\n--{boundary}--").encode()
        r = await self._req("POST", "upload/drive/v3/files", params={"uploadType": "multipart", "fields": "id,name,webViewLink"},
                            content=body, headers={"Content-Type": f"multipart/related; boundary={boundary}"})
        return f"uploaded {r['name']} (id {r['id']}) {r.get('webViewLink', '')}".strip()

    def read_tools(self):
        return [self.drive_search, self.drive_list, self.drive_read]

    def write_tools(self):
        return [self.drive_upload]


class CalendarTools(_Google):
    """Google Calendar: list and search events, create events."""

    name = "calendar"

    def __init__(self, auth: GoogleAuth | str, *, calendar_id: str = "primary", allow_write: bool = False,
                 base_url: str = "https://www.googleapis.com/calendar/v3",
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        super().__init__(auth, base_url, allow_write=allow_write, transport=transport)
        self.calendar_id = calendar_id

    async def calendar_list_events(self, time_min: str, time_max: str, query: str = "", limit: int = 25) -> str:
        """List events between two RFC 3339 times (such as 2026-12-07T00:00:00Z), optionally filtered by text."""
        r = await self._req("GET", f"calendars/{self.calendar_id}/events", params={
            "timeMin": time_min, "timeMax": time_max, "singleEvents": "true", "orderBy": "startTime",
            "maxResults": min(limit, 250), **({"q": query} if query else {})})
        out = []
        for e in r.get("items", []):
            start = e["start"].get("dateTime") or e["start"].get("date")
            out.append(f"{e['id']} | {start} | {e.get('summary', '(no title)')} | {e.get('location', '')}")
        return "\n".join(out) or "no events"

    async def calendar_create_event(self, summary: str, start: str, end: str, attendees: str = "",
                                    description: str = "", location: str = "") -> str:
        """Create an event.  Times are RFC 3339 with offset.  *attendees* is comma-separated emails and
        they get invitations."""
        body: dict[str, Any] = {"summary": summary, "start": {"dateTime": start}, "end": {"dateTime": end},
                                "description": description, "location": location}
        mails = [a.strip() for a in attendees.split(",") if a.strip()]
        if mails:
            body["attendees"] = [{"email": a} for a in mails]
        r = await self._req("POST", f"calendars/{self.calendar_id}/events", params={"sendUpdates": "all" if mails else "none"}, json=body)
        return f"created {r['id']} {r.get('htmlLink', '')}".strip()

    def read_tools(self):
        return [self.calendar_list_events]

    def write_tools(self):
        return [self.calendar_create_event]
