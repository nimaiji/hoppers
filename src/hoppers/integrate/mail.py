"""Email over IMAP and SMTP (standard library only).  Works with Gmail, Outlook, iCloud and any IMAP host."""

from __future__ import annotations

import imaplib
import smtplib
import ssl
from email import message_from_bytes, policy
from email.message import EmailMessage
from email.utils import getaddresses, parseaddr
from typing import Any, Callable, Collection

from hoppers.integrate._base import Channel, Connector, Inbound, Secret, chunks, truncate

PRESETS = {
    "gmail": ("imap.gmail.com", "smtp.gmail.com"),
    "outlook": ("outlook.office365.com", "smtp.office365.com"),
    "icloud": ("imap.mail.me.com", "smtp.mail.me.com"),
}


class Mailbox:
    """Connection settings and the blocking IMAP/SMTP calls both classes share."""

    def __init__(
        self,
        username: str | None = None,
        password: str | None = None,
        *,
        provider: str | None = None,
        imap_host: str | None = None,
        smtp_host: str | None = None,
        smtp_port: int = 587,
        from_address: str | None = None,
        imap_factory: Callable[[], Any] | None = None,
        smtp_factory: Callable[[], Any] | None = None,
    ) -> None:
        import os

        self.username = username or os.environ.get("EMAIL_USERNAME") or ""
        if not self.username:
            from hoppers.integrate._base import MissingCredential
            raise MissingCredential("missing email username (pass it or set $EMAIL_USERNAME)")
        self._password = Secret(password, env="EMAIL_PASSWORD", what="email password or app password")
        imap, smtp = PRESETS.get(provider or os.environ.get("EMAIL_PROVIDER", ""), (None, None))
        self.imap_host = imap_host or os.environ.get("EMAIL_IMAP_HOST") or imap
        self.smtp_host = smtp_host or os.environ.get("EMAIL_SMTP_HOST") or smtp
        self.smtp_port = smtp_port
        self.from_address = from_address or self.username
        self._imap_factory = imap_factory
        self._smtp_factory = smtp_factory

    def imap(self) -> Any:
        if self._imap_factory:
            return self._imap_factory()
        if not self.imap_host:
            raise ValueError("set imap_host or provider")
        c = imaplib.IMAP4_SSL(self.imap_host, ssl_context=ssl.create_default_context())
        c.login(self.username, self._password.reveal())
        return c

    def send(self, msg: EmailMessage) -> None:
        if self._smtp_factory:
            s = self._smtp_factory()
        else:
            if not self.smtp_host:
                raise ValueError("set smtp_host or provider")
            if self.smtp_port == 465:
                s = smtplib.SMTP_SSL(self.smtp_host, 465, context=ssl.create_default_context(), timeout=30)
            else:
                s = smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=30)
                s.starttls(context=ssl.create_default_context())
            s.login(self.username, self._password.reveal())
        try:
            s.send_message(msg)
        finally:
            s.quit()


def body_of(msg: EmailMessage, limit: int = 20_000) -> str:
    part = msg.get_body(preferencelist=("plain", "html"))
    if part is None:
        return "(no text body)"
    text = part.get_content()
    if part.get_content_type() == "text/html":
        import re
        text = re.sub(r"<(script|style).*?</\1>", "", text, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = " ".join(text.split())
    return truncate(text.strip(), limit)


def _parse(raw: bytes) -> EmailMessage:
    return message_from_bytes(raw, policy=policy.default)  # type: ignore[return-value]


def _summary(uid: str, m: EmailMessage) -> str:
    return f"uid {uid} | {m['Date'] or ''} | from {m['From'] or ''} | {m['Subject'] or '(no subject)'}"


def _fetch(c: Any, uid: str) -> EmailMessage:
    typ, data = c.uid("fetch", uid, "(BODY.PEEK[])")
    for part in data or []:
        if isinstance(part, tuple):
            return _parse(part[1])
    raise LookupError(f"no message with uid {uid}")


def _uids(c: Any, *criteria: str) -> list[str]:
    typ, data = c.uid("search", None, *criteria)
    return (data[0] or b"").decode().split()


def build(mb: Mailbox, to: str, subject: str, body: str, cc: str = "", in_reply_to: str = "") -> EmailMessage:
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = mb.from_address, to, subject
    if cc:
        msg["Cc"] = cc
    if in_reply_to:
        msg["In-Reply-To"] = msg["References"] = in_reply_to
    msg.set_content(body)
    return msg


class EmailTools(Connector):
    """Read and send email.

    ``EmailTools("me@gmail.com", app_password, provider="gmail")`` works with a
    Gmail app password.  *recipients* may hold addresses or ``"@domain.com"``
    entries.
    """

    name = "email"

    def __init__(self, username: str | None = None, password: str | None = None, *, allow_send: bool = False,
                 recipients: Collection[str] | None = None, **mailbox: Any) -> None:
        self.mb = Mailbox(username, password, **mailbox)
        self.allow_write = allow_send
        self.recipients = recipients

    async def aclose(self) -> None:
        return None

    def _check_recipient(self, to: str) -> None:
        if self.recipients is None:
            return
        allowed = {r.lower() for r in self.recipients}
        for _, addr in getaddresses([to]):
            a = addr.lower()
            if a not in allowed and "@" + a.rpartition("@")[2] not in allowed:
                raise PermissionError(f"{addr!r} is not in this connector's allowed recipients")

    def email_list(self, folder: str = "INBOX", limit: int = 10, unread_only: bool = False) -> str:
        """List the newest emails in a folder, with their uids."""
        c = self.mb.imap()
        try:
            c.select(folder, readonly=True)
            uids = _uids(c, "UNSEEN" if unread_only else "ALL")[-min(limit, 50):][::-1]
            return "\n".join(_summary(u, _fetch(c, u)) for u in uids) or "no emails"
        finally:
            c.logout()

    def email_search(self, query: str, folder: str = "INBOX", limit: int = 10) -> str:
        """Search a folder for text in the subject or body."""
        c = self.mb.imap()
        try:
            c.select(folder, readonly=True)
            safe = query.replace('"', "")
            uids = _uids(c, "TEXT", f'"{safe}"')[-min(limit, 50):][::-1]
            return "\n".join(_summary(u, _fetch(c, u)) for u in uids) or "no matches"
        finally:
            c.logout()

    def email_read(self, uid: str, folder: str = "INBOX") -> str:
        """Read one email by uid.  It stays unread."""
        c = self.mb.imap()
        try:
            c.select(folder, readonly=True)
            m = _fetch(c, uid)
            names = [p.get_filename() for p in m.iter_attachments() if p.get_filename()]
            head = f"From: {m['From']}\nTo: {m['To']}\nDate: {m['Date']}\nSubject: {m['Subject']}\n"
            if names:
                head += f"Attachments: {', '.join(names)}\n"
            return f"{head}\n{body_of(m)}"
        finally:
            c.logout()

    def email_send(self, to: str, subject: str, body: str, cc: str = "") -> str:
        """Send a plain-text email."""
        self._check_recipient(", ".join(x for x in (to, cc) if x))
        self.mb.send(build(self.mb, to, subject, body, cc))
        return f"sent to {to}"

    def read_tools(self):
        return [self.email_list, self.email_search, self.email_read]

    def write_tools(self):
        return [self.email_send]


class EmailChannel(Channel):
    """Treat a mailbox as a chat: each sender is one session, replies go by SMTP.

    New unread mail in *folder* is polled and marked read once handed over.
    Mail from the mailbox's own address, and automatic mail (``Auto-Submitted``,
    ``Precedence: bulk``), is ignored so two bots cannot loop.
    """

    name = "email"
    max_chars = 20_000

    def __init__(self, username: str | None = None, password: str | None = None, *, folder: str = "INBOX",
                 poll_interval: float = 30.0, **mailbox: Any) -> None:
        self.mb = Mailbox(username, password, **mailbox)
        self.folder = folder
        self.poll_interval = poll_interval
        self._subject: dict[str, tuple[str, str]] = {}

    async def aclose(self) -> None:
        return None

    def _poll(self) -> list[Inbound]:
        c = self.mb.imap()
        out: list[Inbound] = []
        try:
            c.select(self.folder)
            for uid in _uids(c, "UNSEEN"):
                m = _fetch(c, uid)
                c.uid("store", uid, "+FLAGS", "(\\Seen)")
                sender = parseaddr(m["From"] or "")[1].lower()
                auto = (m["Auto-Submitted"] or "no").lower() != "no" or (m["Precedence"] or "").lower() in ("bulk", "junk", "list")
                if not sender or sender == self.mb.from_address.lower() or auto:
                    continue
                subject = m["Subject"] or ""
                self._subject[sender] = (subject, m["Message-ID"] or "")
                text = f"Subject: {subject}\n\n{body_of(m)}"
                out.append(Inbound("email", sender, sender, text, message_id=m["Message-ID"] or f"uid-{uid}"))
        finally:
            c.logout()
        return out

    async def poll(self) -> list[Inbound]:
        import asyncio
        return await asyncio.to_thread(self._poll)

    async def send(self, chat_id: str, text: str) -> None:
        import asyncio
        subject, mid = self._subject.get(chat_id, ("", ""))
        if subject and not subject.lower().startswith("re:"):
            subject = f"Re: {subject}"
        msg = build(self.mb, chat_id, subject or "Re: your message", text, in_reply_to=mid)
        msg["Auto-Submitted"] = "auto-replied"
        await asyncio.to_thread(self.mb.send, msg)
