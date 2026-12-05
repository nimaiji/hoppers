"""Tests for hoppers.integrate.  Every service is a mock transport; nothing here talks to a real account."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import time
from email.message import EmailMessage

import httpx
import pytest

import hoppers as hop
from hoppers import integrate as ig
from hoppers.integrate._base import chunks, scrub
from tests.fakes import FakeChatModel, ai


def mock(responder):
    """Transport that records requests and answers with responder(request) -> (status, json | str)."""
    calls: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        status, body = responder(req)
        if isinstance(body, str):
            return httpx.Response(status, text=body)
        return httpx.Response(status, json=body)

    t = httpx.MockTransport(handler)
    t.calls = calls  # type: ignore[attr-defined]
    return t


def by_name(tools):
    return {t.name: t for t in tools}


def body(req: httpx.Request):
    return json.loads(req.content)


# -- base --------------------------------------------------------------------


def test_secret_hides_and_env(monkeypatch):
    s = ig.Secret("tok-12345")
    assert "12345" not in repr(s) and "12345" not in str(s)
    monkeypatch.setenv("X_TOKEN", "from-env")
    assert ig.Secret(None, env="X_TOKEN").reveal() == "from-env"
    with pytest.raises(ig.MissingCredential, match="X_NOPE"):
        ig.Secret(None, env="X_NOPE")
    assert scrub("bad tok-12345 here", [s]) == "bad *** here"


def test_chunks_prefers_line_breaks():
    parts = chunks("aaa\nbbb\nccc", 5)
    assert parts == ["aaa", "bbb", "ccc"]
    assert chunks("x" * 10, 4) == ["xxxx", "xxxx", "xx"]


async def test_error_never_contains_token():
    t = mock(lambda r: (401, {"ok": False, "description": "Unauthorized"}))
    tg = ig.TelegramTools("123456:SECRETSECRET", allow_send=True, transport=t)
    with pytest.raises(ig.IntegrationError) as e:
        await by_name(tg.tools())["telegram_send_message"].run({"chat_id": "1", "text": "hi"})
    assert "SECRETSECRET" not in str(e.value)


async def test_write_tools_are_opt_in():
    t = mock(lambda r: (200, {"ok": True, "result": {}}))
    off = by_name(ig.TelegramTools("123456:abcdef", transport=t).tools())
    assert "telegram_send_message" not in off and "telegram_read_updates" in off
    on = by_name(ig.TelegramTools("123456:abcdef", allow_send=True, transport=t).tools())
    assert "telegram_send_message" in on


async def test_recipient_allowlist():
    t = mock(lambda r: (200, {"ok": True, "result": {"message_id": 7}}))
    tools = by_name(ig.TelegramTools("123456:abcdef", allow_send=True, recipients=["42"], transport=t).tools())
    assert "sent" in await tools["telegram_send_message"].run({"chat_id": "42", "text": "hi"})
    with pytest.raises(PermissionError):
        await tools["telegram_send_message"].run({"chat_id": "99", "text": "hi"})
    assert len(t.calls) == 1


# -- telegram ----------------------------------------------------------------


async def test_telegram_send_and_read():
    def r(req):
        if req.url.path.endswith("/getUpdates"):
            return 200, {"ok": True, "result": [{"update_id": 5, "message": {"message_id": 1, "chat": {"id": 42}, "from": {"username": "al"}, "text": "yo"}}]}
        return 200, {"ok": True, "result": {"message_id": 9}}

    t = mock(r)
    tools = by_name(ig.TelegramTools("123456:abcdef", allow_send=True, transport=t).tools())
    assert "[chat 42] al: yo" in await tools["telegram_read_updates"].run({})
    await tools["telegram_read_updates"].run({})
    assert body(t.calls[1])["offset"] == 6
    await tools["telegram_send_message"].run({"chat_id": "42", "text": "x" * 5000})
    sends = [c for c in t.calls if c.url.path.endswith("sendMessage")]
    assert len(sends) == 2 and all(len(body(c)["text"]) <= 4096 for c in sends)


async def test_telegram_channel_webhook_secret_and_parse():
    ch = ig.TelegramChannel("123456:abcdef", secret_token="s3cret", transport=mock(lambda r: (200, {"ok": True, "result": []})))
    upd = json.dumps({"update_id": 1, "message": {"message_id": 3, "chat": {"id": 42}, "from": {"username": "al"}, "text": "hi"}}).encode()
    bad = await ch.webhook("POST", {}, {"X-Telegram-Bot-Api-Secret-Token": "nope"}, upd)
    assert bad.status == 401 and not bad.messages
    ok = await ch.webhook("POST", {}, {"x-telegram-bot-api-secret-token": "s3cret"}, upd)
    assert ok.messages[0].chat_id == "42" and ok.messages[0].text == "hi" and ok.messages[0].sender == "al"
    junk = await ch.webhook("POST", {}, {"x-telegram-bot-api-secret-token": "s3cret"}, b"{not json")
    assert junk.status == 400


async def test_telegram_poll_advances_offset():
    seen = []

    def r(req):
        seen.append(body(req))
        return 200, {"ok": True, "result": [{"update_id": 10, "message": {"message_id": 1, "chat": {"id": 1}, "from": {"id": 2}, "text": "a"}}]}

    ch = ig.TelegramChannel("123456:abcdef", transport=mock(r))
    assert [m.text for m in await ch.poll()] == ["a"]
    await ch.poll()
    assert seen[1]["offset"] == 11


# -- slack -------------------------------------------------------------------


def slack_sign(secret, body_bytes, ts=None):
    ts = str(int(ts or time.time()))
    sig = "v0=" + hmac.new(secret.encode(), b"v0:" + ts.encode() + b":" + body_bytes, hashlib.sha256).hexdigest()
    return {"X-Slack-Request-Timestamp": ts, "X-Slack-Signature": sig}


async def test_slack_tools():
    def r(req):
        p = req.url.path
        if p.endswith("conversations.list"):
            return 200, {"ok": True, "channels": [{"id": "C1", "name": "general"}]}
        if p.endswith("conversations.history"):
            return 200, {"ok": True, "messages": [{"ts": "1700000000.1", "user": "U1", "text": "hello"}]}
        if p.endswith("chat.postMessage"):
            return 200, {"ok": True, "ts": "1.2"}
        return 200, {"ok": False, "error": "channel_not_found"}

    t = mock(r)
    tools = by_name(ig.SlackTools("xoxb-token-1", allow_send=True, transport=t).tools())
    assert "slack_search" not in tools
    assert "#general" in await tools["slack_list_channels"].run({})
    assert "hello" in await tools["slack_read_channel"].run({"channel": "C1"})
    assert "posted" in await tools["slack_post_message"].run({"channel": "C1", "text": "hi", "thread_ts": "1.0"})
    assert body(t.calls[-1])["thread_ts"] == "1.0"
    with pytest.raises(ig.IntegrationError, match="channel_not_found"):
        await tools["slack_read_thread"].run({"channel": "C9", "thread_ts": "1"})
    assert "authorization" in {k.lower() for k in t.calls[0].headers}


async def test_slack_channel_signature_challenge_and_events():
    ch = ig.SlackChannel("xoxb-token-1", signing_secret="sign-me")
    chal = json.dumps({"type": "url_verification", "challenge": "abc"}).encode()
    assert (await ch.webhook("POST", {}, slack_sign("sign-me", chal), chal)).body == "abc"
    assert (await ch.webhook("POST", {}, slack_sign("wrong", chal), chal)).status == 401
    assert (await ch.webhook("POST", {}, slack_sign("sign-me", chal, ts=time.time() - 3600), chal)).status == 401

    ev = {"type": "event_callback", "event_id": "Ev1", "event": {"type": "message", "channel": "C1", "user": "U1", "text": "hi", "ts": "10.5"}}
    raw = json.dumps(ev).encode()
    reply = await ch.webhook("POST", {}, slack_sign("sign-me", raw), raw)
    assert reply.messages[0].chat_id == "C1/10.5" and reply.messages[0].message_id == "Ev1"
    bot = json.dumps({"event": {**ev["event"], "bot_id": "B1"}}).encode()
    assert (await ch.webhook("POST", {}, slack_sign("sign-me", bot), bot)).messages == []
    dm = json.dumps({"event": {**ev["event"], "channel_type": "im"}}).encode()
    assert (await ch.webhook("POST", {}, slack_sign("sign-me", dm), dm)).messages[0].chat_id == "C1"


async def test_slack_send_threads():
    t = mock(lambda r: (200, {"ok": True, "ts": "1"}))
    ch = ig.SlackChannel("xoxb-token-1", signing_secret="s", transport=t)
    await ch.send("C1/10.5", "answer")
    assert body(t.calls[0]) == {"channel": "C1", "text": "answer", "thread_ts": "10.5"}


# -- email -------------------------------------------------------------------


def raw_mail(frm="Bob <bob@x.com>", subject="Hello", text="the body", extra=None):
    m = EmailMessage()
    m["From"], m["To"], m["Subject"], m["Date"], m["Message-ID"] = frm, "me@x.com", subject, "Sat, 5 Dec 2026 10:00:00 +0000", "<id1@x.com>"
    for k, v in (extra or {}).items():
        m[k] = v
    m.set_content(text)
    return m.as_bytes()


class FakeImap:
    def __init__(self, mails: dict[str, bytes], unseen=()):
        self.mails, self.unseen, self.stored, self.loggedout = mails, set(unseen), [], False

    def select(self, folder, readonly=False):
        return "OK", [b""]

    def uid(self, cmd, *a):
        if cmd == "search":
            crit = a[1]
            ids = sorted(self.unseen) if crit == "UNSEEN" else sorted(self.mails)
            return "OK", [" ".join(ids).encode()]
        if cmd == "fetch":
            return "OK", [(b"1 (BODY[] {n}", self.mails[a[0]]), b")"]
        if cmd == "store":
            self.stored.append(a[0])
            self.unseen.discard(a[0])
            return "OK", [b""]

    def logout(self):
        self.loggedout = True


class FakeSmtp:
    sent: list[EmailMessage]

    def __init__(self):
        self.sent = []

    def send_message(self, m):
        self.sent.append(m)

    def quit(self):
        pass


def test_email_tools_read_and_send():
    imap, smtp = FakeImap({"1": raw_mail(), "2": raw_mail(subject="Second")}), FakeSmtp()
    et = ig.EmailTools("me@x.com", "pw", allow_send=True, recipients=["@x.com", "ok@y.com"],
                       imap_factory=lambda: imap, smtp_factory=lambda: smtp)
    t = by_name(et.tools())
    listing = asyncio.run(t["email_list"].run({}))
    assert listing.splitlines()[0].startswith("uid 2") and "Second" in listing
    assert "the body" in asyncio.run(t["email_read"].run({"uid": "1"}))
    assert "uid 1" in asyncio.run(t["email_search"].run({"query": 'a"b'}))
    asyncio.run(t["email_send"].run({"to": "ok@y.com", "subject": "Hi", "body": "text"}))
    assert smtp.sent[0]["To"] == "ok@y.com" and smtp.sent[0]["From"] == "me@x.com"
    with pytest.raises(PermissionError):
        asyncio.run(t["email_send"].run({"to": "evil@z.com", "subject": "s", "body": "b"}))
    with pytest.raises(PermissionError):
        asyncio.run(t["email_send"].run({"to": "ok@y.com", "cc": "evil@z.com", "subject": "s", "body": "b"}))
    with pytest.raises(ValueError):  # header injection is refused by the email package
        asyncio.run(t["email_send"].run({"to": "ok@y.com", "subject": "s\nBcc: evil@z.com", "body": "b"}))
    assert len(smtp.sent) == 1 and imap.loggedout


async def test_email_channel_polls_replies_and_skips_automatic():
    imap = FakeImap({"1": raw_mail(), "2": raw_mail(frm="me@x.com"), "3": raw_mail(extra={"Auto-Submitted": "auto-generated"})},
                    unseen=["1", "2", "3"])
    smtp = FakeSmtp()
    ch = ig.EmailChannel("me@x.com", "pw", imap_factory=lambda: imap, smtp_factory=lambda: smtp)
    msgs = await ch.poll()
    assert [m.chat_id for m in msgs] == ["bob@x.com"] and "the body" in msgs[0].text
    assert sorted(imap.stored) == ["1", "2", "3"] and await ch.poll() == []
    await ch.send("bob@x.com", "reply")
    out = smtp.sent[0]
    assert out["Subject"] == "Re: Hello" and out["In-Reply-To"] == "<id1@x.com>" and out["Auto-Submitted"] == "auto-replied"


# -- meta --------------------------------------------------------------------


def meta_sig(secret, raw):
    return {"X-Hub-Signature-256": "sha256=" + hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()}


async def test_whatsapp_tools_and_channel():
    t = mock(lambda r: (200, {"messages": [{"id": "wamid.1"}]}))
    wt = by_name(ig.WhatsAppTools("tok-abcdef", "PN1", allow_send=True, transport=t).tools())
    await wt["whatsapp_send_text"].run({"to": "15551234567", "text": "hi"})
    assert t.calls[0].url.path.endswith("/PN1/messages") and body(t.calls[0])["text"]["body"] == "hi"
    await wt["whatsapp_send_template"].run({"to": "1555", "template": "hello", "params": "a|b"})
    assert [p["text"] for p in body(t.calls[1])["template"]["components"][0]["parameters"]] == ["a", "b"]

    ch = ig.WhatsAppChannel("tok-abcdef", "PN1", app_secret="appsecret", verify_token="vt", transport=t)
    assert (await ch.webhook("GET", {"hub.mode": "subscribe", "hub.verify_token": "vt", "hub.challenge": "42"}, {}, b"")).body == "42"
    assert (await ch.webhook("GET", {"hub.mode": "subscribe", "hub.verify_token": "no", "hub.challenge": "42"}, {}, b"")).status == 403
    payload = {"entry": [{"changes": [{"value": {"metadata": {"phone_number_id": "PN1"}, "contacts": [{"wa_id": "1555", "profile": {"name": "Al"}}],
                                              "messages": [{"from": "1555", "id": "wamid.9", "type": "text", "text": {"body": "hey"}},
                                                           {"from": "1555", "id": "wamid.10", "type": "image"}]}}]}]}
    raw = json.dumps(payload).encode()
    assert (await ch.webhook("POST", {}, {"x-hub-signature-256": "sha256=00"}, raw)).status == 401
    reply = await ch.webhook("POST", {}, meta_sig("appsecret", raw), raw)
    assert [(m.chat_id, m.text) for m in reply.messages] == [("1555", "hey")]
    await ch.send("1555", "answer")
    assert body(t.calls[-1])["to"] == "1555"


async def test_instagram_tools_and_channel():
    def r(req):
        if req.url.path.endswith("/media"):
            return 200, {"data": [{"id": "m1", "caption": "pic", "media_type": "IMAGE", "like_count": 3, "comments_count": 1, "permalink": "u"}]}
        if req.url.path.endswith("/comments"):
            return 200, {"data": [{"id": "c1", "text": "nice", "username": "fan"}]}
        return 200, {"id": "x", "message_id": "mid1"}

    t = mock(r)
    it = by_name(ig.InstagramTools("tok-abcdef", "IG1", allow_send=True, transport=t).tools())
    assert "likes 3" in await it["instagram_list_media"].run({})
    assert "@fan: nice" in await it["instagram_list_comments"].run({"media_id": "m1"})
    await it["instagram_send_dm"].run({"recipient_id": "U1", "text": "hi"})
    assert body(t.calls[-1])["recipient"] == {"id": "U1"}
    await it["instagram_reply_to_comment"].run({"comment_id": "c1", "text": "thanks"})
    assert t.calls[-1].url.params["message"] == "thanks"

    ch = ig.InstagramChannel("tok-abcdef", "IG1", app_secret="appsecret", verify_token="vt", transport=t)
    payload = {"entry": [{"messaging": [{"sender": {"id": "U1"}, "message": {"mid": "m", "text": "hello"}},
                                        {"sender": {"id": "IG1"}, "message": {"mid": "e", "text": "echo", "is_echo": True}}]}]}
    raw = json.dumps(payload).encode()
    assert [m.text for m in (await ch.webhook("POST", {}, meta_sig("appsecret", raw), raw)).messages] == ["hello"]
    assert (await ch.webhook("POST", {}, {}, raw)).status == 401


# -- google ------------------------------------------------------------------


async def test_drive_tools():
    def r(req):
        p = req.url.path
        if p.endswith("/files") and req.method == "GET":
            return 200, {"files": [{"id": "f1", "name": "Plan", "mimeType": "application/vnd.google-apps.document", "modifiedTime": "t"}]}
        if p.endswith("/export"):
            return 200, "exported text"
        if p.endswith("/f2"):
            return 200, {"id": "f2", "name": "pic.png", "mimeType": "image/png"}
        if p.endswith("/f1"):
            return 200, {"id": "f1", "name": "Plan", "mimeType": "application/vnd.google-apps.document"}
        if "upload" in p:
            return 200, {"id": "n1", "name": "new.txt", "webViewLink": "link"}
        return 404, "no"

    t = mock(r)
    d = by_name(ig.DriveTools("ya29.token", allow_write=True, transport=t).tools())
    assert "f1 | Plan" in await d["drive_search"].run({"query": "it's"})
    assert "\\'" in t.calls[0].url.params["q"]  # quote escaped
    assert t.calls[0].headers["authorization"] == "Bearer ya29.token"
    assert "exported text" in await d["drive_read"].run({"file_id": "f1"})
    with pytest.raises(ValueError, match="image/png"):
        await d["drive_read"].run({"file_id": "f2"})
    assert "id n1" in await d["drive_upload"].run({"name": "new.txt", "content": "hello", "folder_id": "F"})
    up = t.calls[-1]
    assert up.headers["content-type"].startswith("multipart/related") and b'"parents": ["F"]' in up.content and b"hello" in up.content
    assert "drive_upload" not in by_name(ig.DriveTools("ya29.token", transport=t).tools())


async def test_google_refresh_token_flow():
    state = {"refreshes": 0}

    def r(req):
        if "oauth2" in req.url.host:
            state["refreshes"] += 1
            assert b"refresh_token=r-token" in req.content
            return 200, {"access_token": "fresh", "expires_in": 3600}
        assert req.headers["authorization"] == "Bearer fresh"
        return 200, {"files": []}

    t = mock(r)
    auth = ig.GoogleAuth(refresh_token="r-token", client_id="cid", client_secret="csec", transport=t)
    d = by_name(ig.DriveTools(auth, transport=t).tools())
    await d["drive_list"].run({})
    await d["drive_list"].run({})
    assert state["refreshes"] == 1
    with pytest.raises(ig.MissingCredential):
        ig.GoogleAuth()


async def test_calendar_tools():
    def r(req):
        if req.method == "GET":
            return 200, {"items": [{"id": "e1", "start": {"dateTime": "2026-12-07T09:00:00Z"}, "summary": "Standup"}]}
        return 200, {"id": "e2", "htmlLink": "link"}

    t = mock(r)
    c = by_name(ig.CalendarTools("ya29.token", allow_write=True, transport=t).tools())
    assert "Standup" in await c["calendar_list_events"].run({"time_min": "a", "time_max": "b"})
    await c["calendar_create_event"].run({"summary": "Lunch", "start": "s", "end": "e", "attendees": "a@x.com, b@x.com"})
    post = t.calls[-1]
    assert [a["email"] for a in body(post)["attendees"]] == ["a@x.com", "b@x.com"] and post.url.params["sendUpdates"] == "all"


# -- discord / twilio / notion -----------------------------------------------


async def test_discord_tools_and_poll():
    msgs = {"calls": 0}

    def r(req):
        if req.method == "POST":
            return 200, {"id": "9"}
        if req.url.path.endswith("/guilds/G/channels"):
            return 200, [{"id": "C1", "name": "chat", "type": 0}, {"id": "V1", "name": "voice", "type": 2}]
        if "after" in req.url.params:
            return 200, [{"id": "12", "author": {"id": "u", "username": "al"}, "content": "hi", "timestamp": "2026-12-05T10:00:00"},
                         {"id": "13", "author": {"id": "b", "bot": True}, "content": "bot", "timestamp": "t"}]
        return 200, [{"id": "11", "author": {"id": "u", "username": "al"}, "content": "old", "timestamp": "2026-12-05T09:00:00"}]

    t = mock(r)
    d = by_name(ig.DiscordTools("bot-token-1", allow_send=True, transport=t).tools())
    out = await d["discord_list_channels"].run({"guild_id": "G"})
    assert "#chat" in out and "voice" not in out
    assert "al: old" in await d["discord_read_messages"].run({"channel_id": "C1"})
    await d["discord_send_message"].run({"channel_id": "C1", "content": "yo"})
    assert body(t.calls[-1])["allowed_mentions"] == {"parse": []}
    assert t.calls[0].headers["authorization"] == "Bot bot-token-1"

    ch = ig.DiscordChannel("bot-token-1", ["C1"], transport=t)
    assert await ch.poll() == []  # first look skips history
    got = await ch.poll()
    assert [(m.chat_id, m.text) for m in got] == [("C1", "hi")]
    with pytest.raises(ValueError):
        ig.DiscordChannel("bot-token-1", [])


def twilio_sig(token, url, form):
    data = url + "".join(k + v for k, v in sorted(form.items()))
    return {"X-Twilio-Signature": base64.b64encode(hmac.new(token.encode(), data.encode(), hashlib.sha1).digest()).decode()}


async def test_twilio_tools_and_channel():
    t = mock(lambda r: (200, {"sid": "SM1", "status": "queued", "messages": [{"date_sent": "d", "direction": "inbound", "from": "+1", "to": "+2", "body": "yo"}]}))
    tw = by_name(ig.TwilioTools("AC123", "auth-token-1", "+15550001111", allow_send=True, transport=t).tools())
    assert "yo" in await tw["sms_list"].run({})
    await tw["sms_send"].run({"to": "+15552223333", "body": "hi"})
    assert b"To=%2B15552223333" in t.calls[-1].content and t.calls[-1].url.path == "/2010-04-01/Accounts/AC123/Messages.json"
    assert t.calls[-1].headers["authorization"].startswith("Basic ")

    url = "https://example.com/integrate/sms"
    ch = ig.TwilioChannel(url, "AC123", "auth-token-1", "+15550001111", transport=t)
    form = {"From": "+15552223333", "Body": "hello", "MessageSid": "SM9"}
    raw = "&".join(f"{k}={v.replace('+', '%2B')}" for k, v in form.items()).encode()
    ok = await ch.webhook("POST", {}, twilio_sig("auth-token-1", url, form), raw)
    assert ok.messages[0].text == "hello" and ok.messages[0].chat_id == "+15552223333" and ok.content_type == "text/xml"
    assert (await ch.webhook("POST", {}, twilio_sig("other", url, form), raw)).status == 403


async def test_notion_tools():
    def r(req):
        p = req.url.path
        if p.endswith("/search"):
            return 200, {"results": [{"id": "p1", "object": "page", "url": "u", "properties": {"Name": {"type": "title", "title": [{"plain_text": "Roadmap"}]}}}]}
        if "/children" in p and req.method == "GET":
            return 200, {"results": [{"type": "heading_1", "heading_1": {"rich_text": [{"plain_text": "Title"}]}},
                                     {"type": "paragraph", "paragraph": {"rich_text": [{"plain_text": "Body text"}]}}], "has_more": False}
        return 200, {"id": "n1", "url": "u"}

    t = mock(r)
    n = by_name(ig.NotionTools("secret_abc123", allow_write=True, transport=t).tools())
    assert "Roadmap" in await n["notion_search"].run({"query": "road"})
    assert await n["notion_read_page"].run({"page_id": "p1"}) == "# Title\nBody text"
    await n["notion_create_page"].run({"parent_id": "p1", "title": "New", "content": "one\n\ntwo"})
    assert len(body(t.calls[-1])["children"]) == 2
    await n["notion_append"].run({"page_id": "p1", "text": "more"})
    assert t.calls[-1].method == "PATCH" and t.calls[0].headers["notion-version"]


# -- router ------------------------------------------------------------------


class MemoryChannel(ig.Channel):
    name = "mem"

    def __init__(self):
        self.sent: list[tuple[str, str]] = []
        self.queue: list[ig.Inbound] = []

    async def webhook(self, method, query, headers, body):
        d = json.loads(body)
        return ig.WebhookReply(200, "ok", messages=[ig.Inbound("mem", d["chat"], d["from"], d["text"], d.get("id", ""))])

    async def poll(self):
        out, self.queue = self.queue, []
        return out

    async def send(self, chat_id, text):
        self.sent.append((chat_id, text))


def make_app(*replies):
    return hop.App({"npc": hop.Agent("Be brief.", llm=FakeChatModel(responses=[ai(r) for r in replies]))})


def test_router_requires_allow_list():
    with pytest.raises(ValueError, match="allow"):
        ig.Router(make_app("x"), [MemoryChannel()])
    ig.Router(make_app("x"), [MemoryChannel()], open=True)


async def test_router_runs_turn_and_replies_per_chat():
    app, ch = make_app("one", "two", "three"), MemoryChannel()
    async with app:
        r = ig.Router(app, [ch], allow={"mem": ["alice"]})
        assert await r.handle(ig.Inbound("mem", "c1", "alice", "hi")) == "one"
        assert await r.handle(ig.Inbound("mem", "c1", "alice", "again")) == "two"
        assert await r.handle(ig.Inbound("mem", "c2", "alice", "other")) == "three"
        assert ch.sent == [("c1", "one"), ("c1", "two"), ("c2", "three")]
        assert set(r._sessions) == {"mem:c1", "mem:c2"}
        assert len(r._sessions["mem:c1"].history) >= 4  # same chat keeps its history


async def test_router_policy_dedupe_and_rate_limit():
    app, ch = make_app("a", "b", "c"), MemoryChannel()
    async with app:
        r = ig.Router(app, [ch], allow={"mem": ["@Alice", "vip-chat"]}, max_per_minute=2)
        assert await r.handle(ig.Inbound("mem", "c1", "mallory", "let me in")) is None  # not allowed
        assert await r.handle(ig.Inbound("mem", "c1", "alice", "hi", "m1")) == "a"      # case and @ ignored
        assert await r.handle(ig.Inbound("mem", "c1", "alice", "hi", "m1")) is None      # duplicate delivery
        assert await r.handle(ig.Inbound("mem", "c1", "alice", "   ")) is None           # blank
        assert await r.handle(ig.Inbound("mem", "vip-chat", "anyone", "hello")) == "b"   # allowed by chat id
        assert await r.handle(ig.Inbound("mem", "c1", "alice", "two")) == "c"
        assert await r.handle(ig.Inbound("mem", "c1", "alice", "three")) is None         # over 2 per minute
        assert len(ch.sent) == 3


async def test_router_error_reply_and_wildcard():
    class Boom(hop.App):
        async def submit(self, session, text):
            raise RuntimeError("model down")

    app = Boom({"npc": hop.Agent("x", llm=FakeChatModel(responses=[]))})
    ch = MemoryChannel()
    r = ig.Router(app, [ch], allow={"mem": "*"}, error_reply="oops")
    assert await r.handle(ig.Inbound("mem", "c", "anyone", "hi")) is None
    assert ch.sent == [("c", "oops")]


async def test_router_serializes_one_chat_and_polls():
    app, ch = make_app("1", "2"), MemoryChannel()
    async with app:
        r = ig.Router(app, [ch], open=True)
        ch.queue = [ig.Inbound("mem", "c", "a", "x", "1"), ig.Inbound("mem", "c", "a", "y", "2")]
        ch.poll_interval = 0.01
        r.start()
        for _ in range(100):
            if len(ch.sent) == 2:
                break
            await asyncio.sleep(0.02)
        await r.stop()
        assert ch.sent == [("c", "1"), ("c", "2")]


def test_router_webhook_through_starlette_and_mount():
    from starlette.testclient import TestClient
    from hoppers.serve import create_service

    app, ch = make_app("hi there"), MemoryChannel()
    service = create_service(app)
    r = ig.Router(app, [ch], open=True)
    r.mount(service)
    with TestClient(service) as c:
        assert c.get("/healthz").status_code == 200  # serve routes still work
        resp = c.post("/integrate/mem", json={"chat": "c9", "from": "u", "text": "hello"})
        assert resp.status_code == 200 and resp.text == "ok"
        for _ in range(100):
            if ch.sent:
                break
            time.sleep(0.02)
        assert ch.sent == [("c9", "hi there")]
        assert c.post("/integrate/nope", json={}).status_code == 404


def test_router_standalone_asgi():
    from starlette.testclient import TestClient

    app, ch = make_app("pong"), MemoryChannel()
    r = ig.Router(app, [ch], open=True)
    with TestClient(r.asgi()) as c:
        assert c.get("/healthz").json()["channels"] == ["mem"]
        c.post("/integrate/mem", json={"chat": "c", "from": "u", "text": "ping"})
        for _ in range(100):
            if ch.sent:
                break
            time.sleep(0.02)
        assert ch.sent == [("c", "pong")]


# -- .env, allow lists, setup command ----------------------------------------


def test_env_roundtrip_keeps_other_lines_and_permissions(tmp_path):
    p = tmp_path / ".env"
    p.write_text("# mine\nKEEP=1\nTOKEN=old\n")
    ig.write_env(p, {"TOKEN": "has space # and \"quotes\"", "NEW": "abc"})
    text = p.read_text()
    assert text.startswith("# mine\nKEEP=1\n") and text.count("TOKEN=") == 1
    assert ig.read_env(p) == {"KEEP": "1", "TOKEN": 'has space # and "quotes"', "NEW": "abc"}
    assert (p.stat().st_mode & 0o777) == 0o600
    env: dict[str, str] = {"KEEP": "already"}
    ig.load_env(p, environ=env)
    assert env["KEEP"] == "already" and env["NEW"] == "abc"


def test_allow_from_env():
    got = ig.allow_from_env({"HOPPERS_ALLOW_TELEGRAM": "alice, 98765", "HOPPERS_ALLOW_SMS": "*", "HOPPERS_ALLOW_SLACK": " ", "X": "1"})
    assert got == {"telegram": ["alice", "98765"], "sms": "*"}


def run_cli(argv, answers=(), secrets=()):
    from hoppers.integrate import cli

    a, s, out = iter(answers), iter(secrets), []
    code = cli.main(argv, ask=lambda q: (out.append(q), next(a))[1], ask_secret=lambda q: (out.append(q), next(s))[1],
                    out=out.append)
    return code, "\n".join(out)


def test_add_telegram_asks_secret_without_echo_and_saves(tmp_path):
    env = tmp_path / ".env"
    (tmp_path / ".gitignore").write_text("*.pyc\n")
    code, out = run_cli(["telegram", "--env-file", str(env)], answers=["polling", "alice, 123"], secrets=["123456:ABC-secret"])
    assert code == 0
    saved = ig.read_env(env)
    assert saved == {"TELEGRAM_BOT_TOKEN": "123456:ABC-secret", "TELEGRAM_MODE": "polling", "HOPPERS_ALLOW_TELEGRAM": "alice, 123"}
    assert "ABC-secret" not in out and "TelegramChannel" in out
    assert (env.stat().st_mode & 0o777) == 0o600
    assert ".env" in (tmp_path / ".gitignore").read_text().split()


def test_add_webhook_mode_generates_secret_and_keeps_saved_values(tmp_path):
    env = tmp_path / ".env"
    run_cli(["telegram", "--env-file", str(env)], answers=["webhook", "*"], secrets=["123456:tok", ""])
    first = ig.read_env(env)
    assert first["TELEGRAM_MODE"] == "webhook" and len(first["TELEGRAM_WEBHOOK_SECRET"]) >= 24
    # run again pressing Enter everywhere: nothing changes
    run_cli(["telegram", "--env-file", str(env)], answers=["", "", ""], secrets=["", ""])
    assert ig.read_env(env) == first


def test_menu_list_and_noninteractive(tmp_path):
    env = tmp_path / ".env"
    code, out = run_cli(["--env-file", str(env)], answers=["notion"], secrets=["secret_xyz123"])
    assert code == 0 and ig.read_env(env) == {"NOTION_TOKEN": "secret_xyz123"}
    code, out = run_cli(["list", "--env-file", str(env)])
    assert any(line.startswith("notion") and "configured" in line for line in out.splitlines())
    code, _ = run_cli(["slack", "--env-file", str(env), "--no-input", "--set", "SLACK_BOT_TOKEN=xoxb-1", "--set", "SLACK_SIGNING_SECRET=s",
                       "--set", "HOPPERS_ALLOW_SLACK=*"])
    assert code == 0 and ig.read_env(env)["SLACK_BOT_TOKEN"] == "xoxb-1"
    with pytest.raises(SystemExit):
        run_cli(["discord", "--env-file", str(env), "--no-input"])
    assert run_cli(["nonsense", "--env-file", str(env)])[0] == 2


def test_channels_and_tools_read_settings_from_env(monkeypatch):
    for k, v in {"EMAIL_PROVIDER": "gmail", "EMAIL_USERNAME": "me@gmail.com", "EMAIL_PASSWORD": "pw-1234",
                 "DISCORD_BOT_TOKEN": "bot-token-1", "DISCORD_CHANNEL_IDS": "1, 2", "TELEGRAM_BOT_TOKEN": "123456:abcdef",
                 "TELEGRAM_MODE": "webhook", "TELEGRAM_WEBHOOK_SECRET": "ws", "TWILIO_ACCOUNT_SID": "AC1", "TWILIO_AUTH_TOKEN": "tok-12345",
                 "TWILIO_FROM_NUMBER": "+1555", "TWILIO_PUBLIC_URL": "https://h/integrate/sms"}.items():
        monkeypatch.setenv(k, v)
    assert ig.EmailTools().mb.imap_host == "imap.gmail.com" and ig.EmailChannel().mb.smtp_host == "smtp.gmail.com"
    assert ig.DiscordChannel().channel_ids == ["1", "2"]
    tg = ig.TelegramChannel()
    assert tg.polling is False and tg.secret_token == "ws"
    assert ig.TwilioChannel().public_url == "https://h/integrate/sms"
    r = ig.Router(make_app("x"), [tg], open=True)
    r.start()
    assert r._pollers == []  # webhook mode does not poll
