"""Slack Web API tools and an Events API channel."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Collection

import httpx

from hoppers.integrate._base import (
    Api, Channel, Connector, Inbound, IntegrationError, Secret, WebhookReply, chunks, hmac_hex, safe_equal, truncate,
)


async def _call(api: Api, method: str, **params: Any) -> dict[str, Any]:
    data = await api.post(method, json={k: v for k, v in params.items() if v not in (None, "")})
    if not data.get("ok"):
        raise IntegrationError(f"Slack {method}: {data.get('error', 'unknown error')}")
    return data


def _when(ts: str) -> str:
    try:
        return datetime.fromtimestamp(float(ts), timezone.utc).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return ts


def _fmt(msgs: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"[{_when(m.get('ts', ''))}] {m.get('user') or m.get('username') or 'bot'}: {m.get('text', '')} (ts {m.get('ts')})"
        for m in msgs
    )


class SlackTools(Connector):
    """Slack tools.  *user_token* (xoxp) is only needed for ``slack_search``."""

    name = "slack"

    def __init__(
        self,
        token: str | None = None,
        *,
        user_token: str | None = None,
        allow_send: bool = False,
        recipients: Collection[str] | None = None,
        base_url: str = "https://slack.com/api",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._token = Secret(token, env="SLACK_BOT_TOKEN", what="Slack bot token")
        self._user = Secret(user_token or None, env="SLACK_USER_TOKEN") if user_token else None
        secrets = [self._token] + ([self._user] if self._user else [])
        self._api = Api(base_url, secrets=secrets, headers={"Authorization": f"Bearer {self._token.reveal()}"},
                        transport=transport)
        self.allow_write = allow_send
        self.recipients = recipients

    async def slack_list_channels(self, limit: int = 100) -> str:
        """List channels the bot can see, with their ids."""
        d = await _call(self._api, "conversations.list", limit=min(limit, 200), types="public_channel,private_channel")
        return "\n".join(f"{c['id']}  #{c['name']}" for c in d["channels"]) or "no channels"

    async def slack_read_channel(self, channel: str, limit: int = 20) -> str:
        """Read the latest messages of a channel (by id), newest first."""
        d = await _call(self._api, "conversations.history", channel=channel, limit=min(limit, 100))
        return truncate(_fmt(d["messages"]), 8000) or "no messages"

    async def slack_read_thread(self, channel: str, thread_ts: str, limit: int = 50) -> str:
        """Read all replies in a thread."""
        d = await _call(self._api, "conversations.replies", channel=channel, ts=thread_ts, limit=min(limit, 200))
        return truncate(_fmt(d["messages"]), 8000)

    async def slack_search(self, query: str, count: int = 10) -> str:
        """Search messages across the workspace (needs a user token)."""
        if self._user is None:
            raise PermissionError("slack_search needs SlackTools(user_token=...)")
        r = await self._api.post(
            "search.messages", data={"query": query, "count": min(count, 50)},
            headers={"Authorization": f"Bearer {self._user.reveal()}"},
        )
        if not r.get("ok"):
            raise IntegrationError(f"Slack search.messages: {r.get('error')}")
        hits = r["messages"]["matches"]
        return "\n".join(f"#{h['channel']['name']} {h.get('username')}: {h['text']} (ts {h['ts']})" for h in hits) or "no matches"

    async def slack_post_message(self, channel: str, text: str, thread_ts: str = "") -> str:
        """Post a message to a channel (id), optionally as a reply in a thread."""
        self._check_recipient(channel)
        d = await _call(self._api, "chat.postMessage", channel=channel, text=text, thread_ts=thread_ts)
        return f"posted (ts {d['ts']})"

    async def slack_add_reaction(self, channel: str, ts: str, emoji: str) -> str:
        """React to a message with an emoji name such as thumbsup."""
        self._check_recipient(channel)
        await _call(self._api, "reactions.add", channel=channel, timestamp=ts, name=emoji.strip(":"))
        return "reacted"

    def read_tools(self):
        r = [self.slack_list_channels, self.slack_read_channel, self.slack_read_thread]
        return r + ([self.slack_search] if self._user else [])

    def write_tools(self):
        return [self.slack_post_message, self.slack_add_reaction]


class SlackChannel(Channel):
    """Slack Events API.  Point the app's request URL at ``/integrate/slack``
    and subscribe to ``message.im``, ``message.channels`` or ``app_mention``.

    One Slack thread is one session; a top-level message starts a new thread
    (the bot answers in that thread).  Direct messages stay in one session
    per channel.
    """

    name = "slack"
    max_chars = 3500

    def __init__(
        self,
        token: str | None = None,
        *,
        signing_secret: str | None = None,
        base_url: str = "https://slack.com/api",
        transport: httpx.AsyncBaseTransport | None = None,
        tolerance: float = 300.0,
        thread_replies: bool = True,
    ) -> None:
        self._token = Secret(token, env="SLACK_BOT_TOKEN", what="Slack bot token")
        self._secret = Secret(signing_secret, env="SLACK_SIGNING_SECRET", what="Slack signing secret")
        self._api = Api(base_url, secrets=[self._token, self._secret],
                        headers={"Authorization": f"Bearer {self._token.reveal()}"}, transport=transport)
        self.tolerance = tolerance
        self.thread_replies = thread_replies

    def _verify(self, headers, body: bytes) -> bool:
        h = {k.lower(): v for k, v in headers.items()}
        ts, sig = h.get("x-slack-request-timestamp", ""), h.get("x-slack-signature", "")
        try:
            if abs(time.time() - float(ts)) > self.tolerance:
                return False
        except ValueError:
            return False
        want = "v0=" + hmac_hex(self._secret.reveal(), b"v0:" + ts.encode() + b":" + body)
        return safe_equal(want, sig)

    async def webhook(self, method, query, headers, body) -> WebhookReply:
        if not self._verify(headers, body):
            return WebhookReply(401, "bad signature")
        try:
            payload = json.loads(body)
        except ValueError:
            return WebhookReply(400, "bad json")
        if payload.get("type") == "url_verification":
            return WebhookReply(200, payload.get("challenge", ""))
        ev = payload.get("event") or {}
        if ev.get("type") not in ("message", "app_mention") or ev.get("subtype") or ev.get("bot_id"):
            return WebhookReply(200, "ok")
        text = ev.get("text", "")
        thread = ev.get("thread_ts") or (ev["ts"] if self.thread_replies and ev.get("channel_type") != "im" else "")
        chat = f"{ev['channel']}/{thread}" if thread else ev["channel"]
        m = Inbound("slack", chat, ev.get("user", ""), text, message_id=payload.get("event_id") or ev["ts"], raw=payload)
        return WebhookReply(200, "ok", messages=[m])

    async def send(self, chat_id: str, text: str) -> None:
        channel, _, thread = chat_id.partition("/")
        for part in chunks(text, self.max_chars):
            await _call(self._api, "chat.postMessage", channel=channel, text=part, thread_ts=thread)
