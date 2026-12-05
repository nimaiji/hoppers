"""Telegram Bot API: tools and a channel (webhook or long polling)."""

from __future__ import annotations

import json
from typing import Any, Collection, Mapping

import httpx

from hoppers.integrate._base import (
    Api, Channel, Connector, Inbound, IntegrationError, Secret, WebhookReply, chunks, safe_equal, truncate,
)


def _api(token: Secret, base_url: str, transport: httpx.AsyncBaseTransport | None) -> Api:
    return Api(f"{base_url.rstrip('/')}/bot{token.reveal()}", secrets=[token], transport=transport)


async def _call(api: Api, method: str, **payload: Any) -> Any:
    data = await api.post(method, json={k: v for k, v in payload.items() if v is not None})
    if not isinstance(data, dict) or not data.get("ok"):
        raise IntegrationError(f"Telegram {method}: {data.get('description') if isinstance(data, dict) else data}")
    return data["result"]


class TelegramTools(Connector):
    """Telegram tools for agents.

    ``telegram_read_updates`` and the webhook/polling of :class:`TelegramChannel`
    both consume the bot's update queue, so use only one of them per bot.
    """

    name = "telegram"

    def __init__(
        self,
        token: str | None = None,
        *,
        allow_send: bool = False,
        recipients: Collection[str | int] | None = None,
        base_url: str = "https://api.telegram.org",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._token = Secret(token, env="TELEGRAM_BOT_TOKEN", what="Telegram bot token")
        self._api = _api(self._token, base_url, transport)
        self.allow_write = allow_send
        self.recipients = recipients
        self._offset = 0

    async def telegram_whoami(self) -> str:
        """Show the bot's own username and id."""
        me = await _call(self._api, "getMe")
        return f"@{me.get('username')} (id {me.get('id')})"

    async def telegram_read_updates(self, limit: int = 20) -> str:
        """Fetch new messages sent to the bot since the last call."""
        ups = await _call(self._api, "getUpdates", offset=self._offset or None, limit=min(limit, 100), timeout=0)
        lines = []
        for u in ups:
            self._offset = max(self._offset, u["update_id"] + 1)
            m = u.get("message") or {}
            if m.get("text"):
                who = (m.get("from") or {}).get("username") or (m.get("from") or {}).get("id")
                lines.append(f"[chat {m['chat']['id']}] {who}: {m['text']}")
        return truncate("\n".join(lines), 8000) or "no new messages"

    async def telegram_send_message(self, chat_id: str, text: str, reply_to_message_id: int = 0) -> str:
        """Send a text message to a Telegram chat."""
        self._check_recipient(chat_id)
        last = None
        for part in chunks(text, 4096):
            last = await _call(
                self._api, "sendMessage", chat_id=chat_id, text=part,
                reply_to_message_id=reply_to_message_id or None,
            )
            reply_to_message_id = 0
        return f"sent (message id {last['message_id']})"

    def read_tools(self):
        return [self.telegram_whoami, self.telegram_read_updates]

    def write_tools(self):
        return [self.telegram_send_message]


class TelegramChannel(Channel):
    """Telegram as a chat endpoint.

    Webhook mode: register ``https://<host>/integrate/telegram`` with
    Telegram's ``setWebhook``, passing the same *secret_token* given here
    (``set_webhook`` does it).  Polling mode needs no public URL: the router
    calls ``poll`` for you.
    """

    name = "telegram"
    max_chars = 4096

    def __init__(
        self,
        token: str | None = None,
        *,
        secret_token: str | None = None,
        base_url: str = "https://api.telegram.org",
        transport: httpx.AsyncBaseTransport | None = None,
        poll_interval: float = 1.0,
        mode: str | None = None,
    ) -> None:
        import os
        self.mode = mode or os.environ.get("TELEGRAM_MODE", "polling")
        if self.mode not in ("polling", "webhook"):
            raise ValueError("mode must be 'polling' or 'webhook'")
        secret_token = secret_token or os.environ.get("TELEGRAM_WEBHOOK_SECRET") or None
        self._token = Secret(token, env="TELEGRAM_BOT_TOKEN", what="Telegram bot token")
        self._api = _api(self._token, base_url, transport)
        self.secret_token = secret_token
        self.poll_interval = poll_interval
        self._offset = 0

    @staticmethod
    def _parse(update: Mapping[str, Any]) -> Inbound | None:
        m = update.get("message")
        if not m or not m.get("text"):
            return None
        frm = m.get("from") or {}
        return Inbound(
            channel="telegram",
            chat_id=str(m["chat"]["id"]),
            sender=str(frm.get("username") or frm.get("id") or ""),
            text=m["text"],
            message_id=f"{m['chat']['id']}/{m['message_id']}",
            raw=dict(update),
        )

    async def set_webhook(self, url: str) -> None:
        await _call(self._api, "setWebhook", url=url, secret_token=self.secret_token)

    @property
    def polling(self) -> bool:
        return self.mode == "polling"

    async def webhook(self, method, query, headers, body) -> WebhookReply:
        if self.secret_token:
            got = {k.lower(): v for k, v in headers.items()}.get("x-telegram-bot-api-secret-token", "")
            if not safe_equal(got, self.secret_token):
                return WebhookReply(401, "bad secret")
        try:
            msg = self._parse(json.loads(body))
        except (ValueError, KeyError, TypeError):
            return WebhookReply(400, "bad update")
        return WebhookReply(200, "ok", messages=[msg] if msg else [])

    async def poll(self) -> list[Inbound]:
        ups = await _call(self._api, "getUpdates", offset=self._offset or None, timeout=25, allowed_updates=["message"])
        out = []
        for u in ups:
            self._offset = max(self._offset, u["update_id"] + 1)
            if (m := self._parse(u)) is not None:
                out.append(m)
        return out

    async def send(self, chat_id: str, text: str) -> None:
        for part in chunks(text, self.max_chars):
            await _call(self._api, "sendMessage", chat_id=chat_id, text=part)
