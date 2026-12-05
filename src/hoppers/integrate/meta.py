"""WhatsApp Cloud API and Instagram Graph API: tools and channels."""

from __future__ import annotations

import json
from typing import Any, Collection, Mapping

import httpx

from hoppers.integrate._base import (
    Api, Channel, Connector, Inbound, IntegrationError, Secret, WebhookReply, chunks, hmac_hex, safe_equal, truncate,
)

GRAPH = "https://graph.facebook.com/v21.0"


def _graph(token: Secret, base_url: str, transport) -> Api:
    return Api(base_url, secrets=[token], headers={"Authorization": f"Bearer {token.reveal()}"}, transport=transport)


class _MetaWebhook:
    """Webhook verification shared by WhatsApp and Instagram."""

    app_secret: Secret
    verify_token: str

    def _handshake(self, query: Mapping[str, str]) -> WebhookReply:
        if query.get("hub.mode") == "subscribe" and safe_equal(query.get("hub.verify_token", ""), self.verify_token):
            return WebhookReply(200, query.get("hub.challenge", ""))
        return WebhookReply(403, "verification failed")

    def _signed(self, headers: Mapping[str, str], body: bytes) -> bool:
        sig = {k.lower(): v for k, v in headers.items()}.get("x-hub-signature-256", "")
        return safe_equal("sha256=" + hmac_hex(self.app_secret.reveal(), body), sig)


# ---------------------------------------------------------------------------
# WhatsApp
# ---------------------------------------------------------------------------


class WhatsAppTools(Connector):
    """WhatsApp Business Cloud API sending.

    The API has no way to read old messages (they only arrive by webhook),
    so there are no read tools.  Free-form text only reaches people who wrote
    to the business in the last 24 hours; otherwise use an approved template.
    """

    name = "whatsapp"

    def __init__(self, token: str | None = None, phone_number_id: str | None = None, *, allow_send: bool = False,
                 recipients: Collection[str] | None = None, base_url: str = GRAPH,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        import os
        self._token = Secret(token, env="WHATSAPP_TOKEN", what="WhatsApp access token")
        self.phone_number_id = phone_number_id or os.environ.get("WHATSAPP_PHONE_NUMBER_ID", "")
        if not self.phone_number_id:
            from hoppers.integrate._base import MissingCredential
            raise MissingCredential("missing phone_number_id (or $WHATSAPP_PHONE_NUMBER_ID)")
        self._api = _graph(self._token, base_url, transport)
        self.allow_write = allow_send
        self.recipients = recipients

    async def _send(self, payload: dict[str, Any]) -> str:
        r = await self._api.post(f"{self.phone_number_id}/messages", json={"messaging_product": "whatsapp", **payload})
        return f"sent (id {r['messages'][0]['id']})"

    async def whatsapp_send_text(self, to: str, text: str) -> str:
        """Send a text message to a phone number in international format, digits only."""
        self._check_recipient(to)
        return await self._send({"to": to, "type": "text", "text": {"body": text[:4096]}})

    async def whatsapp_send_template(self, to: str, template: str, language: str = "en_US", params: str = "") -> str:
        """Send an approved message template.  *params* are body values separated by '|'."""
        self._check_recipient(to)
        tpl: dict[str, Any] = {"name": template, "language": {"code": language}}
        if params:
            tpl["components"] = [{"type": "body", "parameters": [{"type": "text", "text": p} for p in params.split("|")]}]
        return await self._send({"to": to, "type": "template", "template": tpl})

    def write_tools(self):
        return [self.whatsapp_send_text, self.whatsapp_send_template]


class WhatsAppChannel(_MetaWebhook, Channel):
    """WhatsApp Cloud API webhook.  Set the callback URL to ``/integrate/whatsapp``
    and use the same *verify_token* in Meta's dashboard.  Each phone number is one session."""

    name = "whatsapp"
    max_chars = 4000

    def __init__(self, token: str | None = None, phone_number_id: str | None = None, *, app_secret: str | None = None,
                 verify_token: str | None = None, base_url: str = GRAPH,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        import os
        self._token = Secret(token, env="WHATSAPP_TOKEN", what="WhatsApp access token")
        self.phone_number_id = phone_number_id or os.environ.get("WHATSAPP_PHONE_NUMBER_ID", "")
        self.app_secret = Secret(app_secret, env="META_APP_SECRET", what="Meta app secret")
        self.verify_token = verify_token or os.environ.get("WHATSAPP_VERIFY_TOKEN", "")
        if not self.phone_number_id or not self.verify_token:
            from hoppers.integrate._base import MissingCredential
            raise MissingCredential("WhatsAppChannel needs phone_number_id and verify_token")
        self._api = _graph(self._token, base_url, transport)

    async def webhook(self, method, query, headers, body) -> WebhookReply:
        if method == "GET":
            return self._handshake(query)
        if not self._signed(headers, body):
            return WebhookReply(401, "bad signature")
        try:
            payload = json.loads(body)
        except ValueError:
            return WebhookReply(400, "bad json")
        out = []
        for entry in payload.get("entry", []):
            for ch in entry.get("changes", []):
                v = ch.get("value", {})
                if v.get("metadata", {}).get("phone_number_id") not in (None, self.phone_number_id):
                    continue
                names = {c.get("wa_id"): (c.get("profile") or {}).get("name", "") for c in v.get("contacts", [])}
                for m in v.get("messages", []):
                    if m.get("type") == "text":
                        out.append(Inbound("whatsapp", m["from"], m["from"], m["text"]["body"],
                                           message_id=m.get("id", ""), raw={"name": names.get(m["from"], "")}))
        return WebhookReply(200, "ok", messages=out)

    async def send(self, chat_id: str, text: str) -> None:
        for part in chunks(text, self.max_chars):
            await self._api.post(f"{self.phone_number_id}/messages", json={
                "messaging_product": "whatsapp", "to": chat_id, "type": "text", "text": {"body": part}})


# ---------------------------------------------------------------------------
# Instagram
# ---------------------------------------------------------------------------


class InstagramTools(Connector):
    """Instagram professional account via the Graph API: media, comments, direct messages.

    Direct messages can only be sent within 24 hours of the person's last message to you.
    """

    name = "instagram"

    def __init__(self, token: str | None = None, ig_user_id: str | None = None, *, allow_send: bool = False,
                 recipients: Collection[str] | None = None, base_url: str = GRAPH,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        import os
        self._token = Secret(token, env="INSTAGRAM_TOKEN", what="Instagram access token")
        self.ig_user_id = ig_user_id or os.environ.get("INSTAGRAM_USER_ID", "")
        if not self.ig_user_id:
            from hoppers.integrate._base import MissingCredential
            raise MissingCredential("missing ig_user_id (or $INSTAGRAM_USER_ID)")
        self._api = _graph(self._token, base_url, transport)
        self.allow_write = allow_send
        self.recipients = recipients

    async def instagram_list_media(self, limit: int = 10) -> str:
        """List the account's latest posts with caption, link and counts."""
        r = await self._api.get(f"{self.ig_user_id}/media", params={
            "fields": "id,caption,media_type,permalink,timestamp,like_count,comments_count", "limit": min(limit, 50)})
        return "\n".join(
            f"{m['id']} | {m.get('timestamp','')} | {m.get('media_type','')} | likes {m.get('like_count','?')} "
            f"comments {m.get('comments_count','?')} | {(m.get('caption') or '')[:120]!r} | {m.get('permalink','')}"
            for m in r.get("data", [])) or "no media"

    async def instagram_list_comments(self, media_id: str, limit: int = 25) -> str:
        """List comments on a post."""
        r = await self._api.get(f"{media_id}/comments", params={"fields": "id,text,username,timestamp", "limit": min(limit, 100)})
        return truncate("\n".join(f"{c['id']} | @{c.get('username')}: {c.get('text')}" for c in r.get("data", [])), 8000) or "no comments"

    async def instagram_reply_to_comment(self, comment_id: str, text: str) -> str:
        """Reply publicly to a comment."""
        r = await self._api.post(f"{comment_id}/replies", params={"message": text})
        return f"replied (id {r.get('id')})"

    async def instagram_send_dm(self, recipient_id: str, text: str) -> str:
        """Send a direct message to an Instagram-scoped user id."""
        self._check_recipient(recipient_id)
        r = await self._api.post(f"{self.ig_user_id}/messages", json={
            "recipient": {"id": recipient_id}, "message": {"text": text[:1000]}})
        return f"sent (id {r.get('message_id')})"

    def read_tools(self):
        return [self.instagram_list_media, self.instagram_list_comments]

    def write_tools(self):
        return [self.instagram_reply_to_comment, self.instagram_send_dm]


class InstagramChannel(_MetaWebhook, Channel):
    """Instagram direct messages by webhook (``/integrate/instagram``).  Each person is one session."""

    name = "instagram"
    max_chars = 1000

    def __init__(self, token: str | None = None, ig_user_id: str | None = None, *, app_secret: str | None = None,
                 verify_token: str | None = None, base_url: str = GRAPH,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        import os
        self._token = Secret(token, env="INSTAGRAM_TOKEN", what="Instagram access token")
        self.ig_user_id = ig_user_id or os.environ.get("INSTAGRAM_USER_ID", "")
        self.app_secret = Secret(app_secret, env="META_APP_SECRET", what="Meta app secret")
        self.verify_token = verify_token or os.environ.get("INSTAGRAM_VERIFY_TOKEN", "")
        if not self.ig_user_id or not self.verify_token:
            from hoppers.integrate._base import MissingCredential
            raise MissingCredential("InstagramChannel needs ig_user_id and verify_token")
        self._api = _graph(self._token, base_url, transport)

    async def webhook(self, method, query, headers, body) -> WebhookReply:
        if method == "GET":
            return self._handshake(query)
        if not self._signed(headers, body):
            return WebhookReply(401, "bad signature")
        try:
            payload = json.loads(body)
        except ValueError:
            return WebhookReply(400, "bad json")
        out = []
        for entry in payload.get("entry", []):
            for ev in entry.get("messaging", []):
                m = ev.get("message") or {}
                sender = (ev.get("sender") or {}).get("id", "")
                if m.get("is_echo") or not m.get("text") or sender == self.ig_user_id:
                    continue
                out.append(Inbound("instagram", sender, sender, m["text"], message_id=m.get("mid", "")))
        return WebhookReply(200, "ok", messages=out)

    async def send(self, chat_id: str, text: str) -> None:
        for part in chunks(text, self.max_chars):
            await self._api.post(f"{self.ig_user_id}/messages", json={"recipient": {"id": chat_id}, "message": {"text": part}})
