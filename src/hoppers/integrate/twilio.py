"""Twilio SMS: tool and webhook channel."""

from __future__ import annotations

import base64
import hashlib
import hmac
from typing import Collection, Mapping
from urllib.parse import parse_qsl

import httpx

from hoppers.integrate._base import Api, Channel, Connector, Inbound, MissingCredential, Secret, WebhookReply, chunks, safe_equal

BASE = "https://api.twilio.com/2010-04-01"
EMPTY_TWIML = "<?xml version=\"1.0\" encoding=\"UTF-8\"?><Response/>"


def _setup(account_sid, auth_token, from_number):
    import os
    sid = account_sid or os.environ.get("TWILIO_ACCOUNT_SID", "")
    num = from_number or os.environ.get("TWILIO_FROM_NUMBER", "")
    if not sid or not num:
        raise MissingCredential("Twilio needs account_sid and from_number (or $TWILIO_ACCOUNT_SID, $TWILIO_FROM_NUMBER)")
    return sid, Secret(auth_token, env="TWILIO_AUTH_TOKEN", what="Twilio auth token"), num


class TwilioTools(Connector):
    """Send and list SMS (and WhatsApp via Twilio, with ``whatsapp:+1555...`` numbers)."""

    name = "twilio"

    def __init__(self, account_sid: str | None = None, auth_token: str | None = None, from_number: str | None = None,
                 *, allow_send: bool = False, recipients: Collection[str] | None = None, base_url: str = BASE,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.sid, self._token, self.from_number = _setup(account_sid, auth_token, from_number)
        self._api = Api(f"{base_url}/Accounts/{self.sid}", secrets=[self._token], auth=(self.sid, self._token.reveal()), transport=transport)
        self.allow_write = allow_send
        self.recipients = recipients

    async def sms_list(self, limit: int = 20) -> str:
        """List recent messages sent or received on the account."""
        r = await self._api.get("Messages.json", params={"PageSize": min(limit, 100)})
        return "\n".join(f"{m['date_sent']} | {m['direction']} | {m['from']} -> {m['to']}: {m['body']}" for m in r["messages"]) or "no messages"

    async def sms_send(self, to: str, body: str) -> str:
        """Send an SMS to a phone number in E.164 format (+15551234567)."""
        self._check_recipient(to)
        r = await self._api.post("Messages.json", data={"To": to, "From": self.from_number, "Body": body[:1600]})
        return f"sent (sid {r['sid']}, status {r['status']})"

    def read_tools(self):
        return [self.sms_list]

    def write_tools(self):
        return [self.sms_send]


class TwilioChannel(Channel):
    """Incoming SMS webhook.  Set the number's webhook to *public_url* (the exact URL Twilio calls,
    which is part of the signature), normally ``https://<host>/integrate/sms``."""

    name = "sms"
    max_chars = 1500

    def __init__(self, public_url: str | None = None, account_sid: str | None = None, auth_token: str | None = None,
                 from_number: str | None = None, *, base_url: str = BASE, transport: httpx.AsyncBaseTransport | None = None) -> None:
        import os
        self.public_url = public_url or os.environ.get("TWILIO_PUBLIC_URL", "")
        if not self.public_url:
            raise MissingCredential("TwilioChannel needs public_url (or $TWILIO_PUBLIC_URL)")
        self.sid, self._token, self.from_number = _setup(account_sid, auth_token, from_number)
        self._api = Api(f"{base_url}/Accounts/{self.sid}", secrets=[self._token], auth=(self.sid, self._token.reveal()), transport=transport)

    def _valid(self, headers: Mapping[str, str], form: list[tuple[str, str]]) -> bool:
        sig = {k.lower(): v for k, v in headers.items()}.get("x-twilio-signature", "")
        data = self.public_url + "".join(k + v for k, v in sorted(form))
        want = base64.b64encode(hmac.new(self._token.reveal().encode(), data.encode(), hashlib.sha1).digest()).decode()
        return safe_equal(want, sig)

    async def webhook(self, method, query, headers, body) -> WebhookReply:
        form = parse_qsl(body.decode("utf-8", "replace"), keep_blank_values=True)
        if not self._valid(headers, form):
            return WebhookReply(403, "bad signature")
        d = dict(form)
        msgs = [Inbound("sms", d["From"], d["From"], d["Body"], message_id=d.get("MessageSid", ""))] if d.get("Body") and d.get("From") else []
        return WebhookReply(200, EMPTY_TWIML, "text/xml", msgs)

    async def send(self, chat_id: str, text: str) -> None:
        for part in chunks(text, self.max_chars):
            await self._api.post("Messages.json", data={"To": chat_id, "From": self.from_number, "Body": part})
