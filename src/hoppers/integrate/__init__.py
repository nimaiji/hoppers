"""Connectors: let agents use messaging and productivity services, and let people reach agents from them.

Two directions, both optional per service:

* **Tools** (``XTools(...).tools()``) give an agent actions it can call: read a
  channel, send a message, search Drive.  They are ordinary :class:`hoppers.Tool`
  objects.  Anything that sends, posts, uploads or changes something is left
  out unless you pass ``allow_send=True`` / ``allow_write=True``, and
  ``recipients=[...]`` limits where messages may go.
* **Channels** (``XChannel(...)``) bring messages in.  A :class:`Router` gives
  every chat its own session, runs the turn and sends the answer back.  Channels
  receive by webhook (mounted into ``hoppers serve``) or by polling.

::

    import hoppers as hop
    from hoppers import integrate as ig

    tools = ig.TelegramTools(allow_send=True, recipients=["12345"]).tools()
    router = ig.Router(app, [ig.TelegramChannel()], allow={"telegram": ["alice"]})
    router.serve(port=8080)            # or router.mount(hoppers_service)

Credentials come from arguments or environment variables and never appear in
errors or ``repr``.  Everything is plain HTTP through ``httpx`` (email uses
the standard library), so there are no extra dependencies beyond ``hoppers[serve]``
for webhooks.

==========  =========================================  ==================  =====================
Service     Tools                                      Channel             Env variables
==========  =========================================  ==================  =====================
Telegram    read updates, send                         webhook or polling  TELEGRAM_BOT_TOKEN
Slack       channels, history, threads, search, post   Events API webhook  SLACK_BOT_TOKEN, SLACK_SIGNING_SECRET
Email       list, search, read, send (IMAP/SMTP)       polling             EMAIL_USERNAME, EMAIL_PASSWORD
WhatsApp    send text / template                       webhook             WHATSAPP_TOKEN, WHATSAPP_PHONE_NUMBER_ID, META_APP_SECRET
Instagram   media, comments, reply, DM                 webhook             INSTAGRAM_TOKEN, INSTAGRAM_USER_ID, META_APP_SECRET
Discord     channels, read, send                       polling             DISCORD_BOT_TOKEN
SMS         list, send (Twilio)                        webhook             TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER
Drive       search, list, read, upload                 -                   GOOGLE_* (see GoogleAuth)
Calendar    list events, create event                  -                   GOOGLE_*
Notion      search, read, query, create, append        -                   NOTION_TOKEN
==========  =========================================  ==================  =====================
"""

from hoppers.integrate._base import (
    Channel, Inbound, IntegrationError, MissingCredential, Secret, WebhookReply,
)
from hoppers.integrate._env import allow_from_env, load_env, read_env, write_env
from hoppers.integrate.discord import DiscordChannel, DiscordTools
from hoppers.integrate.google import CalendarTools, DriveTools, GoogleAuth
from hoppers.integrate.mail import EmailChannel, EmailTools
from hoppers.integrate.meta import InstagramChannel, InstagramTools, WhatsAppChannel, WhatsAppTools
from hoppers.integrate.notion import NotionTools
from hoppers.integrate.router import Router
from hoppers.integrate.slack import SlackChannel, SlackTools
from hoppers.integrate.telegram import TelegramChannel, TelegramTools
from hoppers.integrate.twilio import TwilioChannel, TwilioTools

__all__ = [
    "allow_from_env", "load_env", "read_env", "write_env",
    "CalendarTools", "Channel", "DiscordChannel", "DiscordTools", "DriveTools", "EmailChannel", "EmailTools",
    "GoogleAuth", "Inbound", "InstagramChannel", "InstagramTools", "IntegrationError", "MissingCredential",
    "NotionTools", "Router", "Secret", "SlackChannel", "SlackTools", "TelegramChannel", "TelegramTools",
    "TwilioChannel", "TwilioTools", "WebhookReply", "WhatsAppChannel", "WhatsAppTools",
]
