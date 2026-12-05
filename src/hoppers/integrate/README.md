# hoppers.integrate

Connectors that let agents use messaging and productivity services, and let people reach agents from them.

```python
import hoppers as hop
from hoppers import integrate as ig
```

Everything is plain HTTP through `httpx` (email uses the standard library), so tools need no extra install. Webhooks need `pip install 'hoppers[serve]'`.

## Tools for agents

Each service is a class whose `.tools()` returns ordinary `hop.Tool`s.

```python
tools = (
    ig.SlackTools(allow_send=True, recipients=["C0123"]).tools()
    + ig.DriveTools(ig.GoogleAuth(refresh_token=..., client_id=..., client_secret=...)).tools()
    + ig.EmailTools("me@gmail.com", app_password, provider="gmail").tools()
)
app = hop.App({"assistant": hop.Agent("You help with my inbox.", llm=..., tools=tools)})
```

| Service | Tools | Needs |
|---|---|---|
| `TelegramTools` | `telegram_whoami` `telegram_read_updates` · send: `telegram_send_message` | `TELEGRAM_BOT_TOKEN` |
| `SlackTools` | `slack_list_channels` `slack_read_channel` `slack_read_thread` `slack_search`* · send: `slack_post_message` `slack_add_reaction` | `SLACK_BOT_TOKEN` (*`user_token` for search) |
| `EmailTools` | `email_list` `email_search` `email_read` · send: `email_send` | `EMAIL_USERNAME` `EMAIL_PASSWORD`, IMAP/SMTP hosts or `provider="gmail"/"outlook"/"icloud"` |
| `WhatsAppTools` | send: `whatsapp_send_text` `whatsapp_send_template` | `WHATSAPP_TOKEN` `WHATSAPP_PHONE_NUMBER_ID` |
| `InstagramTools` | `instagram_list_media` `instagram_list_comments` · send: `instagram_reply_to_comment` `instagram_send_dm` | `INSTAGRAM_TOKEN` `INSTAGRAM_USER_ID` |
| `DiscordTools` | `discord_list_channels` `discord_read_messages` · send: `discord_send_message` | `DISCORD_BOT_TOKEN` |
| `TwilioTools` | `sms_list` · send: `sms_send` | `TWILIO_ACCOUNT_SID` `TWILIO_AUTH_TOKEN` `TWILIO_FROM_NUMBER` |
| `DriveTools` | `drive_search` `drive_list` `drive_read` · write: `drive_upload` | `GoogleAuth` |
| `CalendarTools` | `calendar_list_events` · write: `calendar_create_event` | `GoogleAuth` |
| `NotionTools` | `notion_search` `notion_read_page` `notion_query_database` · write: `notion_create_page` `notion_append` | `NOTION_TOKEN` |

Safety rules that apply to every connector:

- **Reading is on, writing is off.** Tools that send, post, upload or create appear only with `allow_send=True` (messaging) or `allow_write=True` (Drive, Calendar, Notion).
- **`recipients=[...]`** limits where a send tool may reach (chat ids, numbers, channel ids; for email also `"@company.com"`). Anything else raises `PermissionError`.
- **Credentials** come from arguments or the environment, print as `Secret(****)`, and are scrubbed out of every error message.
- Drive reads text-like files only. Drive uploads create new files and never overwrite. Discord replies cannot ping anyone.

## Channels: chat with an agent

A `Router` maps each chat to its own session (`"telegram:12345"`), runs the turn and sends the answer back through the same channel. Messages in one chat run in order; chats run in parallel.

```python
router = ig.Router(
    app,
    [ig.TelegramChannel(), ig.SlackChannel(), ig.EmailChannel("bot@example.com", pw, provider="gmail")],
    allow={"telegram": ["alice", "98765"], "slack": "*", "email": ["@example.com"]},
)
router.serve(port=8080)        # standalone: webhooks at /integrate/<channel>, plus /healthz
# or: router.mount(hoppers.serve.create_service(app))   # add them to a hoppers serve app
```

| Channel | Name | Receives by | Verification |
|---|---|---|---|
| `TelegramChannel` | `telegram` | webhook or long polling | `secret_token` header |
| `SlackChannel` | `slack` | Events API webhook | signing secret, 5 minute timestamp window |
| `EmailChannel` | `email` | IMAP polling | ignores own and automatic mail |
| `WhatsAppChannel` | `whatsapp` | webhook | `X-Hub-Signature-256` |
| `InstagramChannel` | `instagram` | webhook | `X-Hub-Signature-256` |
| `DiscordChannel` | `discord` | REST polling of chosen channels | — |
| `TwilioChannel` | `sms` | webhook | `X-Twilio-Signature` |

Router behaviour:

- `allow` is required (or `open=True`). Entries match the sender or the chat id, ignoring case and a leading `@`; `"*"` allows anyone on that channel. Strangers are dropped silently.
- Duplicate deliveries (Slack and Meta retry) are ignored by message id; `max_per_minute` limits each chat.
- Webhooks answer immediately and run the turn in the background.
- A failed turn sends `error_reply` (set `None` for silence).
- Sessions live in memory (`max_sessions`, least recently used evicted).

Registering webhooks: Telegram `TelegramChannel.set_webhook(url)`; Slack, Meta and Twilio are set in their dashboards to `https://<host>/integrate/<name>`. `TwilioChannel` needs the exact public URL, because Twilio signs it.

## Notes

- WhatsApp has no read API, and free-form messages work only within 24 hours of the person's last message; use `whatsapp_send_template` otherwise. Instagram DMs have the same 24-hour rule.
- `telegram_read_updates` and a Telegram channel consume the same update queue; use one per bot.
- Gmail needs an app password (or OAuth outside this library); Google APIs need a token with only the scopes you use.
