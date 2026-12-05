"""``hoppers integrate`` and ``hoppers add <connector>``: ask for what a connector needs and save it to ``.env``."""

from __future__ import annotations

import argparse
import getpass
import os
import secrets as _secrets
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from hoppers.integrate._env import ensure_ignored, read_env, write_env


@dataclass
class Field:
    env: str
    label: str
    help: str = ""
    secret: bool = False
    required: bool = True
    default: str = ""
    generate: bool = False          # offer a random value when left empty
    choices: tuple[str, ...] = ()
    only_if: tuple[str, str] | None = None   # (env name, value) that must match to ask this


@dataclass
class Spec:
    name: str
    label: str
    fields: list[Field]
    allow_channel: str | None       # channel name for HOPPERS_ALLOW_<NAME>, or None for tools only
    allow_help: str = ""
    intro: str = ""
    tools: str = ""
    channel: str = ""
    webhook: bool = False
    aliases: tuple[str, ...] = ()
    after: str = ""


F = Field
SPECS: list[Spec] = [
    Spec("telegram", "Telegram bot", [
        F("TELEGRAM_BOT_TOKEN", "Bot token", "Create a bot with @BotFather on Telegram and copy the token.", secret=True),
        F("TELEGRAM_MODE", "How should messages arrive?", "polling needs no public URL; webhook needs one.",
          choices=("polling", "webhook"), default="polling"),
        F("TELEGRAM_WEBHOOK_SECRET", "Webhook secret", "Telegram sends it back so we know the call is genuine.",
          secret=True, generate=True, only_if=("TELEGRAM_MODE", "webhook")),
    ], "telegram", "Telegram usernames or numeric chat ids, comma separated (or *).",
        tools='ig.TelegramTools(allow_send=True).tools()', channel='ig.TelegramChannel(secret_token=os.environ.get("TELEGRAM_WEBHOOK_SECRET"))',
        after="Webhook mode: register https://<your-host>/integrate/telegram with `await channel.set_webhook(url)`."),
    Spec("slack", "Slack app", [
        F("SLACK_BOT_TOKEN", "Bot token (xoxb-...)", "api.slack.com/apps -> OAuth & Permissions.", secret=True),
        F("SLACK_SIGNING_SECRET", "Signing secret", "Basic Information -> App Credentials. Needed to receive messages.", secret=True),
        F("SLACK_USER_TOKEN", "User token (xoxp-...) for search", "Optional; only slack_search needs it.", secret=True, required=False),
    ], "slack", "Slack user ids (U0123...) or channel ids, comma separated (or *).",
        tools='ig.SlackTools(allow_send=True).tools()', channel="ig.SlackChannel()", webhook=True,
        after="Set Event Subscriptions -> Request URL to https://<your-host>/integrate/slack and subscribe to message.im, message.channels, app_mention."),
    Spec("email", "Email (IMAP/SMTP, Gmail, Outlook, iCloud)", [
        F("EMAIL_PROVIDER", "Provider", "Pick other to type your own hosts.", choices=("gmail", "outlook", "icloud", "other"), default="gmail"),
        F("EMAIL_IMAP_HOST", "IMAP host", "", only_if=("EMAIL_PROVIDER", "other")),
        F("EMAIL_SMTP_HOST", "SMTP host", "", only_if=("EMAIL_PROVIDER", "other")),
        F("EMAIL_USERNAME", "Email address"),
        F("EMAIL_PASSWORD", "Password or app password", "Gmail and iCloud need an app password, not your normal one.", secret=True),
    ], "email", "Sender addresses or @domains, comma separated (or *).",
        tools="ig.EmailTools(allow_send=True).tools()", channel="ig.EmailChannel()"),
    Spec("whatsapp", "WhatsApp Business Cloud API", [
        F("WHATSAPP_TOKEN", "Access token", "Meta developers -> WhatsApp -> API setup (use a permanent system-user token).", secret=True),
        F("WHATSAPP_PHONE_NUMBER_ID", "Phone number id", "Shown next to the number in API setup."),
        F("META_APP_SECRET", "App secret", "App settings -> Basic. Used to verify webhooks.", secret=True),
        F("WHATSAPP_VERIFY_TOKEN", "Webhook verify token", "Any string; enter the same one in Meta's webhook setup.", secret=True, generate=True),
    ], "whatsapp", "Phone numbers, digits only, comma separated (or *).",
        tools="ig.WhatsAppTools(allow_send=True).tools()", channel="ig.WhatsAppChannel()", webhook=True,
        after="Meta webhook callback URL: https://<your-host>/integrate/whatsapp."),
    Spec("instagram", "Instagram (professional account)", [
        F("INSTAGRAM_TOKEN", "Access token", "Meta developers -> Instagram messaging; needs instagram_manage_messages.", secret=True),
        F("INSTAGRAM_USER_ID", "Instagram account id"),
        F("META_APP_SECRET", "App secret", "App settings -> Basic. Used to verify webhooks.", secret=True),
        F("INSTAGRAM_VERIFY_TOKEN", "Webhook verify token", "Any string; enter the same one in Meta's webhook setup.", secret=True, generate=True),
    ], "instagram", "Instagram-scoped user ids, comma separated (or *).",
        tools="ig.InstagramTools(allow_send=True).tools()", channel="ig.InstagramChannel()", webhook=True,
        after="Meta webhook callback URL: https://<your-host>/integrate/instagram."),
    Spec("discord", "Discord bot", [
        F("DISCORD_BOT_TOKEN", "Bot token", "discord.com/developers -> Bot. Enable Message Content intent.", secret=True),
        F("DISCORD_CHANNEL_IDS", "Channel ids to watch", "Comma separated; developer mode -> right click -> Copy ID. Leave empty for tools only.", required=False),
    ], "discord", "Discord user ids, comma separated (or *).",
        tools="ig.DiscordTools(allow_send=True).tools()", channel="ig.DiscordChannel()"),
    Spec("sms", "SMS via Twilio", [
        F("TWILIO_ACCOUNT_SID", "Account SID"),
        F("TWILIO_AUTH_TOKEN", "Auth token", secret=True),
        F("TWILIO_FROM_NUMBER", "Your Twilio number", "E.164 like +15551234567."),
        F("TWILIO_PUBLIC_URL", "Public webhook URL", "https://<your-host>/integrate/sms exactly; Twilio signs it. Empty for tools only.", required=False),
    ], "sms", "Phone numbers in E.164 form, comma separated (or *).",
        tools="ig.TwilioTools(allow_send=True).tools()", channel="ig.TwilioChannel()", aliases=("twilio",), webhook=True),
    Spec("google", "Google Drive and Calendar", [
        F("GOOGLE_CLIENT_ID", "OAuth client id", "Google Cloud Console -> Credentials -> OAuth client."),
        F("GOOGLE_CLIENT_SECRET", "OAuth client secret", secret=True),
        F("GOOGLE_REFRESH_TOKEN", "Refresh token", "Get one with the OAuth Playground using your own client; request only drive.readonly/drive.file and calendar scopes you need.", secret=True),
    ], None, tools="ig.DriveTools(ig.GoogleAuth(), allow_write=True).tools() + ig.CalendarTools(ig.GoogleAuth(), allow_write=True).tools()",
        aliases=("drive", "calendar", "gdrive")),
    Spec("notion", "Notion", [
        F("NOTION_TOKEN", "Integration token", "notion.so/my-integrations; then share pages with the integration.", secret=True),
    ], None, tools="ig.NotionTools(allow_write=True).tools()"),
]


def find(name: str) -> Spec | None:
    n = name.lower()
    return next((s for s in SPECS if n == s.name or n in s.aliases), None)


def configured(spec: Spec, env: dict[str, str]) -> bool:
    need = [f.env for f in spec.fields if f.required and f.only_if is None]
    return all(env.get(k) or os.environ.get(k) for k in need)


Ask = Callable[[str], str]


def snippet(spec: Spec) -> str:
    lines = ["import os", "import hoppers as hop", "from hoppers import integrate as ig", "", 'ig.load_env()   # reads .env', ""]
    lines.append(f"tools = {spec.tools}")
    if spec.channel:
        lines += ["", f"router = ig.Router(app, [{spec.channel}], allow=ig.allow_from_env())", "router.serve(port=8080)"]
    return "\n".join(lines)


def configure(
    spec: Spec,
    env_path: Path,
    *,
    ask: Ask = input,
    ask_secret: Ask = getpass.getpass,
    out: Callable[[str], None] = print,
    preset: dict[str, str] | None = None,
    interactive: bool = True,
) -> dict[str, str]:
    """Ask for each setting, write ``.env`` and return what was saved."""
    current = read_env(env_path)
    preset = preset or {}
    values: dict[str, str] = {}
    out(f"\n{spec.label}")
    if spec.intro:
        out(spec.intro)
    for f in spec.fields:
        if f.only_if and (values.get(f.only_if[0]) or current.get(f.only_if[0], "")) != f.only_if[1]:
            continue
        have = current.get(f.env, "")
        if f.env in preset:
            values[f.env] = preset[f.env]
            continue
        if not interactive:
            if have:
                continue
            if f.required:
                raise SystemExit(f"{f.env} is required (pass --set {f.env}=...)")
            continue
        if f.help:
            out(f"  {f.help}")
        shown = f"{f.label}"
        if f.choices:
            shown += f" [{'/'.join(f.choices)}]"
        if have:
            shown += " (Enter keeps the saved value)" if f.secret else f" (Enter keeps {have!r})"
        elif f.default:
            shown += f" (Enter for {f.default})"
        elif f.generate:
            shown += " (Enter to generate one)"
        elif not f.required:
            shown += " (optional)"
        while True:
            raw = (ask_secret if f.secret else ask)(f"{shown}: ").strip()
            if not raw:
                raw = have or f.default or (_secrets.token_urlsafe(24) if f.generate else "")
                if f.generate and not have and not f.default and raw:
                    out("  generated a random value and saved it")
            if f.choices and raw not in f.choices:
                out(f"  choose one of: {', '.join(f.choices)}")
                continue
            if not raw and f.required:
                out("  this one is required")
                continue
            break
        if raw:
            values[f.env] = raw

    if spec.allow_channel:
        key = f"HOPPERS_ALLOW_{spec.allow_channel.upper()}"
        if key in preset:
            values[key] = preset[key]
        elif interactive:
            out(f"  Who may talk to the agent? {spec.allow_help}")
            have = current.get(key, "")
            raw = ask(f"Allow list{f' (Enter keeps {have!r})' if have else ' (empty = tools only, nobody can chat)'}: ").strip()
            if raw or have:
                values[key] = raw or have
            elif not have:
                out("  nobody is allowed to chat with the agent until you set one; tools still work")
    if values:
        write_env(env_path, values)
        note = ensure_ignored(env_path)
        out(f"\nSaved {len(values)} setting(s) to {env_path} (owner-only permissions).")
        if note:
            out(f"Note: {note}.")
    else:
        out("\nNothing changed.")
    out("\nUse it like this:\n")
    out("    " + snippet(spec).replace("\n", "\n    "))
    if spec.after:
        out(f"\n{spec.after}")
    out("")
    return values


def _menu(env_path: Path, ask: Ask, out: Callable[[str], None]) -> Spec | None:
    env = read_env(env_path)
    out("Connectors:\n")
    for i, s in enumerate(SPECS, 1):
        mark = "configured" if configured(s, env) else ""
        out(f"  {i:2}. {s.label:<42} {mark}")
    while True:
        raw = ask("\nWhich one? (number or name, Enter to quit): ").strip()
        if not raw:
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(SPECS):
            return SPECS[int(raw) - 1]
        if (s := find(raw)) is not None:
            return s
        out("  not in the list")


def main(
    argv: Sequence[str] | None = None,
    *,
    ask: Ask = input,
    ask_secret: Ask = getpass.getpass,
    out: Callable[[str], None] = print,
    prog: str = "hoppers integrate",
) -> int:
    p = argparse.ArgumentParser(prog=prog, description="Set up a connector: asks for what it needs and saves it to .env.")
    p.add_argument("name", nargs="?", help="connector to set up, or 'list'; omit to pick from a menu")
    p.add_argument("--env-file", default=".env", help="where to save settings (default .env)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="give a value without being asked (repeatable)")
    p.add_argument("--no-input", action="store_true", help="never ask; fail if a required value is missing")
    args = p.parse_args(list(argv) if argv is not None else None)
    env_path = Path(args.env_file)

    if args.name == "list":
        env = read_env(env_path)
        for s in SPECS:
            out(f"{s.name:<10} {s.label:<42} {'configured' if configured(s, env) else ''}")
        return 0
    if args.name:
        spec = find(args.name)
        if spec is None:
            out(f"unknown connector {args.name!r}; try: {', '.join(s.name for s in SPECS)}")
            return 2
    else:
        if args.no_input:
            out("name a connector, or run `hoppers integrate list`")
            return 2
        spec = _menu(env_path, ask, out)
        if spec is None:
            return 0
    preset = {}
    for item in args.set:
        k, sep, v = item.partition("=")
        if not sep or not k:
            out(f"--set needs KEY=VALUE, got {item!r}")
            return 2
        preset[k] = v
    try:
        configure(spec, env_path, ask=ask, ask_secret=ask_secret, out=out, preset=preset, interactive=not args.no_input)
    except (KeyboardInterrupt, EOFError):
        out("\ncancelled; nothing saved")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
