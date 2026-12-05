"""Discord bot REST API: tools and a polling channel (no gateway connection needed)."""

from __future__ import annotations

from typing import Any, Collection, Sequence

import httpx

from hoppers.integrate._base import Api, Channel, Connector, Inbound, Secret, chunks, truncate

BASE = "https://discord.com/api/v10"


def _api(token: Secret, base_url: str, transport) -> Api:
    return Api(base_url, secrets=[token], headers={"Authorization": f"Bot {token.reveal()}"}, transport=transport)


class DiscordTools(Connector):
    """Discord.  The bot needs the Message Content intent to read message text."""

    name = "discord"

    def __init__(self, token: str | None = None, *, allow_send: bool = False,
                 recipients: Collection[str] | None = None, base_url: str = BASE,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._token = Secret(token, env="DISCORD_BOT_TOKEN", what="Discord bot token")
        self._api = _api(self._token, base_url, transport)
        self.allow_write = allow_send
        self.recipients = recipients

    async def discord_list_channels(self, guild_id: str) -> str:
        """List the channels of a server (guild) with ids."""
        r = await self._api.get(f"guilds/{guild_id}/channels")
        return "\n".join(f"{c['id']}  #{c['name']}" for c in r if c.get("type") in (0, 5)) or "no text channels"

    async def discord_read_messages(self, channel_id: str, limit: int = 20) -> str:
        """Read the latest messages in a channel, oldest first."""
        r = await self._api.get(f"channels/{channel_id}/messages", params={"limit": min(limit, 100)})
        return truncate("\n".join(
            f"[{m['timestamp'][:16]}] {m['author']['username']}: {m['content']} (id {m['id']})" for m in reversed(r)), 8000) or "no messages"

    async def discord_send_message(self, channel_id: str, content: str) -> str:
        """Post a message in a channel."""
        self._check_recipient(channel_id)
        last = None
        for part in chunks(content, 2000):
            last = await self._api.post(f"channels/{channel_id}/messages", json={"content": part, "allowed_mentions": {"parse": []}})
        return f"sent (id {last['id']})"

    def read_tools(self):
        return [self.discord_list_channels, self.discord_read_messages]

    def write_tools(self):
        return [self.discord_send_message]


class DiscordChannel(Channel):
    """Poll chosen channels for new messages from people (bots are ignored).  Each Discord channel is one
    session.  Mentions are not parsed out of the replies (the bot cannot ping anyone)."""

    name = "discord"
    max_chars = 2000

    def __init__(self, token: str | None = None, channel_ids: Sequence[str] = (), *, poll_interval: float = 3.0,
                 base_url: str = BASE, transport: httpx.AsyncBaseTransport | None = None) -> None:
        import os
        if not channel_ids:
            channel_ids = [c.strip() for c in os.environ.get("DISCORD_CHANNEL_IDS", "").split(",") if c.strip()]
        if not channel_ids:
            raise ValueError("DiscordChannel needs channel_ids to watch")
        self._token = Secret(token, env="DISCORD_BOT_TOKEN", what="Discord bot token")
        self._api = _api(self._token, base_url, transport)
        self.channel_ids = [str(c) for c in channel_ids]
        self.poll_interval = poll_interval
        self._last: dict[str, str] = {}

    async def poll(self) -> list[Inbound]:
        out: list[Inbound] = []
        for cid in self.channel_ids:
            if cid not in self._last:  # first look: start from now, do not replay history
                r = await self._api.get(f"channels/{cid}/messages", params={"limit": 1})
                self._last[cid] = r[0]["id"] if r else "0"
                continue
            r = await self._api.get(f"channels/{cid}/messages", params={"after": self._last[cid], "limit": 50})
            for m in sorted(r, key=lambda m: int(m["id"])):
                self._last[cid] = m["id"]
                if m["author"].get("bot") or not m.get("content"):
                    continue
                out.append(Inbound("discord", cid, str(m["author"]["id"]), m["content"], message_id=m["id"]))
        return out

    async def send(self, chat_id: str, text: str) -> None:
        for part in chunks(text, self.max_chars):
            await self._api.post(f"channels/{chat_id}/messages", json={"content": part, "allowed_mentions": {"parse": []}})
