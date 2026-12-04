"""Hoppers adapter (talks to the mock server through the real OpenAI-compatible provider)."""

from __future__ import annotations

import hoppers as hop

from ..scenarios import agent_instruction, session_instruction

DIST = "hoppers"
MODULE = "hoppers"


class Adapter:
    async def setup(self, scn, base_url, tools, seed):
        self.scn = scn
        self.llm = hop.connect_llm("local", base_url=base_url + "/v1", model="mock",
                                   temperature=0, api_key="sk-mock")

        @hop.tool
        async def lookup(key: str) -> str:
            """Look up the value stored for a key."""
            return await tools.lookup(key)

        agents = {
            f"r{i}": hop.Agent(agent_instruction(scn, i), llm=self.llm) for i in range(scn.roles)
        }
        opts = {"max_steps": 6, **scn.fw_opts}
        self.app = hop.App(agents, tools=[lookup], **opts)

    async def new_session(self, sid, role):
        return self.app.session(
            f"s{sid}", role=f"r{role}", instruction=session_instruction(self.scn, sid)
        )

    async def run_turn(self, session, text):
        res = await self.app.submit(session, text)
        return res.response.content

    async def close(self):
        await self.app.aclose()
        await self.llm.aclose()
