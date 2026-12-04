"""CrewAI adapter: one single-agent Crew per turn (CrewAI has no chat-history API).

Because there is no conversation memory, scenarios with ``turns > 1`` or
``recall`` are skipped for this framework (``SUPPORTS_HISTORY = False``).
"""

from __future__ import annotations

import os

from crewai import LLM, Agent, Crew, Task
from crewai.tools import tool

from ..scenarios import agent_instruction, session_instruction

SUPPORTS_HISTORY = False

DIST = "crewai"
MODULE = "crewai"


class Adapter:
    async def setup(self, scn, base_url, tools, seed):
        os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
        os.environ.setdefault("OTEL_SDK_DISABLED", "true")
        os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
        self.scn, self.tools = scn, tools
        self.llm = LLM(model="openai/mock", base_url=base_url + "/v1", api_key="sk-mock",
                       temperature=0)

        @tool("lookup")
        def lookup(key: str) -> str:
            """Look up the value stored for a key."""
            import asyncio
            # CrewAI runs tools synchronously; run the shared async impl to completion.
            return asyncio.run(tools.lookup(key))

        self.tool = lookup

    async def new_session(self, sid, role):
        return (sid, role)

    async def run_turn(self, ctx, text):
        sid, role = ctx
        agent = Agent(
            role=f"role-{role}", goal="Answer lookup requests exactly.",
            backstory=agent_instruction(self.scn, role) + "\n" + session_instruction(self.scn, sid),
            llm=self.llm, tools=[self.tool], verbose=False, allow_delegation=False,
        )
        task = Task(description=text, expected_output="The exact answer string.", agent=agent)
        crew = Crew(agents=[agent], tasks=[task], verbose=False)
        out = await crew.kickoff_async()
        return str(out.raw if hasattr(out, "raw") else out)

    async def close(self):
        pass
