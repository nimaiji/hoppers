"""OpenAI Agents SDK adapter (Chat Completions model against the mock server)."""

from __future__ import annotations

from agents import Agent, OpenAIChatCompletionsModel, Runner, function_tool, set_tracing_disabled
from openai import AsyncOpenAI

from ..scenarios import agent_instruction, session_instruction

DIST = "openai-agents"
MODULE = "agents"


class Adapter:
    async def setup(self, scn, base_url, tools, seed):
        set_tracing_disabled(True)  # no calls to api.openai.com
        self.scn = scn
        self.client = AsyncOpenAI(base_url=base_url + "/v1", api_key="sk-mock", max_retries=0)
        self.model = OpenAIChatCompletionsModel(model="mock", openai_client=self.client)

        @function_tool
        async def lookup(key: str) -> str:
            """Look up the value stored for a key."""
            return await tools.lookup(key)

        self.tool = lookup

    async def new_session(self, sid, role):
        agent = Agent(
            name=f"role{role}",
            instructions=agent_instruction(self.scn, role) + "\n" + session_instruction(self.scn, sid),
            tools=[self.tool], model=self.model,
        )
        return {"agent": agent, "input": []}

    async def run_turn(self, ctx, text):
        inp = ctx["input"] + [{"role": "user", "content": text}]
        res = await Runner.run(ctx["agent"], inp, max_turns=6)
        ctx["input"] = res.to_input_list()
        return str(res.final_output)

    async def close(self):
        await self.client.close()
