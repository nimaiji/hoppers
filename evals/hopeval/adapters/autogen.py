"""AutoGen (agentchat 0.7) adapter: AssistantAgent with reflect_on_tool_use."""

from __future__ import annotations

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

from ..scenarios import agent_instruction, session_instruction

DIST = "autogen-agentchat"
MODULE = "autogen_agentchat"


class Adapter:
    async def setup(self, scn, base_url, tools, seed):
        self.scn = scn
        self.client = OpenAIChatCompletionClient(
            model="mock", base_url=base_url + "/v1", api_key="sk-mock", temperature=0,
            model_info={"vision": False, "function_calling": True, "json_output": False,
                        "family": "unknown", "structured_output": False},
        )

        async def lookup(key: str) -> str:
            """Look up the value stored for a key."""
            return await tools.lookup(key)

        self.tool = lookup

    async def new_session(self, sid, role):
        return AssistantAgent(
            f"s{sid}", model_client=self.client, tools=[self.tool],
            system_message=agent_instruction(self.scn, role) + "\n" + session_instruction(self.scn, sid),
            reflect_on_tool_use=True, max_tool_iterations=6,
        )

    async def run_turn(self, agent, text):
        res = await agent.run(task=text)
        return res.messages[-1].to_text()

    async def close(self):
        await self.client.close()
