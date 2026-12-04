"""LangGraph adapter: prebuilt ReAct agent + ChatOpenAI, history kept per session."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from ..scenarios import agent_instruction, session_instruction

DIST = "langgraph"
MODULE = "langgraph"


class Adapter:
    async def setup(self, scn, base_url, tools, seed):
        self.scn = scn
        self.model = ChatOpenAI(model="mock", base_url=base_url + "/v1", api_key="sk-mock",
                                temperature=0, max_retries=0, timeout=60)

        async def lookup(key: str) -> str:
            """Look up the value stored for a key."""
            return await tools.lookup(key)

        t = StructuredTool.from_function(coroutine=lookup, name="lookup",
                                         description="Look up the value stored for a key.")
        self.graph = create_react_agent(self.model, [t])

    async def new_session(self, sid, role):
        return {"msgs": [SystemMessage(
            agent_instruction(self.scn, role) + "\n" + session_instruction(self.scn, sid))]}

    async def run_turn(self, ctx, text):
        ctx["msgs"].append(HumanMessage(text))
        out = await self.graph.ainvoke({"messages": ctx["msgs"]}, {"recursion_limit": 25})
        ctx["msgs"] = out["messages"]
        return out["messages"][-1].content

    async def close(self):
        pass
