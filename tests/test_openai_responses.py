import json

import pytest

import hoppers as hop
from hoppers.core.message import Message, Prompt, ToolCall
from hoppers.providers.openai_responses import OpenAIResponses, _reply, _to_input
from hoppers.tools import Tool


async def lookup(q: str) -> str:
    """Look up."""
    return "x"


def test_body_shape():
    m = OpenAIResponses("m", api_key="k", reasoning_effort="high", max_tokens=99)
    body = m._body(Prompt(system=["be good"], messages=[Message(author="user", content="hi")]),
                   [Tool(lookup, name="lookup")])
    assert body["model"] == "m" and body["instructions"] == "be good"
    assert body["input"] == [{"role": "user", "content": "hi"}]
    assert body["reasoning"] == {"effort": "high"}
    assert body["max_output_tokens"] == 99 and "max_tokens" not in body
    t = body["tools"][0]
    assert t["type"] == "function" and t["name"] == "lookup" and "parameters" in t and "function" not in t


def test_reply_parsing_and_replay():
    data = {"output": [
        {"type": "reasoning", "id": "rs_1", "summary": []},
        {"type": "function_call", "id": "fc_1", "call_id": "call_9", "name": "lookup", "arguments": '{"q": "a"}'},
    ], "usage": {"input_tokens": 10, "input_tokens_details": {"cached_tokens": 4}, "output_tokens": 7}}
    r = _reply(data)
    tc = r.message.tool_calls[0]
    assert (tc.name, tc.args, tc.id) == ("lookup", {"q": "a"}, "call_9")
    assert (r.usage.prompt_tokens, r.usage.cached_tokens, r.usage.output_tokens) == (10, 4, 7)
    json.dumps(tc.meta)                                     # must stay JSON-safe for session stores
    msgs = [Message(author="user", content="q"), r.message,
            Message(author="tool", content="x", tool_call_id="call_9")]
    wire = _to_input(msgs)
    assert wire[1]["type"] == "reasoning" and wire[2]["call_id"] == "call_9"   # reasoning item goes back
    assert wire[3] == {"type": "function_call_output", "call_id": "call_9", "output": "x"}


def test_text_reply_and_fallback_without_saved_items():
    r = _reply({"output": [{"type": "message", "content": [{"type": "output_text", "text": "ANSWER: 4"}]}]})
    assert r.message.content == "ANSWER: 4" and not r.message.tool_calls
    m = Message(author="agent", content="", tool_calls=[ToolCall(name="lookup", args={"q": "b"}, id="c1")])
    assert _to_input([m]) == [{"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": '{"q": "b"}'}]


def test_connect_llm_api_switch():
    m = hop.connect_llm("openai", model="m", api_key="k", api="responses", reasoning_effort="low")
    assert isinstance(m, OpenAIResponses) and m.reasoning_effort == "low"
    with pytest.raises(ValueError):
        hop.connect_llm("openai", model="m", api_key="k", api="nope")
    with pytest.raises(ValueError):
        hop.connect_llm("anthropic", model="m", api_key="k", api="responses")


async def test_tool_loop_through_an_agent_replays_reasoning():
    m = OpenAIResponses("m", api_key="k", reasoning_effort="high")
    bodies = []

    async def post_json(path, body, headers=None):
        assert path == "/responses"
        bodies.append(json.loads(json.dumps(body)))
        if len(bodies) == 1:
            return {"output": [{"type": "reasoning", "id": "rs_1", "summary": []},
                               {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "lookup",
                                "arguments": '{"q": "a"}'}]}
        return {"output": [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}]}

    m._http.post_json = post_json
    async with hop.App({"r": hop.Agent("w", llm=m)}, [Tool(lookup, name="lookup")], change_role=False) as app:
        out = await app.submit(app.session("s1", role="r", instruction="task"), "go")
    assert "done" in str(getattr(out, "content", None) or getattr(out, "text", None) or out)
    second = bodies[1]["input"]
    assert [i.get("type") for i in second[-3:]] == ["reasoning", "function_call", "function_call_output"]
