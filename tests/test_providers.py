"""Wire-level tests for the provider adapters, against a mocked HTTP transport."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable

import httpx
import pytest

from hoppers.core.message import Message, Prompt, ToolCall
from hoppers.llm import ChatModel, Reply
from hoppers.providers import AnthropicChat, GoogleChat, OpenAIChat, OpenAIEmbedder
from hoppers.providers._http import ProviderError
from hoppers.tools import tool


@tool
def speak(text: str) -> str:
    """Say something."""
    return text


def _mock(model: Any, handler: Callable[[httpx.Request], httpx.Response]) -> list[httpx.Request]:
    """Route *model*'s HTTP calls to *handler*; return the list of requests seen."""
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    http = model._http
    http._client = httpx.AsyncClient(
        base_url=http.base_url, headers=http.headers, transport=httpx.MockTransport(wrapped)
    )
    http._loop = asyncio.get_running_loop()
    return seen


def _sse(events: list[tuple[str | None, Any]]) -> httpx.Response:
    lines = []
    for event, data in events:
        if event:
            lines.append(f"event: {event}")
        lines.append(f"data: {data if isinstance(data, str) else json.dumps(data)}")
        lines.append("")
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content="\n".join(lines) + "\n"
    )


def _history_prompt() -> Prompt:
    return Prompt(
        system=["You are a guard.", "Watch the gate."],
        messages=[
            Message(author="user", content="A stranger approaches"),
            Message(
                author="agent",
                content="",
                tool_calls=[
                    ToolCall(name="speak", args={"text": "halt"}, id="tc1"),
                    ToolCall(name="speak", args={"text": "who goes"}, id="tc2"),
                ],
            ),
            Message(author="tool", content="halt", tool_call_id="tc1"),
            Message(author="tool", content="boom", tool_call_id="tc2", failed=True),
        ],
    )


async def _collect(model: ChatModel, prompt: Any, tools: Any = ()) -> tuple[list[str], Reply]:
    texts: list[str] = []
    reply: Reply | None = None
    async for chunk in model.stream(prompt, tools):
        if chunk.text:
            texts.append(chunk.text)
        if chunk.reply is not None:
            reply = chunk.reply
    assert reply is not None
    return texts, reply


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------


async def test_openai_request_shape() -> None:
    llm = OpenAIChat("gpt-x", api_key="sk-1", temperature=0.2)
    seen = _mock(
        llm,
        lambda r: httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
        ),
    )
    reply = await llm.complete(_history_prompt(), [speak])
    assert reply.content == "ok"

    req = seen[0]
    assert req.url.path == "/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer sk-1"
    body = json.loads(req.content)
    assert body["model"] == "gpt-x"
    assert body["temperature"] == 0.2
    assert [m["role"] for m in body["messages"]] == [
        "system", "system", "user", "assistant", "tool", "tool",
    ]
    assistant = body["messages"][3]
    assert assistant["tool_calls"][0]["function"] == {
        "name": "speak",
        "arguments": json.dumps({"text": "halt"}),
    }
    assert body["messages"][4] == {"role": "tool", "tool_call_id": "tc1", "content": "halt"}
    assert body["tools"][0]["function"]["name"] == "speak"
    assert body["tools"][0]["function"]["parameters"]["required"] == ["text"]


async def test_openai_complete_parses_tool_calls_and_usage() -> None:
    llm = OpenAIChat("gpt-x", api_key="sk-1")
    _mock(
        llm,
        lambda r: httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "speak", "arguments": '{"text": "hi"}'},
                                }
                            ],
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 5,
                    "prompt_tokens_details": {"cached_tokens": 32},
                },
            },
        ),
    )
    reply = await llm.complete("hello", [speak])
    assert reply.content == ""
    assert reply.tool_calls == [ToolCall(name="speak", args={"text": "hi"}, id="call_1")]
    assert (reply.usage.prompt_tokens, reply.usage.cached_tokens) == (50, 32)
    assert reply.usage.output_tokens == 5


async def test_openai_stream_merges_deltas() -> None:
    llm = OpenAIChat("m", base_url="http://localhost:8000/v1")
    events = [
        (None, {"choices": [{"delta": {"role": "assistant", "content": "Hal"}}]}),
        (None, {"choices": [{"delta": {"content": "t!"}}]}),
        (None, {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "c1", "function": {"name": "speak", "arguments": '{"te'}}
        ]}}]}),
        (None, {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": 'xt": "halt"}'}}
        ]}}]}),
        (None, {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 3}}),
        (None, "[DONE]"),
    ]
    seen = _mock(llm, lambda r: _sse(events))
    texts, reply = await _collect(llm, "go", [speak])
    assert texts == ["Hal", "t!"]
    assert reply.content == "Halt!"
    assert reply.tool_calls == [ToolCall(name="speak", args={"text": "halt"}, id="c1")]
    assert reply.usage.prompt_tokens == 9
    assert reply.usage.cached_tokens is None
    body = json.loads(seen[0].content)
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert "authorization" not in seen[0].headers


async def test_openai_invalid_arguments_kept_for_the_tool() -> None:
    llm = OpenAIChat("m", api_key="k")
    _mock(
        llm,
        lambda r: httpx.Response(200, json={"choices": [{"message": {"tool_calls": [
            {"id": "c", "function": {"name": "speak", "arguments": "{not json"}}
        ]}}]}),
    )
    reply = await llm.complete("x")
    assert reply.tool_calls[0].args == {"_invalid_arguments": "{not json"}


async def test_error_status_raises_provider_error() -> None:
    llm = OpenAIChat("m", api_key="k", max_retries=0)
    _mock(llm, lambda r: httpx.Response(401, json={"error": {"message": "bad key"}}))
    with pytest.raises(ProviderError) as info:
        await llm.complete("x")
    assert info.value.status == 401
    assert "bad key" in str(info.value)


async def test_rate_limit_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = OpenAIChat("m", api_key="k", max_retries=2)
    monkeypatch.setattr(llm._http, "_backoff", lambda attempt: asyncio.sleep(0))
    answers = iter(
        [
            httpx.Response(429, json={}),
            httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}),
        ]
    )
    seen = _mock(llm, lambda r: next(answers))
    assert (await llm.complete("x")).content == "ok"
    assert len(seen) == 2


async def test_batch_keeps_order_and_isolates_failures() -> None:
    llm = OpenAIChat("m", api_key="k", max_retries=0)

    def handler(r: httpx.Request) -> httpx.Response:
        text = json.loads(r.content)["messages"][-1]["content"]
        if text == "bad":
            return httpx.Response(400, json={"error": "nope"})
        return httpx.Response(200, json={"choices": [{"message": {"content": text.upper()}}]})

    _mock(llm, handler)
    out = await llm.batch(["a", "bad", "c"])
    assert isinstance(out[0], Reply) and out[0].content == "A"
    assert isinstance(out[1], ProviderError)
    assert isinstance(out[2], Reply) and out[2].content == "C"


async def test_embedder_returns_vectors_in_order() -> None:
    emb = OpenAIEmbedder("e", base_url="http://localhost:11434/v1")
    _mock(
        emb,
        lambda r: httpx.Response(200, json={"data": [
            {"index": 1, "embedding": [0.0, 1.0]},
            {"index": 0, "embedding": [1.0, 0.0]},
        ]}),
    )
    assert await emb.embed(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------


async def test_anthropic_request_shape() -> None:
    llm = AnthropicChat("claude-x", api_key="ak", cache_prompt=True, stop=["END"])
    seen = _mock(
        llm,
        lambda r: httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}]}),
    )
    await llm.complete(_history_prompt(), [speak])
    req = seen[0]
    assert req.url.path == "/v1/messages"
    assert req.headers["x-api-key"] == "ak"
    assert req.headers["anthropic-version"] == "2023-06-01"
    body = json.loads(req.content)
    assert body["max_tokens"] == 4096
    assert body["stop_sequences"] == ["END"]
    assert [b["text"] for b in body["system"]] == ["You are a guard.", "Watch the gate."]
    assert body["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    tool_uses = body["messages"][1]["content"]
    assert [b["type"] for b in tool_uses] == ["tool_use", "tool_use"]
    results = body["messages"][2]["content"]
    assert results[0] == {
        "type": "tool_result", "tool_use_id": "tc1", "content": "halt", "is_error": False,
    }
    assert results[1]["is_error"] is True
    assert body["tools"][0]["input_schema"]["properties"]["text"] == {"type": "string"}


async def test_anthropic_complete_parses_blocks_and_usage() -> None:
    llm = AnthropicChat("claude-x", api_key="ak")
    _mock(
        llm,
        lambda r: httpx.Response(200, json={
            "content": [
                {"type": "text", "text": "Halt."},
                {"type": "tool_use", "id": "tu1", "name": "speak", "input": {"text": "halt"}},
            ],
            "usage": {
                "input_tokens": 10,
                "cache_read_input_tokens": 100,
                "cache_creation_input_tokens": 5,
                "output_tokens": 7,
            },
        }),
    )
    reply = await llm.complete("x", [speak])
    assert reply.content == "Halt."
    assert reply.tool_calls == [ToolCall(name="speak", args={"text": "halt"}, id="tu1")]
    assert reply.usage.prompt_tokens == 115
    assert reply.usage.cached_tokens == 100


async def test_anthropic_stream() -> None:
    llm = AnthropicChat("claude-x", api_key="ak")
    events = [
        ("message_start", {"type": "message_start", "message": {"usage": {
            "input_tokens": 3, "cache_read_input_tokens": 20, "output_tokens": 1}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "text_delta", "text": "Ha"}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "text_delta", "text": "lt"}}),
        ("content_block_start", {"type": "content_block_start", "index": 1,
                                 "content_block": {"type": "tool_use", "id": "tu1",
                                                   "name": "speak", "input": {}}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                 "delta": {"type": "input_json_delta", "partial_json": '{"text":'}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                 "delta": {"type": "input_json_delta", "partial_json": ' "x"}'}}),
        ("message_delta", {"type": "message_delta", "usage": {"output_tokens": 12}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    _mock(llm, lambda r: _sse(events))
    texts, reply = await _collect(llm, "go", [speak])
    assert texts == ["Ha", "lt"]
    assert reply.tool_calls == [ToolCall(name="speak", args={"text": "x"}, id="tu1")]
    assert reply.usage.prompt_tokens == 23
    assert reply.usage.cached_tokens == 20
    assert reply.usage.output_tokens == 12


async def test_anthropic_stream_error_event_raises() -> None:
    llm = AnthropicChat("claude-x", api_key="ak")
    _mock(llm, lambda r: _sse([("error", {"type": "error", "error": {"type": "overloaded_error"}})]))
    with pytest.raises(ProviderError, match="overloaded"):
        await _collect(llm, "go")


# ---------------------------------------------------------------------------
# Google
# ---------------------------------------------------------------------------


async def test_google_request_shape_and_thought_signature_round_trip() -> None:
    llm = GoogleChat("gemini-x", api_key="gk", temperature=0.1, max_tokens=100)
    first = {
        "candidates": [{"content": {"role": "model", "parts": [
            {"functionCall": {"name": "speak", "args": {"text": "halt"}},
             "thoughtSignature": "SIG"},
        ]}}],
        "usageMetadata": {"promptTokenCount": 40, "cachedContentTokenCount": 30,
                          "candidatesTokenCount": 2},
    }
    seen = _mock(llm, lambda r: httpx.Response(200, json=first))
    reply = await llm.complete(Prompt(system=["Guard."], messages=[
        Message(author="user", content="hi")]), [speak])

    req = seen[0]
    assert req.url.path == "/v1beta/models/gemini-x:generateContent"
    assert req.headers["x-goog-api-key"] == "gk"
    body = json.loads(req.content)
    assert body["systemInstruction"] == {"parts": [{"text": "Guard."}]}
    assert body["generationConfig"] == {"temperature": 0.1, "maxOutputTokens": 100}
    decl = body["tools"][0]["functionDeclarations"][0]
    assert decl["name"] == "speak"
    assert decl["parametersJsonSchema"]["required"] == ["text"]

    call = reply.tool_calls[0]
    assert call.name == "speak" and call.args == {"text": "halt"}
    assert call.meta == {"thought_signature": "SIG"}
    assert (reply.usage.prompt_tokens, reply.usage.cached_tokens) == (40, 30)

    # Send the call and its result back: signature and function name travel with them.
    history = Prompt(messages=[
        Message(author="user", content="hi"),
        reply.message,
        Message(author="tool", content="halt", tool_call_id=call.id),
    ])
    await llm.complete(history, [speak])
    contents = json.loads(seen[1].content)["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user"]
    part = contents[1]["parts"][0]
    assert part["thoughtSignature"] == "SIG"
    assert "id" not in part["functionCall"]  # Gemini sent none, so none goes back
    assert contents[2]["parts"][0]["functionResponse"] == {
        "name": "speak", "response": {"result": "halt"},
    }


async def test_google_stream() -> None:
    llm = GoogleChat("gemini-x", api_key="gk")
    events = [
        (None, {"candidates": [{"content": {"parts": [{"text": "Hel"}]}}]}),
        (None, {"candidates": [{"content": {"parts": [{"text": "lo", "thought": False},
                                                       {"text": "hidden", "thought": True}]}}]}),
        (None, {"candidates": [{"content": {"parts": [{"text": ""}]}}],
                "usageMetadata": {"promptTokenCount": 8}}),
    ]
    seen = _mock(llm, lambda r: _sse(events))
    texts, reply = await _collect(llm, "x")
    assert texts == ["Hel", "lo"]
    assert reply.content == "Hello"
    assert reply.usage.prompt_tokens == 8
    assert seen[0].url.path.endswith(":streamGenerateContent")
    assert seen[0].url.params["alt"] == "sse"
