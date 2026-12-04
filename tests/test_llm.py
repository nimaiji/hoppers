"""Tests for hoppers.connect_llm."""

import pytest

from hoppers import ChatModel, connect_embedder, connect_llm


# ---------------------------------------------------------------------------
# Happy-path: each branch returns the expected adapter class
# ---------------------------------------------------------------------------


def test_connect_openai_returns_openai_chat() -> None:
    from hoppers.providers import OpenAIChat

    llm = connect_llm("openai", model="gpt-4o", api_key="sk-fake-key")
    assert isinstance(llm, OpenAIChat)
    assert isinstance(llm, ChatModel)
    assert llm.base_url == "https://api.openai.com/v1"
    assert llm.model == "gpt-4o"


def test_connect_anthropic_returns_anthropic_chat() -> None:
    from hoppers.providers import AnthropicChat

    llm = connect_llm("anthropic", model="claude-sonnet-4-5", api_key="sk-ant-fake")
    assert isinstance(llm, AnthropicChat)


def test_connect_google_returns_google_chat() -> None:
    from hoppers.providers import GoogleChat

    llm = connect_llm("google", model="gemini-2.5-flash", api_key="AIza-fake")
    assert isinstance(llm, GoogleChat)


def test_connect_local_returns_openai_chat() -> None:
    from hoppers.providers import OpenAIChat

    llm = connect_llm("local", model="llama3", base_url="http://localhost:8000/v1")
    assert isinstance(llm, OpenAIChat)
    assert llm.name == "local"
    assert llm.base_url == "http://localhost:8000/v1"


def test_connect_vllm_defaults_to_its_openai_server() -> None:
    from hoppers.providers import OpenAIChat

    llm = connect_llm("vllm", model="meta-llama/Llama-3.1-8B")
    assert isinstance(llm, OpenAIChat)
    assert llm.base_url == "http://localhost:8000/v1"
    assert llm.name == "vllm"
    assert llm.model == "meta-llama/Llama-3.1-8B"


def test_connect_sglang_defaults_to_its_openai_server() -> None:
    from hoppers.providers import OpenAIChat

    llm = connect_llm("sglang", model="meta-llama/Llama-3.1-8B")
    assert isinstance(llm, OpenAIChat)
    assert llm.base_url == "http://localhost:30000/v1"
    assert llm.name == "sglang"


def test_connect_vllm_base_url_and_key_override() -> None:
    llm = connect_llm(
        "vllm",
        model="m",
        base_url="http://gpu-box:8000/v1",
        api_key="secret",
        temperature=0.0,
    )
    assert llm.base_url == "http://gpu-box:8000/v1"  # type: ignore[attr-defined]
    assert llm.params["temperature"] == 0.0


# ---------------------------------------------------------------------------
# kwargs are forwarded
# ---------------------------------------------------------------------------


def test_connect_openai_kwargs_forwarded() -> None:
    llm = connect_llm("openai", model="gpt-4o", api_key="sk-fake", temperature=0.0)
    assert llm.params["temperature"] == 0.0


def test_connect_embedder_local() -> None:
    from hoppers.memory import Embedder

    emb = connect_embedder("local", model="nomic-embed-text", base_url="http://localhost:11434/v1")
    assert isinstance(emb, Embedder)


def test_connect_embedder_unknown_company() -> None:
    with pytest.raises(ValueError, match="local"):
        connect_embedder("anthropic", model="x")


# ---------------------------------------------------------------------------
# Unknown company: message must contain every known name
# ---------------------------------------------------------------------------


def test_unknown_company_raises_value_error() -> None:
    with pytest.raises(ValueError) as exc_info:
        connect_llm("cohere", model="command-r")
    msg = str(exc_info.value)
    for name in ("openai", "anthropic", "google", "local", "vllm", "sglang"):
        assert name in msg, f"Expected {name!r} in error message: {msg}"


# ---------------------------------------------------------------------------
# Missing required arguments
# ---------------------------------------------------------------------------


def test_openai_missing_api_key_raises() -> None:
    with pytest.raises(ValueError, match="api_key"):
        connect_llm("openai", model="gpt-4o")


def test_anthropic_missing_api_key_raises() -> None:
    with pytest.raises(ValueError, match="api_key"):
        connect_llm("anthropic", model="claude-3-5-sonnet-20241022")


def test_google_missing_api_key_raises() -> None:
    with pytest.raises(ValueError, match="api_key"):
        connect_llm("google", model="gemini-1.5-pro")


def test_local_missing_base_url_raises() -> None:
    with pytest.raises(ValueError, match="base_url"):
        connect_llm("local", model="llama3")
