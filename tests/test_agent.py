"""Tests for hoppers.Agent and hoppers.CacheHandle."""

import hoppers as hop
from hoppers.core.agent import Agent, CacheHandle


# ---------------------------------------------------------------------------
# Shared LLM identity
# ---------------------------------------------------------------------------


def _make_llm():
    return hop.connect_llm("openai", model="gpt-4o", api_key="sk-fake")


def test_two_agents_share_same_llm_object() -> None:
    llm = _make_llm()
    guard = Agent("You are a guard.", llm=llm)
    merchant = Agent("You are a merchant.", llm=llm)
    assert guard.llm is merchant.llm


def test_llm_not_copied_on_construction() -> None:
    llm = _make_llm()
    agent = Agent("Role.", llm=llm)
    assert agent.llm is llm


# ---------------------------------------------------------------------------
# Fields stored
# ---------------------------------------------------------------------------


def test_instructions_stored() -> None:
    llm = _make_llm()
    agent = Agent("Guard the gate.", llm=llm)
    assert agent.instructions == "Guard the gate."


def test_no_queue_tool_or_memory_attrs() -> None:
    llm = _make_llm()
    agent = Agent("Role.", llm=llm)
    for forbidden in ("queue", "tools", "memory"):
        assert not hasattr(agent, forbidden), f"Agent should not have attr {forbidden!r}"


# ---------------------------------------------------------------------------
# CacheHandle defaults
# ---------------------------------------------------------------------------


def test_cache_handle_default_prefixes_empty() -> None:
    llm = _make_llm()
    agent = Agent("Role.", llm=llm)
    assert agent.cache.prefixes == []


def test_cache_handle_default_budget_none() -> None:
    llm = _make_llm()
    agent = Agent("Role.", llm=llm)
    assert agent.cache.budget is None


def test_cache_handle_default_namespace_non_empty() -> None:
    llm = _make_llm()
    agent = Agent("Role.", llm=llm)
    assert agent.cache.namespace  # truthy string


def test_cache_handle_eviction_rule_newest_first() -> None:
    llm = _make_llm()
    agent = Agent("Role.", llm=llm)
    assert agent.cache.eviction_rule == "newest-first"


# ---------------------------------------------------------------------------
# Custom cache args round-trip
# ---------------------------------------------------------------------------


def test_custom_namespace_stored() -> None:
    llm = _make_llm()
    agent = Agent("Role.", llm=llm, cache_namespace="my-ns")
    assert agent.cache.namespace == "my-ns"


def test_custom_prefixes_stored() -> None:
    llm = _make_llm()
    agent = Agent("Role.", llm=llm, cache_prefixes=["prefix-a", "prefix-b"])
    assert agent.cache.prefixes == ["prefix-a", "prefix-b"]


def test_custom_budget_stored() -> None:
    llm = _make_llm()
    agent = Agent("Role.", llm=llm, cache_budget=4096)
    assert agent.cache.budget == 4096


# ---------------------------------------------------------------------------
# Public API exports
# ---------------------------------------------------------------------------


def test_agent_exported_from_hoppers() -> None:
    assert hop.Agent is Agent


def test_cache_handle_exported_from_hoppers() -> None:
    assert hop.CacheHandle is CacheHandle
