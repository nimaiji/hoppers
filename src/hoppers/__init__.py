"""Hoppers: library for fast multi-agent software."""

from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("hoppers")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0+unknown"

from hoppers.core.message import Message, Prompt, ToolCall
from hoppers.llm import ChatModel, Chunk, Reply, Usage, connect_embedder, connect_llm
from hoppers.providers._http import ProviderError
from hoppers.core.agent import Agent, CacheHandle
from hoppers.core.session import Session
from hoppers.core.queue import Queue, SessionQueue, connect_queue
from hoppers.core.zmq_queue import ZmqBroker, ZmqQueue
from hoppers.tools import Tool, ToolRegistry, ToolResult, tool
from hoppers.memory import Embedder, InMemoryStore, Memory, MemoryStore, SQLiteMemoryStore
from hoppers.core.prompt import Compacting, FullHistory, LLMSummarizer, MemoryPolicy, TokenBudget
from hoppers.snapshot import Snapshot, SnapshotError, restore, snapshot
from hoppers.sessions import InMemorySessionStore, SessionConflict, SessionStore, SQLiteSessionStore
from hoppers.core.app import App, Event, Result
from hoppers.core.measure import TurnRecord
from hoppers.cache import CachedChatModel
from hoppers.refs import RefError, Refs
from hoppers.flow import Flow, Skipped
from hoppers.swarm import Outcome, Swarm, SwarmError, SwarmEvent
from hoppers.swarm import research as research_swarm
from hoppers.llm import CallContext, current_call
from hoppers.guard import Budget, BudgetExceeded, CircuitBreaker, CircuitOpen
from hoppers.observe import CostTracker, JsonFormatter, LoggingObserver, Observer, Price

__all__ = [
    "__version__",
    "connect_llm",
    "connect_embedder",
    "ChatModel",
    "Chunk",
    "Reply",
    "Usage",
    "ProviderError",
    "Message",
    "Prompt",
    "ToolCall",
    "Agent",
    "CacheHandle",
    "Session",
    "Queue",
    "SessionQueue",
    "connect_queue",
    "ZmqBroker",
    "ZmqQueue",
    "tool",
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "Memory",
    "MemoryStore",
    "InMemoryStore",
    "Embedder",
    "MemoryPolicy",
    "FullHistory",
    "Compacting",
    "TokenBudget",
    "LLMSummarizer",
    "Snapshot",
    "SnapshotError",
    "snapshot",
    "restore",
    "SessionStore",
    "InMemorySessionStore",
    "SQLiteSessionStore",
    "SessionConflict",
    "SQLiteMemoryStore",
    "App",
    "Event",
    "Result",
    "TurnRecord",
    "CachedChatModel",
    "Refs",
    "RefError",
    "Flow",
    "Skipped",
    "Swarm",
    "research_swarm",
    "Outcome",
    "SwarmEvent",
    "SwarmError",
    "CallContext",
    "current_call",
    "Observer",
    "LoggingObserver",
    "JsonFormatter",
    "CostTracker",
    "Price",
    "Budget",
    "BudgetExceeded",
    "CircuitBreaker",
    "CircuitOpen",
]
