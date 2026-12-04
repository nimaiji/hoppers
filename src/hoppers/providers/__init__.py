"""Provider adapters: each one speaks a model provider's HTTP API directly."""

from hoppers.providers.anthropic import AnthropicChat
from hoppers.providers.google import GoogleChat
from hoppers.providers.openai import OpenAIChat, OpenAIEmbedder

__all__ = ["AnthropicChat", "GoogleChat", "OpenAIChat", "OpenAIEmbedder"]
