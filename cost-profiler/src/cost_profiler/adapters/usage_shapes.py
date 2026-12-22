"""Token counts out of the usage objects that providers and frameworks return.

Every reader gives the same disjoint fields as UsageRecord. The difference that matters is whether the
input count already includes cached tokens: OpenAI, Gemini, LangChain and the current AI SDK include
them, Claude's own input_tokens leaves them out. request_log's docstring lists the shapes.
"""

from __future__ import annotations

import math
import re
from typing import Any

_OPENAI_MODEL = re.compile(r"^(?:gpt-|chatgpt-|codex-|o\d+(?:-|$))")
_CLAUDE_CACHE_FIELDS = ("cache_creation_input_tokens", "cache_read_input_tokens", "cache_creation")
_AI_SDK_FIELDS = ("inputTokens", "outputTokens", "promptTokens", "completionTokens", "inputTokenDetails")


def to_int(value: Any) -> int:
    if value is None or value == "":
        return 0
    if type(value) is int:
        return value
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"cannot read {value!r} as a count")
    return int(number)


def _first(source: dict, *names: str) -> Any:
    """The first value that is there, so a present 0 wins over a later name."""
    return next((source[name] for name in names if source.get(name) not in (None, "")), None)


def _part(usage: dict, name: str) -> dict:
    value = usage.get(name)
    return value if isinstance(value, dict) else {}


def provider_from_model(model: str) -> str:
    """The provider a bare model name belongs to, or 'unknown'."""
    name = model.strip().lower().removeprefix("models/")
    if name.startswith("claude"):
        return "anthropic"
    if name.startswith("gemini"):
        return "google"
    if _OPENAI_MODEL.match(name):
        return "openai"
    return "unknown"


def usage_shape(usage: dict) -> str | None:
    """Whose field names the usage object uses, whatever the row says the provider was: a gateway can
    put one provider's model behind another's response format."""
    if "prompt_token_count" in usage or "promptTokenCount" in usage:
        return "google"
    if any(name in usage for name in _AI_SDK_FIELDS):
        return "ai-sdk"
    if "input_token_details" in usage or "output_token_details" in usage:
        return "langchain"
    if "prompt_tokens" in usage or "completion_tokens" in usage or "input_tokens_details" in usage:
        return "openai"
    if "reasoning_tokens" in _part(usage, "output_tokens_details"):
        return "openai"       # Responses API; Anthropic names the breakdown thinking_tokens
    if any(name in usage for name in _CLAUDE_CACHE_FIELDS):
        return "anthropic"
    return None


def shape_provider(usage: dict) -> str | None:
    """The provider a usage object's field names prove. A framework's names prove nothing."""
    shape = usage_shape(usage)
    return shape if shape in ("google", "openai", "anthropic") else None


def _disjoint(total_in: int, read: int, short: int, long_: int, output: int, reasoning: int) -> dict[str, int]:
    """Fields for an input count that includes cache reads and writes."""
    return {
        "uncached_input_tokens": max(0, total_in - read - short - long_),
        "cache_read_tokens": read,
        "cache_write_short_tokens": short,
        "cache_write_long_tokens": long_,
        "output_tokens": output,
        "reasoning_tokens": min(output, reasoning),
    }


def anthropic_tokens(usage: dict) -> dict[str, int]:
    creation = _part(usage, "cache_creation")
    if creation:
        short = to_int(creation.get("ephemeral_5m_input_tokens"))
        long_ = to_int(creation.get("ephemeral_1h_input_tokens"))
    else:
        short, long_ = to_int(usage.get("cache_creation_input_tokens")), 0
    output = to_int(usage.get("output_tokens"))
    return {
        "uncached_input_tokens": to_int(usage.get("input_tokens")),
        "cache_read_tokens": to_int(usage.get("cache_read_input_tokens")),
        "cache_write_short_tokens": short,
        "cache_write_long_tokens": long_,
        "output_tokens": output,
        "reasoning_tokens": min(output, to_int(_part(usage, "output_tokens_details").get("thinking_tokens"))),
        "web_search_requests": to_int(_part(usage, "server_tool_use").get("web_search_requests")),
    }


def _openai_writes(details: dict) -> tuple[int, int]:
    """Cache writes as (30-minute, 12-hour) tokens. Writes without a retention breakdown are
    counted as 30-minute writes, the cheaper rate."""
    written = to_int(details.get("cache_write_tokens"))
    long_ = min(written, to_int(_part(details, "cache_write_tokens_details").get("ttl_12h_tokens")))
    return written - long_, long_


def openai_tokens(usage: dict) -> dict[str, int]:
    chat = "prompt_tokens" in usage          # Chat Completions, else the Responses API
    total_in = to_int(usage.get("prompt_tokens" if chat else "input_tokens"))
    output = to_int(usage.get("completion_tokens" if chat else "output_tokens"))
    in_details = _part(usage, "prompt_tokens_details" if chat else "input_tokens_details")
    out_details = _part(usage, "completion_tokens_details" if chat else "output_tokens_details")
    short, long_ = _openai_writes(in_details)
    return _disjoint(total_in, to_int(in_details.get("cached_tokens")), short, long_, output,
                     to_int(out_details.get("reasoning_tokens")))


def gemini_tokens(usage: dict) -> dict[str, int]:
    """Gemini counts cached tokens inside prompt_token_count and bills thinking as output.
    Implicit caching reports no cache writes, so none are recorded."""
    def field(snake: str, camel: str) -> int:
        return to_int(usage.get(snake, usage.get(camel)))

    prompt = field("prompt_token_count", "promptTokenCount")
    tool_prompt = field("tool_use_prompt_token_count", "toolUsePromptTokenCount")
    cached = field("cached_content_token_count", "cachedContentTokenCount")
    thoughts = field("thoughts_token_count", "thoughtsTokenCount")
    return {
        "uncached_input_tokens": max(0, prompt + tool_prompt - cached),
        "cache_read_tokens": cached,
        "output_tokens": field("candidates_token_count", "candidatesTokenCount") + thoughts,
        "reasoning_tokens": thoughts,
    }


def ai_sdk_tokens(usage: dict, provider: str) -> dict[str, int]:
    """The provider's own usage in `raw` is read when it is there: it is what was billed. Without it,
    inputTokens is all input, except that AI SDK 5 passed Claude's uncached count through as inputTokens
    and gave cache reads beside it, with no inputTokenDetails."""
    raw = _part(usage, "raw")
    if raw and usage_shape(raw) not in (None, "ai-sdk"):
        return tokens_of(provider, raw)
    details = _part(usage, "inputTokenDetails")
    total_in = to_int(_first(usage, "inputTokens", "promptTokens"))
    read = to_int(details.get("cacheReadTokens") if details else usage.get("cachedInputTokens"))
    if provider == "anthropic" and not details:
        total_in += read
    reasoning = _first(_part(usage, "outputTokenDetails"), "reasoningTokens")
    return _disjoint(total_in, read, to_int(details.get("cacheWriteTokens")), 0,
                     to_int(_first(usage, "outputTokens", "completionTokens")),
                     to_int(reasoning if reasoning is not None else usage.get("reasoningTokens")))


def langchain_tokens(usage: dict) -> dict[str, int]:
    details = _part(usage, "input_token_details")
    long_ = to_int(details.get("ephemeral_1h_input_tokens"))
    written = max(to_int(details.get("cache_creation")), to_int(details.get("ephemeral_5m_input_tokens")) + long_)
    return _disjoint(to_int(usage.get("input_tokens")), to_int(details.get("cache_read")), written - long_, long_,
                     to_int(usage.get("output_tokens")), to_int(_part(usage, "output_token_details").get("reasoning")))


def tokens_of(provider: str, usage: dict) -> dict[str, int]:
    """Token counts read by the usage object's own field names, falling back to the provider."""
    shape = usage_shape(usage) or provider
    if shape == "google":
        return gemini_tokens(usage)
    if shape == "ai-sdk":
        return ai_sdk_tokens(usage, provider)
    if shape == "langchain":
        return langchain_tokens(usage)
    if shape == "openai":
        return openai_tokens(usage)
    return anthropic_tokens(usage)


# Columns -----------------------------------------------------------------------------------

_UNCACHED = ("uncached_input_tokens", "input_uncached_tokens")
_TOTAL_INPUT = ("prompt_tokens", "input_tokens", "inputTokens", "promptTokens")
_CACHE_READ = ("cache_read_tokens", "cache_read_input_tokens", "cached_tokens", "cached_input_tokens",
               "input_cached_tokens", "cachedInputTokens", "cacheReadTokens")
_CACHE_WRITE = ("cache_write_short_tokens", "cache_creation_input_tokens", "cache_write_tokens",
                "input_cache_write_tokens", "cacheWriteTokens")
_CACHE_WRITE_LONG = ("cache_write_long_tokens",)
_OUTPUT = ("output_tokens", "completion_tokens", "outputTokens", "completionTokens")
_REASONING = ("reasoning_tokens", "reasoningTokens")
_GEMINI = ("prompt_token_count", "promptTokenCount", "candidates_token_count", "candidatesTokenCount",
           "cached_content_token_count", "cachedContentTokenCount", "thoughts_token_count", "thoughtsTokenCount",
           "tool_use_prompt_token_count", "toolUsePromptTokenCount")
TOKEN_COLUMNS = (*_UNCACHED, *_TOTAL_INPUT, *_CACHE_READ, *_CACHE_WRITE, *_CACHE_WRITE_LONG, *_OUTPUT, *_REASONING,
                 *_GEMINI, "web_search_requests")


def has_token_columns(row: dict) -> bool:
    return any(row.get(name) not in (None, "") for name in TOKEN_COLUMNS)


def flat_tokens(row: dict, provider: str) -> dict[str, int]:
    """Token counts in columns of their own. uncached_input_tokens is what it says. Any other input
    column is read as its provider means it: input_tokens on a Claude row leaves cached tokens out,
    every other one includes them."""
    row = {name: row[name] for name in TOKEN_COLUMNS if row.get(name) not in (None, "")}
    if any(name in row for name in _GEMINI):
        return gemini_tokens(row)
    read, short = to_int(_first(row, *_CACHE_READ)), to_int(_first(row, *_CACHE_WRITE))
    long_ = to_int(_first(row, *_CACHE_WRITE_LONG))
    uncached = _first(row, *_UNCACHED)
    if uncached is None:
        total = to_int(_first(row, *_TOTAL_INPUT))
        beside = provider == "anthropic" and "prompt_tokens" not in row
        uncached = total if beside or total < 0 else max(0, total - read - short - long_)
    return {
        "uncached_input_tokens": to_int(uncached),
        "cache_read_tokens": read,
        "cache_write_short_tokens": short,
        "cache_write_long_tokens": long_,
        "output_tokens": to_int(_first(row, *_OUTPUT)),
        "reasoning_tokens": to_int(_first(row, *_REASONING)),
        "web_search_requests": to_int(row.get("web_search_requests")),
    }
