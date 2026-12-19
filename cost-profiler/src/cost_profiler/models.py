"""Normalized usage record shared by every input adapter."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, NonNegativeInt

UNKNOWN_MODEL = "(model not grouped)"


class InputError(ValueError):
    """An input file could not be parsed. The message names the file and location."""


class UsageRecord(BaseModel):
    """One normalized usage row: either a single request or an aggregated bucket.

    Token fields are disjoint: total prompt size is the sum of the four input fields.
    "short"/"long" cache writes map to Anthropic 5m/1h and OpenAI 30m/12h retention.
    """

    model_config = ConfigDict(frozen=True)

    provider: str
    model: str
    start: datetime | None = None
    end: datetime | None = None

    uncached_input_tokens: NonNegativeInt = 0
    cache_read_tokens: NonNegativeInt = 0
    cache_write_short_tokens: NonNegativeInt = 0
    cache_write_long_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0
    requests: NonNegativeInt = 1
    web_search_requests: NonNegativeInt = 0

    batch: bool = False
    fast: bool = False
    us_only: bool = False
    priority_tier: bool = False
    # True when the record is one request; enables per-request (long-context) pricing.
    per_request: bool = False

    route: str | None = None
    task_id: str | None = None
    task_success: bool | None = None
    # The end customer, user or tenant the request served, for unit cost per customer.
    customer: str | None = None
    # Prompt fingerprint (see prompts.py): size in UTF-8 bytes and one hash per block. No text.
    prompt_bytes: NonNegativeInt | None = None
    prompt_blocks: tuple[str, ...] = ()

    @property
    def cache_write_tokens(self) -> int:
        return self.cache_write_short_tokens + self.cache_write_long_tokens

    @property
    def total_input_tokens(self) -> int:
        return self.uncached_input_tokens + self.cache_read_tokens + self.cache_write_tokens
