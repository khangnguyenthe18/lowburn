"""Normalized usage record shared by every input adapter."""

from __future__ import annotations

from datetime import UTC, datetime

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, field_validator, model_validator

UNKNOWN_MODEL = "(model not grouped)"

# How a response ended, normalized across providers (see finish.py).
Finish = Literal["complete", "truncated", "context_full", "blocked", "failed"]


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
    # Of output_tokens, how many the model spent reasoning (thinking). Already counted in
    # output_tokens and billed at the output rate; a breakdown, never added on top.
    reasoning_tokens: NonNegativeInt = 0
    requests: NonNegativeInt = 1
    web_search_requests: NonNegativeInt = 0

    batch: bool = False
    fast: bool = False
    us_only: bool = False
    priority_tier: bool = False
    # OpenAI processing tier other than Standard and Batch (flex, priority, ultrafast, scale), whose
    # rates the price table does not have: the row is priced at Standard and the report says so.
    tier: str | None = None
    # True when the record is one request; enables per-request (long-context) pricing.
    per_request: bool = False

    route: str | None = None
    task_id: str | None = None
    task_success: bool | None = None
    # The end customer, user or tenant the request served, for unit cost per customer.
    customer: str | None = None
    # The provider's or the app's id for this request (msg_..., chatcmpl-..., gen-...), so the
    # costliest requests can be looked up in the client's own logs.
    request_id: str | None = None
    # Prompt fingerprint (see prompts.py): size in UTF-8 bytes and one hash per block. No text.
    prompt_bytes: NonNegativeInt | None = None
    prompt_blocks: tuple[str, ...] = ()
    # How the response ended, when the log says; None when unknown.
    finish: Finish | None = None
    # Free-form dimensions for showback (feature, team, env, experiment ...), from the log.
    labels: dict[str, str] = Field(default_factory=dict)
    # Cost the source itself reported (OpenRouter's charge, LiteLLM's spend, usage.cost), in USD.
    # Compared with list price in the report; never used for pricing.
    reported_usd: NonNegativeFloat | None = None

    @field_validator("start", "end")
    @classmethod
    def _utc(cls, value: datetime | None) -> datetime | None:
        """Every time in UTC, so days, periods and windows agree; a time without a zone is UTC."""
        if value is None:
            return None
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)

    @model_validator(mode="after")
    def _reasoning_within_output(self) -> UsageRecord:
        if self.reasoning_tokens > self.output_tokens:
            raise ValueError(f"reasoning_tokens ({self.reasoning_tokens}) exceed output_tokens "
                             f"({self.output_tokens}); reasoning is part of the output count")
        return self

    @property
    def cache_write_tokens(self) -> int:
        return self.cache_write_short_tokens + self.cache_write_long_tokens

    @property
    def total_input_tokens(self) -> int:
        return self.uncached_input_tokens + self.cache_read_tokens + self.cache_write_tokens
