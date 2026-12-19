"""Price table loading and per-record cost calculation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from importlib import resources
from pathlib import Path

from pydantic import BaseModel, Field, NonNegativeFloat, ValidationError

from .models import InputError, UsageRecord

_PER_MILLION = 1_000_000
STALE_PRICE_DAYS = 60

# Gateway and cloud wrapping around a model name. Only unmistakable forms are unwrapped.
_ROUTER_VARIANTS = ("nitro", "floor", "online", "thinking", "extended", "beta", "exacto")  # OpenRouter ":nitro"
_BEDROCK_VERSION = re.compile(r"-v\d+(?::\d+)?$")                                          # ...-v1:0
_BEDROCK_PREFIX = re.compile(r"^(?:(?:us|eu|apac|global|jp|au|ca|us-gov)\.)?(?:anthropic|google|openai)\.")
_GATEWAYS = (
    ("arn:aws:bedrock:", "Amazon Bedrock"), ("bedrock/", "Amazon Bedrock"),
    ("vertex_ai/", "Google Vertex AI"), ("projects/", "Google Vertex AI"), ("publishers/", "Google Vertex AI"),
    ("openrouter/", "OpenRouter"),
)


def canonical_model(model: str) -> str:
    """The model name with gateway and cloud wrapping removed, for price lookup: Bedrock ARNs,
    inference profiles and version suffixes (us.anthropic.claude-sonnet-4-5-20250929-v1:0),
    Vertex resource paths (publishers/anthropic/models/claude-opus-4-5@20251101), router prefixes
    (openrouter/anthropic/..., bedrock/..., vertex_ai/...), OpenRouter variants (:nitro) and
    dotted Claude versions (anthropic/claude-sonnet-4.5). OpenRouter's :free variants are kept,
    so they stay unpriced instead of being charged at list price."""
    name = model.strip().lower().rsplit("/", 1)[-1]
    head, sep, variant = name.rpartition(":")
    if sep and variant in _ROUTER_VARIANTS:
        name = head
    name = _BEDROCK_PREFIX.sub("", _BEDROCK_VERSION.sub("", name))
    return name.replace(".", "-") if name.startswith("claude-") else name


def gateway_of(model: str) -> str | None:
    """The cloud or router a model name shows it went through, when the name makes that plain."""
    name = model.strip().lower()
    for prefix, gateway in _GATEWAYS:
        if name.startswith(prefix):
            return gateway
    if _BEDROCK_PREFIX.match(name):
        return "Amazon Bedrock"
    return "Google Vertex AI" if name.startswith("claude-") and "@" in name else None  # claude-...@20251101


class TokenRates(BaseModel):
    """USD per million tokens."""

    input: NonNegativeFloat
    cache_write_short: NonNegativeFloat
    cache_write_long: NonNegativeFloat
    cache_read: NonNegativeFloat
    output: NonNegativeFloat


class LongContextRates(TokenRates):
    """Rates for a request whose prompt (all input fields summed) exceeds the threshold."""

    threshold_input_tokens: int = Field(gt=0)


class FastRates(BaseModel):
    input: NonNegativeFloat
    output: NonNegativeFloat


class ModelPrice(TokenRates):
    provider: str
    long_context: LongContextRates | None = None
    fast: FastRates | None = None
    us_only_multiplier: float = Field(default=1.0, ge=1.0)
    # Shortest prompt the provider caches at all, when known. Requests under it cannot read
    # the cache, so the caching estimate leaves them out.
    min_cache_tokens: int | None = Field(default=None, gt=0)
    # Last day these rates apply, for prices with an announced change. Records dated
    # after it are still priced here, with a note that the cost is likely understated.
    valid_until: date | None = None
    # The next cheaper tier the provider sells in the same line, for the right-sizing what-if.
    smaller: str | None = None
    # A newer model in the same line (same tier), for the "newer model costs less" what-if.
    newer: str | None = None
    # How many times the tokens the same text counts as on `newer`: above 1 when the newer
    # model's tokenizer splits text finer (Claude models before Opus 4.7 to later ones: ~1.3).
    newer_token_factor: float = Field(default=1.0, ge=0.5, le=3.0)


class ProviderPrice(BaseModel):
    web_search_usd_per_1k: NonNegativeFloat = 0.0


class PriceTable(BaseModel):
    verified_on: date
    sources: list[str]
    notes: str = ""
    batch_discount: float = Field(default=0.5, ge=0.0, lt=1.0)
    providers: dict[str, ProviderPrice] = Field(default_factory=dict)
    models: dict[str, ModelPrice]

    def lookup(self, model: str) -> tuple[str, ModelPrice] | None:
        """The ID as given, then with gateway wrapping removed (canonical_model)."""
        found = self._match(model)
        if found is None and (canonical := canonical_model(model)) != model:
            found = self._match(canonical)
        return found

    def _match(self, model: str) -> tuple[str, ModelPrice] | None:
        """Exact match first, then the longest key that prefixes the ID at a '-' or '@'
        boundary, so date-suffixed IDs (claude-haiku-4-5-20251001) resolve."""
        if model in self.models:
            return model, self.models[model]
        candidates = [
            key for key in self.models
            if model.startswith(key) and model[len(key)] in "-@"
        ]
        if not candidates:
            return None
        best = max(candidates, key=len)
        return best, self.models[best]

    def merged_with(self, override: PriceTable) -> PriceTable:
        """Override entries win; used to add or correct prices with --pricing."""
        return PriceTable(
            verified_on=override.verified_on,
            sources=[*self.sources, *override.sources],
            notes=override.notes or self.notes,
            batch_discount=override.batch_discount,
            providers={**self.providers, **override.providers},
            models={**self.models, **override.models},
        )


def stale_price_note(table: PriceTable, today: date | None = None, days: int = STALE_PRICE_DAYS) -> str | None:
    """A warning when the table was last checked more than `days` ago, else None."""
    age = ((today or date.today()) - table.verified_on).days
    if age <= days:
        return None
    return (f"The price table was checked {age} days ago ({table.verified_on.isoformat()}); "
            "list prices may have changed. Re-check them, or pass current rates with --pricing.")


def _check_links(table: PriceTable, source: str) -> PriceTable:
    """'smaller' and 'newer' must name models that have a price entry."""
    for field in ("smaller", "newer"):
        missing = sorted(f"{key} -> {getattr(price, field)}" for key, price in table.models.items()
                         if getattr(price, field) and getattr(price, field) not in table.models)
        if missing:
            raise InputError(f"{source}: '{field}' names a model with no price entry: {', '.join(missing)}")
    return table


def load_price_table(path: Path | None = None) -> PriceTable:
    """Load the bundled table, merged with an optional user table on top."""
    bundled = resources.files("cost_profiler").joinpath("data/pricing.json").read_text("utf-8")
    table = PriceTable.model_validate_json(bundled)
    if path is None:
        return _check_links(table, "bundled pricing.json")
    try:
        override = PriceTable.model_validate_json(path.read_text("utf-8"))
    except (OSError, ValidationError, json.JSONDecodeError) as exc:
        raise InputError(f"{path}: invalid pricing file: {exc}") from exc
    return _check_links(table.merged_with(override), str(path))


@dataclass
class CostBreakdown:
    uncached_input: float = 0.0
    cache_write: float = 0.0
    cache_read: float = 0.0
    output: float = 0.0
    web_search: float = 0.0

    @property
    def total(self) -> float:
        return self.uncached_input + self.cache_write + self.cache_read + self.output + self.web_search

    def add(self, other: CostBreakdown) -> None:
        self.uncached_input += other.uncached_input
        self.cache_write += other.cache_write
        self.cache_read += other.cache_read
        self.output += other.output
        self.web_search += other.web_search


@dataclass
class PricedRecord:
    record: UsageRecord
    cost: CostBreakdown
    price_key: str
    price: ModelPrice
    notes: list[str] = field(default_factory=list)


def crosses_long_context(record: UsageRecord, price: ModelPrice) -> bool:
    """True when this one request is billed at the model's long-context rates: its whole prompt
    is over the threshold. Aggregate rows never are, since their prompt sizes are unknown."""
    tier = price.long_context
    return bool(tier and record.per_request and record.total_input_tokens > tier.threshold_input_tokens)


def _base_rates(record: UsageRecord, price: ModelPrice) -> TokenRates:
    return price.long_context if crosses_long_context(record, price) else price


def _cost(record: UsageRecord, key: str, price: ModelPrice, rates: TokenRates, table: PriceTable,
          notes: list[str]) -> CostBreakdown:
    input_scale = output_scale = 1.0
    if record.fast:
        if price.fast is None:
            notes.append(f"{key}: fast-mode rows priced at standard rates (no fast price in table)")
        else:
            # Cache multipliers stack on top of fast-mode prices.
            input_scale = price.fast.input / price.input
            output_scale = price.fast.output / price.output

    multiplier = 1.0
    if record.batch:
        multiplier *= 1.0 - table.batch_discount
    if record.us_only:
        multiplier *= price.us_only_multiplier

    def usd(tokens: int, rate: float, scale: float) -> float:
        return tokens * rate * scale * multiplier / _PER_MILLION

    cost = CostBreakdown(
        uncached_input=usd(record.uncached_input_tokens, rates.input, input_scale),
        cache_write=usd(record.cache_write_short_tokens, rates.cache_write_short, input_scale)
        + usd(record.cache_write_long_tokens, rates.cache_write_long, input_scale),
        cache_read=usd(record.cache_read_tokens, rates.cache_read, input_scale),
        output=usd(record.output_tokens, rates.output, output_scale),
    )
    provider = table.providers.get(price.provider)
    if provider and record.web_search_requests:
        cost.web_search = record.web_search_requests * provider.web_search_usd_per_1k / 1000
    return cost


def standard_rate_cost(item: PricedRecord, table: PriceTable) -> float:
    """What the request would have cost at the model's standard rates, below the long-context tier."""
    return _cost(item.record, item.price_key, item.price, item.price, table, []).total


def price_record(record: UsageRecord, table: PriceTable) -> PricedRecord | None:
    """Return the record's list-price cost, or None when the model has no price entry."""
    found = table.lookup(record.model)
    if found is None:
        return None
    key, price = found
    notes: list[str] = []
    last_day = (record.end or record.start)
    if price.valid_until and last_day and last_day.date() > price.valid_until:
        notes.append(f"{key}: list prices changed after {price.valid_until.isoformat()}; traffic after "
                     f"that date is priced at the old rates here. Update the table with --pricing.")
    cost = _cost(record, key, price, _base_rates(record, price), table, notes)
    return PricedRecord(record=record, cost=cost, price_key=key, price=price, notes=notes)
