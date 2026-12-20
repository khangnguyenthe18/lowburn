"""A spend cap that holds across every run, enforced before each API call.

Each call reserves its worst-case cost first (full max_tokens of output plus an input
estimate at the highest input rate), and the reservation is replaced by the actual cost
from the response's usage. Spend persists in a JSON file, so separate invocations share
one cap.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

from cost_profiler.adapters.request_log import parse_row
from cost_profiler.pricing import ModelPrice, PriceTable, price_record

# A floor for models missing from the price table; the table's own highest rates raise it.
_CONSERVATIVE = ModelPrice(provider="anthropic", input=10.0, cache_write_short=12.5,
                           cache_write_long=20.0, cache_read=1.0, output=50.0)
_RATES = ("input", "cache_write_short", "cache_write_long", "cache_read", "output")


def conservative_price(table: PriceTable) -> ModelPrice:
    """The highest rate of each kind across the table (long-context tiers included) and the floor,
    so a model missing from the table is never reserved or charged below a real one."""
    tiers = [_CONSERVATIVE, *table.models.values(),
             *(p.long_context for p in table.models.values() if p.long_context)]
    return ModelPrice(provider="anthropic", **{rate: max(getattr(t, rate) for t in tiers) for rate in _RATES})


_CHARS_PER_TOKEN = 3  # deliberately low, so the input estimate errs high


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Reservation:
    amount: float


class Ledger:
    def __init__(self, path: Path, cap_usd: float, table: PriceTable):
        if cap_usd <= 0:
            raise ValueError("budget must be positive")
        self.path = path
        self.table = table
        self._fallback = conservative_price(table)
        self._lock = threading.Lock()
        self.spent = 0.0
        self.calls = 0
        self.cap = cap_usd
        if path.exists():
            saved = json.loads(path.read_text("utf-8"))
            self.spent = float(saved["spent_usd"])
            self.calls = int(saved["calls"])
            self.cap = min(cap_usd, float(saved["cap_usd"]))  # a later run can lower the cap, never raise it
        self._reserved = 0.0
        self._save()

    @property
    def remaining(self) -> float:
        return self.cap - self.spent - self._reserved

    def _price(self, model: str) -> ModelPrice:
        found = self.table.lookup(model)
        return found[1] if found else self._fallback

    def worst_case(self, model: str, request_chars: int, max_tokens: int) -> float:
        price = self._price(model)
        input_rate = max(price.input, price.cache_write_short, price.cache_write_long)
        if price.long_context:
            input_rate = max(input_rate, price.long_context.cache_write_long, price.long_context.input)
        output_rate = max(price.output, price.long_context.output if price.long_context else 0)
        input_tokens = request_chars / _CHARS_PER_TOKEN
        return (input_tokens * input_rate + max_tokens * output_rate) / 1_000_000

    def reserve(self, amount: float) -> Reservation:
        with self._lock:
            if self.spent + self._reserved + amount > self.cap:
                raise BudgetExceeded(
                    f"next call could cost up to ${amount:.2f}; spent ${self.spent:.2f} "
                    f"+ in flight ${self._reserved:.2f} of the ${self.cap:.2f} cap")
            self._reserved += amount
            return Reservation(amount)

    def release(self, reservation: Reservation) -> None:
        with self._lock:
            self._reserved -= reservation.amount

    def commit(self, reservation: Reservation, actual: float) -> None:
        with self._lock:
            self._reserved -= reservation.amount
            self.spent += actual
            self.calls += 1
            self._save()

    def cost_of(self, model: str, usage: dict, provider: str = "anthropic") -> float:
        record = parse_row({"model": model, "provider": provider, "usage": usage})
        priced = price_record(record, self.table)
        if priced is not None:
            return priced.cost.total
        table = self.table.model_copy(update={"models": {model: self._fallback}})
        return price_record(record, table).cost.total

    def _save(self) -> None:
        """Write to a temporary file, then replace: a crash mid-write never leaves a broken ledger."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(json.dumps(
            {"cap_usd": self.cap, "spent_usd": round(self.spent, 6), "calls": self.calls}, indent=2), "utf-8")
        os.replace(temporary, self.path)
