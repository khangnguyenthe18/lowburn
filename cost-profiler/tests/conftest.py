from pathlib import Path

import pytest

from cost_profiler.models import UsageRecord
from cost_profiler.pricing import PriceTable, load_price_table

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture(scope="session")
def table() -> PriceTable:
    return load_price_table()


@pytest.fixture
def make_record():
    def _make(**overrides) -> UsageRecord:
        fields = {"provider": "anthropic", "model": "claude-opus-5-5"}
        fields.update(overrides)
        return UsageRecord(**fields)
    return _make


@pytest.fixture
def examples() -> Path:
    return EXAMPLES
