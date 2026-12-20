"""Ledger, run loop and tool fixes: worst-case fallback prices, atomic ledger writes, reservations
kept when pricing a response fails, run folders, dry-run ledgers and customer ids in any case."""

import json
from types import SimpleNamespace

import pytest

from cost_profiler.pricing import load_price_table
from support_demo import agent
from support_demo.arms import ARMS
from support_demo.budget import Ledger, conservative_price
from support_demo.data import ORDERS
from support_demo.run import _new_run_dir, main
from support_demo.tools import ToolError, run_tool

TABLE = load_price_table()


def test_fallback_price_is_never_below_a_real_model():
    price = conservative_price(TABLE)
    for model in TABLE.models.values():
        for tier in filter(None, (model, model.long_context)):
            assert price.input >= tier.input and price.output >= tier.output
            assert price.cache_write_long >= tier.cache_write_long
    assert price.output >= 180.0   # gpt-5.5-pro's output rate, above the old $50 floor


def test_unknown_model_is_reserved_at_the_fallback(tmp_path):
    ledger = Ledger(tmp_path / "l.json", 100.0, TABLE)
    assert ledger.worst_case("acme-model-9", 0, 1_000_000) == pytest.approx(conservative_price(TABLE).output)


def test_ledger_write_leaves_no_temporary_file(tmp_path):
    path = tmp_path / "ledger.json"
    ledger = Ledger(path, 5.0, TABLE)
    ledger.commit(ledger.reserve(0.5), 0.25)
    assert json.loads(path.read_text())["spent_usd"] == 0.25
    assert [p.name for p in tmp_path.iterdir()] == ["ledger.json"]


class _Client:
    def __init__(self, usage):
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(
            model="claude-opus-5-5", usage=usage)))


def test_reservation_is_charged_when_pricing_the_response_fails(tmp_path, monkeypatch):
    ledger = Ledger(tmp_path / "l.json", 20.0, TABLE)
    monkeypatch.setattr(agent, "_usage_dict", lambda usage: 1 / 0)
    request = {"model": "claude-opus-5-5", "max_tokens": 1000, "messages": []}
    with pytest.raises(ZeroDivisionError):
        agent._call(_Client(object()), request, ledger, ARMS["free-wins"])
    assert ledger.calls == 1 and ledger.spent > 0 and ledger.remaining == pytest.approx(ledger.cap - ledger.spent)


def test_run_folders_never_collide(tmp_path):
    first = _new_run_dir(tmp_path / "runs", "20261220T000000Z")
    second = _new_run_dir(tmp_path / "runs", "20261220T000000Z")
    assert first.name == "20261220T000000Z" and second.name == "20261220T000000Z-2"


def test_each_dry_run_starts_from_zero(tmp_path, capsys):
    runs = tmp_path / "runs"
    ledgers = []
    for _ in range(2):
        assert main(["--dry-run", "--runs-dir", str(runs), "--cases", "01-boots-refund", "--arms", "baseline"]) == 0
        ledgers.append(json.loads((runs / "ledger.dry-run.json").read_text()))
    assert ledgers[0]["calls"] > 0 and ledgers[1] == ledgers[0]   # the second run did not add to the first


def test_list_orders_reads_customer_ids_in_any_case():
    customer = next(iter(ORDERS.values()))["customer_id"]
    lower = json.loads(run_tool("list_orders", {"customer_id": f" {customer.lower()} "}, verbose=False))
    exact = json.loads(run_tool("list_orders", {"customer_id": customer}, verbose=False))
    assert lower == exact and lower
    with pytest.raises(ToolError):
        run_tool("list_orders", {"customer_id": "nobody"}, verbose=False)
