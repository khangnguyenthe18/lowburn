import json

import pytest

from cost_profiler.pricing import load_price_table
from support_demo.budget import BudgetExceeded, Ledger
from support_demo.cases import Expected
from support_demo.grade import grade, word_count

TABLE = load_price_table()
USAGE = {"input_tokens": 1000, "cache_read_input_tokens": 10_000, "output_tokens": 500,
         "cache_creation": {"ephemeral_5m_input_tokens": 2000, "ephemeral_1h_input_tokens": 0}}


def test_reserve_commit_and_persist(tmp_path):
    path = tmp_path / "ledger.json"
    ledger = Ledger(path, 1.0, TABLE)
    reservation = ledger.reserve(0.6)
    with pytest.raises(BudgetExceeded):
        ledger.reserve(0.5)                 # in-flight reservation counts
    ledger.commit(reservation, 0.25)
    assert ledger.remaining == pytest.approx(0.75)
    saved = json.loads(path.read_text())
    assert saved == {"cap_usd": 1.0, "spent_usd": 0.25, "calls": 1}


def test_release_frees_reservation(tmp_path):
    ledger = Ledger(tmp_path / "l.json", 1.0, TABLE)
    ledger.release(ledger.reserve(0.9))
    ledger.reserve(0.9)


def test_cap_survives_restart_and_can_only_go_down(tmp_path):
    path = tmp_path / "ledger.json"
    first = Ledger(path, 20.0, TABLE)
    first.commit(first.reserve(5.0), 5.0)
    raised = Ledger(path, 50.0, TABLE)
    assert (raised.cap, raised.spent) == (20.0, 5.0)
    lowered = Ledger(path, 8.0, TABLE)
    assert lowered.cap == 8.0
    with pytest.raises(BudgetExceeded):
        lowered.reserve(3.5)


def test_invalid_cap(tmp_path):
    with pytest.raises(ValueError):
        Ledger(tmp_path / "l.json", 0, TABLE)


def test_cost_of_matches_list_prices(tmp_path):
    ledger = Ledger(tmp_path / "l.json", 1.0, TABLE)
    expected = (1000 * 4 + 10_000 * 0.2 + 2000 * 5 + 500 * 20) / 1e6
    assert ledger.cost_of("claude-opus-5-5", USAGE) == pytest.approx(expected)


def test_unknown_model_costs_at_conservative_rates(tmp_path):
    ledger = Ledger(tmp_path / "l.json", 1.0, TABLE)
    assert ledger.cost_of("claude-unknown-9", USAGE) > ledger.cost_of("claude-opus-5-5", USAGE)


def test_worst_case_covers_full_output_and_grows_with_input(tmp_path):
    ledger = Ledger(tmp_path / "l.json", 1.0, TABLE)
    small = ledger.worst_case("claude-opus-5-5", 3_000, 16_000)
    assert small >= 16_000 * 20 / 1e6
    assert ledger.worst_case("claude-opus-5-5", 300_000, 16_000) > small


EXPECTED = Expected(order_id="O-1001", action="refund", refund_amount=165.00)
GOOD = {"order_id": "o-1001 ", "action": "Refund", "refund_amount": 165.004, "reply_to_customer": "Done."}


def test_grade_pass_with_normalisation_and_tolerance():
    assert grade(GOOD, EXPECTED).passed


@pytest.mark.parametrize(("change", "reason"), [
    ({"action": "deny"}, "action"),
    ({"order_id": "O-1002"}, "order_id"),
    ({"refund_amount": 160}, "refund_amount"),
    ({"refund_amount": None}, "refund_amount"),
    ({"refund_amount": "lots"}, "refund_amount"),
    ({"reply_to_customer": "  "}, "empty reply"),
])
def test_grade_failures(change, reason):
    result = grade({**GOOD, **change}, EXPECTED)
    assert not result.passed
    assert any(reason in r for r in result.reasons)


def test_no_refund_case_needs_a_null_or_zero_amount():
    expected = Expected(order_id="O-1002", action="deny")
    base = {"order_id": "O-1002", "action": "deny", "reply_to_customer": "No."}
    for amount in (None, 0, 0.0, "0", ""):
        assert grade({**base, "refund_amount": amount}, expected).passed, amount
    assert grade(base, expected).passed   # left out entirely
    result = grade({**base, "refund_amount": 12}, expected)
    assert not result.passed and result.reasons == ["refund_amount 12 given, but nothing is refunded in this case"]


@pytest.mark.parametrize("amount", [float("nan"), "NaN", float("inf"), "-inf", True])
def test_non_finite_or_boolean_amounts_never_match(amount):
    result = grade({**GOOD, "refund_amount": amount}, EXPECTED)
    assert not result.passed and result.reasons[0].startswith("refund_amount")


def test_missing_submission_and_word_count():
    assert not grade(None, EXPECTED).passed
    assert word_count(GOOD) == 1 and word_count(None) == 0
