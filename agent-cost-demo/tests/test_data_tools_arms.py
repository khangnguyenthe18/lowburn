import json
from datetime import date, datetime

import pytest

from support_demo.arms import ARMS, FALLBACK_BETA, build_request, first_user_message, system_prompt
from support_demo.cases import CASES
from support_demo.data import CUSTOMERS, ORDERS, PRODUCTS, TODAY
from support_demo.tools import TOOL_SCHEMAS, ToolError, run_tool

DECISION_FIELDS = ("status", "shipping_fee", "total", "ordered_on", "ordered_days_ago")


# --- the eval's expected answers agree with the data --------------------------------

def test_case_ids_unique_and_twenty():
    assert len(CASES) == 20
    assert len({c.id for c in CASES}) == 20


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_case_email_owns_the_expected_order(case):
    order = ORDERS[case.expected.order_id]
    assert CUSTOMERS[order["customer_id"]]["email"] == case.email


def _days(iso):
    return (TODAY - date.fromisoformat(iso)).days


def test_hand_checked_amounts_and_windows():
    assert ORDERS["O-1005"]["lines"][0]["price_paid"] * 0.85 == pytest.approx(339.15)
    assert ORDERS["O-1009"]["total"] == pytest.approx(87.95)
    assert ORDERS["O-1019"]["total"] == pytest.approx(53.95)
    assert ORDERS["O-1006"]["total"] == pytest.approx(289.00)
    assert 149.00 - PRODUCTS["JKT-RAIN"][2] == pytest.approx(30.00)
    assert _days(ORDERS["O-1003"]["delivered_on"]) == 51          # gold 60 ok, standard 30 not
    assert _days(ORDERS["O-1014"]["ordered_on"]) == 8 and _days(ORDERS["O-1015"]["ordered_on"]) == 39
    assert _days(ORDERS["O-1011"]["last_tracking_update"]) >= 10
    assert _days(ORDERS["O-1012"]["last_tracking_update"]) < 10
    assert _days(ORDERS["O-1017"]["delivered_on"]) < 365 < _days(ORDERS["O-1018"]["delivered_on"])
    assert _days(ORDERS["O-1009"]["delivered_on"]) <= 7 and _days(ORDERS["O-1019"]["delivered_on"]) <= 7
    assert ORDERS["O-1013"]["total"] > 500


# --- tools ----------------------------------------------------------------------------

@pytest.mark.parametrize("order_id", sorted(ORDERS))
def test_lean_and_verbose_orders_carry_the_same_decision_facts(order_id):
    lean = json.loads(run_tool("get_order", {"order_id": order_id}, verbose=False))
    verbose = json.loads(run_tool("get_order", {"order_id": order_id}, verbose=True))
    for key in DECISION_FIELDS:
        assert lean[key] == verbose[key]
    for key in ("delivered_days_ago", "days_since_tracking_update"):
        if key in lean:
            assert lean[key] == verbose[key]
    assert [i["price_paid"] for i in lean["items"]] == [l["price_paid"] for l in verbose["lines"]]
    assert [i["final_sale"] for i in lean["items"]] == [l["final_sale"] for l in verbose["lines"]]


def test_verbose_results_are_much_larger():
    lean = run_tool("list_orders", {"customer_id": "C-208"}, verbose=False)
    verbose = run_tool("list_orders", {"customer_id": "C-208"}, verbose=True)
    assert len(verbose) > 4 * len(lean)


def test_lookup_customer_and_product():
    customer = json.loads(run_tool("lookup_customer", {"email": " Jonas.Berg@example.com "}, False))
    assert customer == {"customer_id": "C-202", "name": "Jonas Berg", "tier": "gold"}
    product = json.loads(run_tool("get_product", {"sku": "jkt-rain"}, False))
    assert product["current_price"] == 119.00


@pytest.mark.parametrize(("name", "tool_input"), [
    ("lookup_customer", {"email": "nobody@example.com"}),
    ("get_order", {"order_id": "O-9999"}),
    ("list_orders", {"customer_id": "C-999"}),
    ("get_product", {"sku": "NOPE"}),
    ("delete_everything", {}),
])
def test_tool_errors(name, tool_input):
    with pytest.raises(ToolError):
        run_tool(name, tool_input, verbose=False)


def test_tool_schemas_are_strict_and_closed():
    for tool in TOOL_SCHEMAS:
        assert tool["strict"] is True
        schema = tool["input_schema"]
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])


# --- arms -----------------------------------------------------------------------------

def _clock(second):
    return lambda: datetime(2026, 12, 16, 9, 30, second)


def test_baseline_system_prompt_changes_every_second():
    arm = ARMS["baseline"]
    assert system_prompt(arm, _clock(1)) != system_prompt(arm, _clock(2))


@pytest.mark.parametrize("name", ["free-wins", "effort-medium", "effort-low", "sonnet-5-5"])
def test_fixed_arms_have_byte_stable_cached_system_prompt(name):
    arm = ARMS[name]
    first, second = system_prompt(arm, _clock(1)), system_prompt(arm, _clock(59))
    assert first == second
    assert first[-1]["cache_control"] == {"type": "ephemeral"}
    assert "2026-12-10" in first_user_message(arm, CASES[0])["content"]


def test_request_shape():
    messages = [first_user_message(ARMS["free-wins"], CASES[0])]
    request = build_request(ARMS["effort-medium"], messages, _clock(0))
    assert request["model"] == "claude-opus-5-5"
    assert request["output_config"] == {"effort": "medium"}
    assert request["cache_control"] == {"type": "ephemeral"}
    assert request["betas"] == [FALLBACK_BETA] and request["fallbacks"] == "default"
    assert "thinking" not in request and "tool_choice" not in request
    assert "temperature" not in request


def test_arms_differ_only_where_intended():
    base, free = ARMS["baseline"], ARMS["free-wins"]
    assert (base.model, base.effort, base.max_tokens) == (free.model, free.effort, free.max_tokens)
