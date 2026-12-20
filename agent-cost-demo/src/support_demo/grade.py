"""Code-based grader: one correct resolution per case, no LLM judge."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .cases import Expected

AMOUNT_TOLERANCE = 0.01


@dataclass
class Grade:
    passed: bool
    reasons: list[str] = field(default_factory=list)


def grade(submission: dict[str, Any] | None, expected: Expected) -> Grade:
    if submission is None:
        return Grade(False, ["no resolution submitted"])
    reasons = []
    order_id = str(submission.get("order_id", "")).strip().upper()
    if order_id != expected.order_id:
        reasons.append(f"order_id {order_id or '(empty)'} != {expected.order_id}")
    action = str(submission.get("action", "")).strip().lower()
    if action != expected.action:
        reasons.append(f"action {action or '(empty)'} != {expected.action}")
    amount = submission.get("refund_amount")
    if expected.refund_amount is not None:
        value = _amount(amount)
        if value is None or abs(value - expected.refund_amount) > AMOUNT_TOLERANCE:
            reasons.append(f"refund_amount {amount} != {expected.refund_amount:.2f}")
    elif amount not in (None, "") and _amount(amount) != 0:
        reasons.append(f"refund_amount {amount} given, but nothing is refunded in this case")
    if not str(submission.get("reply_to_customer", "")).strip():
        reasons.append("empty reply_to_customer")
    return Grade(not reasons, reasons)


def _amount(value: Any) -> float | None:
    """A finite number, else None: NaN or infinity never match an amount."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def word_count(submission: dict[str, Any] | None) -> int:
    if not submission:
        return 0
    return len(str(submission.get("reply_to_customer", "")).split())
