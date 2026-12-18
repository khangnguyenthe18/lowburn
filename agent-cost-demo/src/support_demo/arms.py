"""The configurations compared in the experiment, and how each builds its requests.

baseline     Common production mistakes, all on the cost side:
             - caching is switched on, but the system prompt starts with the current time to
               the second, so every request writes the cache and none reads it;
             - lookup tools return the full internal record, pretty-printed;
             - the reply instruction asks for a thorough email.
free-wins    The same model and effort with those three fixed. Should cost less at equal quality.
effort-*     free-wins at lower effort. A tradeoff: kept only if the eval holds.
sonnet-5-5   free-wins on a smaller model. A tradeoff: kept only if the eval holds.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable

from pydantic import BaseModel, Field

from .cases import Case
from .data import HANDBOOK, TODAY
from .tools import SUBMIT_TOOL, TOOL_SCHEMAS

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class Arm(BaseModel):
    name: str
    model: str = "claude-opus-5-5"
    effort: str = "high"
    volatile_timestamp: bool = False
    verbose_tools: bool = False
    concise_reply: bool = True
    max_tokens: int = Field(default=16000, gt=0)
    max_turns: int = Field(default=8, gt=0)
    use_fallbacks: bool = True


ARMS: dict[str, Arm] = {
    "baseline": Arm(name="baseline", volatile_timestamp=True, verbose_tools=True, concise_reply=False),
    "free-wins": Arm(name="free-wins"),
    "effort-medium": Arm(name="effort-medium", effort="medium"),
    "effort-low": Arm(name="effort-low", effort="low"),
    "sonnet-5-5": Arm(name="sonnet-5-5", model="claude-sonnet-5-5"),
}
DEFAULT_ARMS = ("baseline", "free-wins", "effort-medium")

INSTRUCTIONS = f"""\
You are a customer support agent for Pinecrest Outdoor Supply. You resolve one customer
email at a time by applying the handbook below exactly.

How to work:
1. Look up the customer and the order with the tools. Never guess facts or dates.
2. Decide the single correct action under the handbook.
3. Call {SUBMIT_TOOL} exactly once with the order ID, the action, the refund amount in USD
   (null when nothing is refunded) and your reply to the customer.
"""

VERBOSE_REPLY = ("In reply_to_customer, write a warm, thorough email: thank the customer, restate "
                 "their request, explain the decision and the policy behind it in detail, and "
                 "describe every next step.")
CONCISE_REPLY = ("In reply_to_customer, write plain text of at most 80 words: the decision, the "
                 "reason, and the next step.")


def system_text(concise_reply: bool, volatile_timestamp: bool, now: Callable[[], datetime]) -> str:
    """The system prompt as text, shared by every provider."""
    reply = CONCISE_REPLY if concise_reply else VERBOSE_REPLY
    body = f"{INSTRUCTIONS}\n{reply}\n\n{HANDBOOK}"
    if volatile_timestamp:
        # The bug: today's simulated date plus the real time of day, to the second.
        return f"Current date and time: {TODAY.isoformat()} {now():%H:%M:%S}\n\n{body}"
    return body


def first_user_text(volatile_timestamp: bool, case: Case) -> str:
    email = f"Customer email from {case.email}:\n\n{case.message}"
    if volatile_timestamp:
        return email
    # The date moves after the cached prefix, at day granularity.
    return f"Today's date: {TODAY.isoformat()}\n\n{email}"


def system_prompt(arm: Arm, now: Callable[[], datetime]) -> str | list[dict[str, Any]]:
    """Rebuilt for every request, as production code usually does."""
    text = system_text(arm.concise_reply, arm.volatile_timestamp, now)
    if arm.volatile_timestamp:
        return text
    # The fix: a byte-stable system prompt with an explicit breakpoint after it.
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def first_user_message(arm: Arm, case: Case) -> dict[str, Any]:
    return {"role": "user", "content": first_user_text(arm.volatile_timestamp, case)}


def build_request(arm: Arm, messages: list[dict[str, Any]], now: Callable[[], datetime]) -> dict[str, Any]:
    request: dict[str, Any] = {
        "model": arm.model,
        "max_tokens": arm.max_tokens,
        "system": system_prompt(arm, now),
        "tools": TOOL_SCHEMAS,
        "messages": messages,
        "output_config": {"effort": arm.effort},
        # Automatic caching for the growing conversation tail. Both arms set it: the
        # baseline "has caching on" and still never reads it back.
        "cache_control": {"type": "ephemeral"},
    }
    if arm.use_fallbacks:
        request["betas"] = [FALLBACK_BETA]
        request["fallbacks"] = "default"
    return request
