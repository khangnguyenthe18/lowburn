"""The arms on Gemini: the same eval, handbook and tools, in Gemini's request shape.

baseline         The Claude baseline's mistakes: the system instruction starts with the time
                 to the second, lookup tools return the full record pretty-printed, and the
                 reply instruction asks for a thorough email.
free-wins        Those three fixed, same model and thinking level.
thinking-medium  free-wins at a lower thinking level. A tradeoff: kept only if the eval holds.
thinking-low     Lower still. A tradeoff.
flash            free-wins on gemini-3.8-flash. A tradeoff.

Gemini caches implicitly, matching from the first token, and only prompts of 4,096+
tokens on Gemini 4 and 3 models. Whether that happens on this workload is measured, not
assumed: see the Cache hit column.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from .arms import first_user_text, system_text
from .cases import Case
from .tools import TOOL_SCHEMAS

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"


class GeminiArm(BaseModel):
    name: str
    model: str = DEFAULT_GEMINI_MODEL
    thinking_level: Literal["low", "medium", "high"] = "high"
    volatile_timestamp: bool = False
    verbose_tools: bool = False
    concise_reply: bool = True
    # Counts thinking tokens too, as Claude's max_tokens does.
    max_output_tokens: int = Field(default=16000, gt=0)
    max_turns: int = Field(default=8, gt=0)


GEMINI_ARMS: dict[str, GeminiArm] = {
    "baseline": GeminiArm(name="baseline", volatile_timestamp=True, verbose_tools=True, concise_reply=False),
    "free-wins": GeminiArm(name="free-wins"),
    "thinking-medium": GeminiArm(name="thinking-medium", thinking_level="medium"),
    "thinking-low": GeminiArm(name="thinking-low", thinking_level="low"),
    "flash": GeminiArm(name="flash", model="gemini-3.8-flash"),
}
DEFAULT_GEMINI_ARMS = ("baseline", "free-wins", "thinking-medium")


def _to_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Anthropic tool input_schema -> Gemini parameters_json_schema.

    Drops additionalProperties, and writes nullable type lists as anyOf, the form the
    Gemini SDK documents."""
    converted: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "additionalProperties":
            continue
        if key == "properties":
            converted[key] = {name: _to_gemini_schema(sub) for name, sub in value.items()}
        elif key == "items" and isinstance(value, dict):
            converted[key] = _to_gemini_schema(value)
        else:
            converted[key] = value
    if isinstance(converted.get("type"), list):
        converted["anyOf"] = [{"type": kind} for kind in converted.pop("type")]
    return converted


FUNCTION_DECLARATIONS: list[dict[str, Any]] = [
    {"name": tool["name"], "description": tool["description"],
     "parameters_json_schema": _to_gemini_schema(tool["input_schema"])}
    for tool in TOOL_SCHEMAS
]


def first_user_content(arm: GeminiArm, case: Case) -> dict[str, Any]:
    return {"role": "user", "parts": [{"text": first_user_text(arm.volatile_timestamp, case)}]}


def build_gemini_request(arm: GeminiArm, contents: list[Any],
                         now: Callable[[], datetime]) -> dict[str, Any]:
    """Keyword arguments for client.models.generate_content. The system instruction is
    rebuilt for every request, as production code usually does."""
    return {
        "model": arm.model,
        "contents": list(contents),
        "config": {
            "system_instruction": system_text(arm.concise_reply, arm.volatile_timestamp, now),
            "tools": [{"function_declarations": FUNCTION_DECLARATIONS}],
            # The loop below runs the tools itself.
            "automatic_function_calling": {"disable": True},
            "thinking_config": {"thinking_level": arm.thinking_level.upper()},
            "max_output_tokens": arm.max_output_tokens,
        },
    }
