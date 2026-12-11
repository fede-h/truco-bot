import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from truco_bot.core.actions import Action

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ParsedDecision:
    action: Action
    reasoning: str


class ParseValidationError(ValueError):
    """Raised when an LLM response cannot be parsed into a legal Action."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    match = _CODE_FENCE_RE.match(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def parse_and_validate(text: str, legal_actions: Sequence[Action]) -> ParsedDecision:
    cleaned = _strip_code_fences(text)
    if not cleaned:
        raise ParseValidationError("Response is empty.")

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ParseValidationError(f"Response is not valid JSON: {exc.msg}") from exc

    if not isinstance(payload, dict):
        raise ParseValidationError("Response JSON must be an object.")

    raw_action = payload.get("action")
    if not isinstance(raw_action, str) or not raw_action.strip():
        raise ParseValidationError("Field 'action' must be a non-empty string.")

    action_name = raw_action.strip().upper()
    try:
        action = Action[action_name]
    except KeyError as exc:
        raise ParseValidationError(f"Unknown action: {action_name!r}.") from exc

    if action not in legal_actions:
        legal_names = ", ".join(a.name for a in legal_actions)
        raise ParseValidationError(
            f"Illegal action {action.name!r}; legal actions are: [{legal_names}]."
        )

    reasoning = payload.get("reasoning", "")
    if not isinstance(reasoning, str):
        raise ParseValidationError("Field 'reasoning' must be a string.")

    return ParsedDecision(action=action, reasoning=reasoning)
