from dataclasses import dataclass
from typing import Literal

DEFAULT_MAX_TOKENS = 16384


@dataclass(frozen=True, slots=True)
class LLMAgentConfig:
    name: str
    provider: Literal["openai", "anthropic", "gemini", "openai_compat"]
    model: str
    api_key_env: str | None = None
    base_url: str | None = None
    temperature: float | None = 0.2
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout_s: float = 30.0
    max_retries: int = 2
    max_calls: int | None = None
    reasoning_effort: str | None = None
    downgrade_reasoning_on_truncation: bool = True
    extra_headers: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class HandSummary:
    hand_number: int
    mano: int
    envido_summary: str
    truco_summary: str
    winner: int
    points_delta_p0: int
    points_delta_p1: int
    score_after_p0: int
    score_after_p1: int


@dataclass(frozen=True, slots=True)
class MatchContext:
    target_score: int
    match_score_p0: int
    match_score_p1: int
    hand_number: int
    history: tuple[HandSummary, ...] = ()
