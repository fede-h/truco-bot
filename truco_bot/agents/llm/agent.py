"""LLM-backed Truco agent with bounded retries, backoff, budget cap, and seeded fallback."""

import logging
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from truco_bot.agents.base import Agent
from truco_bot.agents.llm.config import LLMAgentConfig, MatchContext
from truco_bot.agents.llm.parser import ParseValidationError, parse_and_validate
from truco_bot.agents.llm.port import (
    BudgetExceededError,
    FatalProviderError,
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMRequest,
    LLMResponse,
    ReasoningTruncationError,
    TransientProviderError,
)
from truco_bot.agents.llm.prompt import PromptBuilder, build_corrective_message
from truco_bot.agents.llm.telemetry import TelemetryTracker
from truco_bot.core.actions import Action
from truco_bot.core.state import GameState, get_legal_actions

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ReasoningEntry:
    """Per-turn reasoning trace for post-hand display (1-indexed trick number)."""

    trick: int
    action: str
    reasoning: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_REASONING_DOWNGRADE_MAP: dict[str, str] = {
    "xhigh": "high",
    "high": "medium",
    "medium": "low",
    "low": "none",
}


def _downgrade_reasoning_effort(current: str | None) -> str | None:
    """Return the next lower reasoning_effort level, or None if already minimal/unknown."""
    if current is None:
        return "low"
    return _REASONING_DOWNGRADE_MAP.get(current.strip().lower())


def _is_truncation_error(exc: Exception) -> bool:
    partial = getattr(exc, "partial_response", None)
    if partial is not None and getattr(partial, "finish_reason", None) == "length":
        return True
    msg = str(exc).lower()
    return (
        "finish_reason='length'" in msg
        or 'finish_reason="length"' in msg
        or "truncated" in msg
    )


class LLMAgent(Agent):
    """Stateless-per-turn LLM agent implementing the Truco Agent interface."""

    def __init__(
        self,
        config: LLMAgentConfig,
        provider: LLMProvider,
        prompt_builder: PromptBuilder | None = None,
        seed: int | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        backoff_base_s: float = 0.5,
        backoff_jitter_s: float = 0.25,
        on_turn: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config
        self._provider = provider
        self._prompt_builder = prompt_builder if prompt_builder is not None else PromptBuilder()
        self._rng = random.Random(seed)
        self._sleep_fn = sleep_fn
        self._backoff_base_s = backoff_base_s
        self._backoff_jitter_s = backoff_jitter_s
        self._on_turn = on_turn
        self._telemetry = TelemetryTracker()
        self._hand_reasoning: list[ReasoningEntry] = []
        self._last_turn_trace: dict[str, Any] | None = None

    @property
    def telemetry(self) -> TelemetryTracker:
        return self._telemetry

    @property
    def hand_reasoning(self) -> tuple[ReasoningEntry, ...]:
        return tuple(self._hand_reasoning)

    @property
    def last_turn_trace(self) -> dict[str, Any] | None:
        return self._last_turn_trace

    def seed(self, seed: int) -> None:
        """Reseed internal RNG for deterministic fallback and backoff jitter."""
        self._rng = random.Random(seed)

    def reset(self) -> None:
        """Clear current-hand reasoning buffer (preserves match/eval telemetry)."""
        self._hand_reasoning.clear()

    def act(self, obs: tuple[int, ...], mask: list[bool]) -> Action:
        raise NotImplementedError("LLMAgent requires act_from_state(state, match_context=...)")

    def _check_budget(self) -> None:
        max_calls = self.config.max_calls
        if max_calls is not None and self._telemetry.snapshot().calls >= max_calls:
            raise BudgetExceededError(
                f"Agent {self.config.name!r} reached max_calls budget ({max_calls})."
            )

    def _emit_turn_trace(
        self,
        *,
        served_model: str | None,
        reasoning_effort: str | None,
        action: str,
        parsed_reasoning: str,
        reasoning_content_chars: int,
        input_tokens: int,
        cached_tokens: int,
        output_tokens: int,
        reasoning_tokens: int,
        latency_ms: float,
        attempts: int,
        retries: int,
        fallback_used: bool,
        fallback_reason: str | None,
        finish_reason: str | None,
        parse_errors: int,
        provider_errors: int,
    ) -> dict[str, Any]:
        turn_trace: dict[str, Any] = {
            "agent_name": self.config.name,
            "model": self.config.model,
            "served_model": served_model,
            "reasoning_effort": reasoning_effort,
            "action": action,
            "parsed_reasoning": parsed_reasoning,
            "reasoning_content_chars": reasoning_content_chars,
            "input_tokens": input_tokens,
            "cached_tokens": cached_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "latency_ms": latency_ms,
            "attempts": attempts,
            "retries": retries,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "finish_reason": finish_reason,
            "parse_errors": parse_errors,
            "provider_errors": provider_errors,
        }
        self._last_turn_trace = turn_trace
        if self._on_turn is not None:
            self._on_turn(dict(turn_trace))
        return turn_trace

    def act_from_state(
        self,
        state: GameState,
        match_context: MatchContext | None = None,
    ) -> Action:
        legal_actions = get_legal_actions(state)
        if not legal_actions:
            self._emit_turn_trace(
                served_model=None,
                reasoning_effort=self.config.reasoning_effort,
                action=Action.IR_AL_MAZO.name,
                parsed_reasoning="",
                reasoning_content_chars=0,
                input_tokens=0,
                cached_tokens=0,
                output_tokens=0,
                reasoning_tokens=0,
                latency_ms=0.0,
                attempts=0,
                retries=0,
                fallback_used=True,
                fallback_reason="no legal actions",
                finish_reason=None,
                parse_errors=0,
                provider_errors=0,
            )
            return Action.IR_AL_MAZO

        self._check_budget()

        player = state.active_player
        messages: list[LLMMessage] = list(
            self._prompt_builder.build_messages(state, player, match_context)
        )
        max_attempts = max(0, self.config.max_retries) + 1
        current_reasoning_effort = self.config.reasoning_effort
        fallback_reason = "retries exhausted"

        served_model: str | None = None
        reasoning_content_chars = 0
        input_tokens = 0
        cached_tokens = 0
        output_tokens = 0
        reasoning_tokens = 0
        latency_ms = 0.0
        attempts = 0
        retries = 0
        finish_reason: str | None = None
        parse_errors = 0
        provider_errors = 0

        def _record_response_usage(resp: LLMResponse, call_latency_ms: float) -> None:
            nonlocal served_model, reasoning_content_chars, input_tokens, cached_tokens
            nonlocal output_tokens, reasoning_tokens, latency_ms, finish_reason
            latency_ms += call_latency_ms
            if resp.input_tokens is not None:
                input_tokens += resp.input_tokens
            if resp.cached_tokens is not None:
                cached_tokens += resp.cached_tokens
            if resp.output_tokens is not None:
                output_tokens += resp.output_tokens
            if resp.reasoning_tokens is not None:
                reasoning_tokens += resp.reasoning_tokens
            if resp.reasoning_content is not None:
                reasoning_content_chars += len(resp.reasoning_content)
            if resp.finish_reason is not None:
                finish_reason = resp.finish_reason
            candidate_model = (
                resp.served_model if resp.served_model is not None else resp.raw_model
            )
            if candidate_model is not None:
                served_model = candidate_model

            self._telemetry.record_call(
                resp.input_tokens,
                resp.output_tokens,
                call_latency_ms,
                cached_tokens=resp.cached_tokens,
                reasoning_tokens=resp.reasoning_tokens,
            )

        def _record_provider_failure(
            partial: LLMResponse | None,
            elapsed_ms: float,
            *,
            truncated: bool,
        ) -> None:
            nonlocal latency_ms, finish_reason
            if partial is not None:
                partial_latency = getattr(partial, "latency_ms", None)
                call_latency_ms = (
                    partial_latency
                    if partial_latency is not None and partial_latency > 0
                    else elapsed_ms
                )
                _record_response_usage(partial, call_latency_ms)
            else:
                latency_ms += elapsed_ms
                self._telemetry.record_call(None, None, elapsed_ms)
            if truncated:
                finish_reason = "length"
            self._telemetry.record_provider_error(truncated=truncated)

        for attempt in range(max_attempts):
            self._check_budget()

            request = LLMRequest(
                model=self.config.model,
                messages=tuple(messages),
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                timeout_s=self.config.timeout_s,
                json_mode=True,
                reasoning_effort=current_reasoning_effort,
            )

            started = time.perf_counter()
            attempts += 1
            try:
                response = self._provider.complete(request)
            except ReasoningTruncationError as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                provider_errors += 1
                _record_provider_failure(exc.partial_response, elapsed_ms, truncated=True)
                fallback_reason = f"reasoning truncation: {exc}"
                if self.config.downgrade_reasoning_on_truncation and attempt + 1 < max_attempts:
                    next_effort = _downgrade_reasoning_effort(current_reasoning_effort)
                    if next_effort is not None:
                        self._check_budget()
                        self._telemetry.record_retry()
                        retries += 1
                        current_reasoning_effort = next_effort
                        continue
                break
            except TransientProviderError as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                provider_errors += 1
                truncated = _is_truncation_error(exc)
                _record_provider_failure(exc.partial_response, elapsed_ms, truncated=truncated)
                fallback_reason = f"transient provider error: {exc}"
                if attempt + 1 < max_attempts:
                    self._check_budget()
                    self._telemetry.record_retry()
                    retries += 1
                    delay = self._backoff_base_s * (2**attempt) + self._rng.uniform(
                        0.0, self._backoff_jitter_s
                    )
                    if exc.retry_after_s is not None:
                        delay = min(max(delay, exc.retry_after_s), 60.0)
                    self._sleep_fn(delay)
                    continue
                break
            except LLMProviderError as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                provider_errors += 1
                truncated = _is_truncation_error(exc)
                _record_provider_failure(exc.partial_response, elapsed_ms, truncated=truncated)
                kind = "fatal provider error" if isinstance(exc, FatalProviderError) else "provider error"
                logger.warning("LLM %s for %s: %s", kind, self.config.name, exc)
                fallback_reason = f"{kind}: {exc}"
                break

            _record_response_usage(response, response.latency_ms)
            if response.finish_reason == "length":
                self._telemetry.record_truncation()

            try:
                decision = parse_and_validate(response.content, legal_actions)
            except ParseValidationError as exc:
                parse_errors += 1
                self._telemetry.record_parse_error()
                fallback_reason = f"invalid output: {exc.reason}"
                if attempt + 1 < max_attempts:
                    self._check_budget()
                    self._telemetry.record_retry()
                    retries += 1
                    messages.append(LLMMessage(role="assistant", content=response.content))
                    messages.append(
                        build_corrective_message(exc.reason, legal_actions, state.hands[player])
                    )
                    continue
                break

            self._telemetry.record_decision(used_fallback=False)
            self._hand_reasoning.append(
                ReasoningEntry(
                    trick=state.current_trick + 1,
                    action=decision.action.name,
                    reasoning=decision.reasoning,
                )
            )
            self._emit_turn_trace(
                served_model=served_model,
                reasoning_effort=current_reasoning_effort,
                action=decision.action.name,
                parsed_reasoning=decision.reasoning,
                reasoning_content_chars=reasoning_content_chars,
                input_tokens=input_tokens,
                cached_tokens=cached_tokens,
                output_tokens=output_tokens,
                reasoning_tokens=reasoning_tokens,
                latency_ms=latency_ms,
                attempts=attempts,
                retries=retries,
                fallback_used=False,
                fallback_reason=None,
                finish_reason=finish_reason,
                parse_errors=parse_errors,
                provider_errors=provider_errors,
            )
            return decision.action

        fallback_action = self._rng.choice(legal_actions)
        self._telemetry.record_decision(used_fallback=True)
        self._hand_reasoning.append(
            ReasoningEntry(
                trick=state.current_trick + 1,
                action=fallback_action.name,
                reasoning=f"Fallback random legal action ({fallback_reason})",
            )
        )
        self._emit_turn_trace(
            served_model=served_model,
            reasoning_effort=current_reasoning_effort,
            action=fallback_action.name,
            parsed_reasoning="",
            reasoning_content_chars=reasoning_content_chars,
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            latency_ms=latency_ms,
            attempts=attempts,
            retries=retries,
            fallback_used=True,
            fallback_reason=fallback_reason,
            finish_reason=finish_reason,
            parse_errors=parse_errors,
            provider_errors=provider_errors,
        )
        return fallback_action
