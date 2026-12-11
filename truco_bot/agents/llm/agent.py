"""LLM-backed Truco agent with bounded retries, backoff, budget cap, and seeded fallback."""

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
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
        return {
            "trick": self.trick,
            "action": self.action,
            "reasoning": self.reasoning,
        }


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
    ) -> None:
        self.config = config
        self._provider = provider
        self._prompt_builder = prompt_builder if prompt_builder is not None else PromptBuilder()
        self._rng = random.Random(seed)
        self._sleep_fn = sleep_fn
        self._backoff_base_s = backoff_base_s
        self._backoff_jitter_s = backoff_jitter_s
        self._telemetry = TelemetryTracker()
        self._hand_reasoning: list[ReasoningEntry] = []

    @property
    def telemetry(self) -> TelemetryTracker:
        return self._telemetry

    @property
    def hand_reasoning(self) -> tuple[ReasoningEntry, ...]:
        return tuple(self._hand_reasoning)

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

    def act_from_state(
        self,
        state: GameState,
        match_context: MatchContext | None = None,
    ) -> Action:
        legal_actions = get_legal_actions(state)
        if not legal_actions:
            return Action.IR_AL_MAZO

        self._check_budget()

        player = state.active_player
        messages: list[LLMMessage] = list(
            self._prompt_builder.build_messages(state, player, match_context)
        )
        max_attempts = max(0, self.config.max_retries) + 1
        fallback_reason = "retries exhausted"

        for attempt in range(max_attempts):
            self._check_budget()

            request = LLMRequest(
                model=self.config.model,
                messages=tuple(messages),
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                timeout_s=self.config.timeout_s,
                json_mode=True,
            )

            started = time.perf_counter()
            try:
                response = self._provider.complete(request)
            except TransientProviderError as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                self._telemetry.record_call(None, None, elapsed_ms)
                fallback_reason = f"transient provider error: {exc}"
                if attempt + 1 < max_attempts:
                    self._telemetry.record_retry()
                    delay = self._backoff_base_s * (2**attempt) + self._rng.uniform(
                        0.0, self._backoff_jitter_s
                    )
                    self._sleep_fn(delay)
                    continue
                break
            except FatalProviderError as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                self._telemetry.record_call(None, None, elapsed_ms)
                logger.warning("Fatal LLM provider error for %s: %s", self.config.name, exc)
                fallback_reason = f"fatal provider error: {exc}"
                break
            except LLMProviderError as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                self._telemetry.record_call(None, None, elapsed_ms)
                logger.warning("LLM provider error for %s: %s", self.config.name, exc)
                fallback_reason = f"provider error: {exc}"
                break

            self._telemetry.record_call(
                response.input_tokens,
                response.output_tokens,
                response.latency_ms,
            )

            try:
                decision = parse_and_validate(response.content, legal_actions)
            except ParseValidationError as exc:
                fallback_reason = f"invalid output: {exc.reason}"
                if attempt + 1 < max_attempts:
                    self._telemetry.record_retry()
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
        return fallback_action
