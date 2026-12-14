import json
from dataclasses import FrozenInstanceError

import httpx
import pytest

from truco_bot.agents.llm.agent import LLMAgent, ReasoningEntry, _downgrade_reasoning_effort
from truco_bot.agents.llm.config import HandSummary, LLMAgentConfig, MatchContext
from truco_bot.agents.llm.port import (
    BudgetExceededError,
    FatalProviderError,
    LLMProviderError,
    LLMRequest,
    LLMResponse,
    ReasoningTruncationError,
    TransientProviderError,
)
from truco_bot.agents.llm.providers import OpenAICompatAdapter
from truco_bot.core.actions import Action
from truco_bot.core.card import Suit, create_card
from truco_bot.core.state import GameState, create_initial_hand_state, get_legal_actions
from truco_bot.eval.match_tournament import (
    PRICING_TABLE,
    _extract_turn_telemetry,
    estimate_cost_usd,
)


def _make_state() -> GameState:
    hands = [
        [create_card(1, Suit.ESPADAS), create_card(7, Suit.ESPADAS), create_card(6, Suit.ESPADAS)],
        [create_card(4, Suit.COPAS), create_card(5, Suit.OROS), create_card(12, Suit.BASTOS)],
    ]
    return create_initial_hand_state(hands=hands, mano=0, score_p0=10, score_p1=8, max_score=30)


def _make_config(
    *,
    max_retries: int = 2,
    max_calls: int | None = None,
    reasoning_effort: str | None = None,
    downgrade_reasoning_on_truncation: bool = True,
) -> LLMAgentConfig:
    return LLMAgentConfig(
        name="test-llm",
        provider="openai",
        model="gpt-4o-mini",
        api_key_env="OPENAI_API_KEY",
        temperature=0.2,
        max_tokens=128,
        timeout_s=10.0,
        max_retries=max_retries,
        max_calls=max_calls,
        reasoning_effort=reasoning_effort,
        downgrade_reasoning_on_truncation=downgrade_reasoning_on_truncation,
    )


def _ok_response(
    action: str,
    reasoning: str = "solid play",
    *,
    input_tokens: int = 100,
    output_tokens: int = 25,
    latency_ms: float = 40.0,
    cached_tokens: int | None = None,
    reasoning_tokens: int | None = None,
    reasoning_content: str | None = None,
    finish_reason: str | None = None,
    served_model: str | None = None,
) -> LLMResponse:
    return LLMResponse(
        content=json.dumps({"action": action, "reasoning": reasoning}),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        raw_model="gpt-4o-mini",
        cached_tokens=cached_tokens,
        reasoning_tokens=reasoning_tokens,
        reasoning_content=reasoning_content,
        finish_reason=finish_reason,
        served_model=served_model,
    )


class ScriptedProvider:
    """Fake LLMProvider that replays responses or raises scripted exceptions."""

    def __init__(self, outcomes: list[LLMResponse | Exception]) -> None:
        self._outcomes = list(outcomes)
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self._outcomes:
            raise AssertionError("ScriptedProvider ran out of scripted outcomes")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class TestReasoningEntry:
    def test_is_frozen_and_serializes_to_dict(self) -> None:
        entry = ReasoningEntry(trick=1, action="ENVIDO", reasoning="33 envido in hand")
        assert entry.to_dict() == {
            "trick": 1,
            "action": "ENVIDO",
            "reasoning": "33 envido in hand",
        }
        with pytest.raises(FrozenInstanceError):
            entry.action = "TRUCO"  # type: ignore[misc]


class TestLLMAgentHappyPath:
    def test_valid_first_attempt_records_telemetry_and_reasoning(self) -> None:
        state = _make_state()
        provider = ScriptedProvider([_ok_response("ENVIDO", "Have 33 envido with 7+6 Espadas")])
        agent = LLMAgent(config=_make_config(), provider=provider, seed=42)

        match_ctx = MatchContext(
            target_score=30,
            match_score_p0=10,
            match_score_p1=8,
            hand_number=3,
            history=(
                HandSummary(
                    hand_number=2,
                    mano=1,
                    envido_summary="Not called",
                    truco_summary="Normal",
                    winner=0,
                    points_delta_p0=1,
                    points_delta_p1=0,
                    score_after_p0=10,
                    score_after_p1=8,
                ),
            ),
        )

        action = agent.act_from_state(state, match_context=match_ctx)

        assert action == Action.ENVIDO
        assert len(provider.requests) == 1
        req = provider.requests[0]
        assert req.model == "gpt-4o-mini"
        assert req.temperature == 0.2
        assert req.max_tokens == 128
        assert req.timeout_s == 10.0
        assert req.json_mode is True
        assert len(req.messages) == 2
        assert "Match: Hand #3" in req.messages[1].content

        snap = agent.telemetry.snapshot()
        assert snap.calls == 1
        assert snap.input_tokens == 100
        assert snap.output_tokens == 25
        assert snap.total_latency_ms == 40.0
        assert snap.retry_count == 0
        assert snap.fallback_count == 0
        assert snap.fallback_rate == 0.0

        assert len(agent.hand_reasoning) == 1
        assert agent.hand_reasoning[0] == ReasoningEntry(
            trick=1,
            action="ENVIDO",
            reasoning="Have 33 envido with 7+6 Espadas",
        )

    def test_reset_clears_hand_reasoning_but_preserves_telemetry(self) -> None:
        state = _make_state()
        provider = ScriptedProvider([_ok_response("PLAY_CARD_0", "Lead with ancho")])
        agent = LLMAgent(config=_make_config(), provider=provider, seed=42)

        agent.act_from_state(state)
        assert len(agent.hand_reasoning) == 1
        assert agent.telemetry.snapshot().calls == 1

        agent.reset()

        assert agent.hand_reasoning == ()
        assert agent.telemetry.snapshot().calls == 1

    def test_act_without_state_raises_not_implemented(self) -> None:
        provider = ScriptedProvider([])
        agent = LLMAgent(config=_make_config(), provider=provider, seed=42)

        with pytest.raises(NotImplementedError, match="act_from_state"):
            agent.act((), [True] * 26)


class TestLLMAgentCorrectiveRetries:
    def test_retries_with_corrective_message_on_malformed_json(self) -> None:
        state = _make_state()
        provider = ScriptedProvider(
            [
                LLMResponse(
                    content="I think I will play card 0",
                    input_tokens=90,
                    output_tokens=15,
                    latency_ms=30.0,
                ),
                _ok_response("PLAY_CARD_0", "Fixed JSON format", input_tokens=140, output_tokens=20),
            ]
        )
        sleeps: list[float] = []
        agent = LLMAgent(
            config=_make_config(max_retries=2),
            provider=provider,
            seed=7,
            sleep_fn=sleeps.append,
        )

        action = agent.act_from_state(state)

        assert action == Action.PLAY_CARD_0
        assert sleeps == []  # No backoff sleep on parse/validation corrective retry
        assert len(provider.requests) == 2

        second_messages = provider.requests[1].messages
        assert len(second_messages) == 4
        assert second_messages[2].role == "assistant"
        assert second_messages[2].content == "I think I will play card 0"
        assert second_messages[3].role == "user"
        assert "not valid JSON" in second_messages[3].content
        assert "PLAY_CARD_0 (1 de Espadas)" in second_messages[3].content

        snap = agent.telemetry.snapshot()
        assert snap.calls == 2
        assert snap.input_tokens == 230
        assert snap.output_tokens == 35
        assert snap.retry_count == 1
        assert snap.fallback_count == 0
        assert snap.fallback_rate == 0.0

    def test_retries_with_corrective_message_on_illegal_action(self) -> None:
        state = _make_state()
        provider = ScriptedProvider(
            [
                _ok_response("RETRUCO", "Trying illegal raise"),
                _ok_response("TRUCO", "Legal opening truco"),
            ]
        )
        agent = LLMAgent(config=_make_config(max_retries=2), provider=provider, seed=7)

        action = agent.act_from_state(state)

        assert action == Action.TRUCO
        assert len(provider.requests) == 2
        corrective_msg = provider.requests[1].messages[-1]
        assert corrective_msg.role == "user"
        assert "Illegal action 'RETRUCO'" in corrective_msg.content
        assert agent.telemetry.snapshot().retry_count == 1
        assert agent.telemetry.snapshot().fallback_count == 0


class TestLLMAgentProviderErrorsAndBackoff:
    def test_exponential_backoff_with_jitter_on_transient_errors(self) -> None:
        state = _make_state()
        provider = ScriptedProvider(
            [
                TransientProviderError("HTTP 429 rate limited"),
                TransientProviderError("HTTP 503 overloaded"),
                _ok_response("ENVIDO", "Succeeded on third attempt"),
            ]
        )
        sleeps: list[float] = []
        agent = LLMAgent(
            config=_make_config(max_retries=2),
            provider=provider,
            seed=123,
            sleep_fn=sleeps.append,
            backoff_base_s=0.5,
            backoff_jitter_s=0.25,
        )

        action = agent.act_from_state(state)

        assert action == Action.ENVIDO
        assert len(provider.requests) == 3
        assert len(sleeps) == 2
        assert 0.5 <= sleeps[0] <= 0.75
        assert 1.0 <= sleeps[1] <= 1.25

        snap = agent.telemetry.snapshot()
        assert snap.calls == 3
        assert snap.retry_count == 2
        assert snap.fallback_count == 0
        assert snap.fallback_rate == 0.0

    def test_fatal_provider_error_does_not_retry_and_uses_seeded_fallback(self) -> None:
        state = _make_state()
        legal_actions = get_legal_actions(state)
        provider = ScriptedProvider(
            [
                FatalProviderError("HTTP 401 unauthorized"),
                _ok_response("ENVIDO", "Should never be reached"),
            ]
        )
        sleeps: list[float] = []
        agent = LLMAgent(
            config=_make_config(max_retries=3),
            provider=provider,
            seed=99,
            sleep_fn=sleeps.append,
        )

        action = agent.act_from_state(state)

        assert action in legal_actions
        assert len(provider.requests) == 1
        assert sleeps == []

        snap = agent.telemetry.snapshot()
        assert snap.calls == 1
        assert snap.retry_count == 0
        assert snap.fallback_count == 1
        assert snap.fallback_rate == 1.0
        assert len(agent.hand_reasoning) == 1
        assert "fallback" in agent.hand_reasoning[0].reasoning.lower()

    def test_generic_provider_error_falls_back_without_crashing(self) -> None:
        state = _make_state()
        legal_actions = get_legal_actions(state)
        provider = ScriptedProvider([LLMProviderError("Malformed provider payload")])
        agent = LLMAgent(config=_make_config(max_retries=2), provider=provider, seed=11)

        action = agent.act_from_state(state)

        assert action in legal_actions
        assert len(provider.requests) == 1
        assert agent.telemetry.snapshot().fallback_count == 1


class TestLLMAgentSeededFallback:
    def test_seeded_random_fallback_is_deterministic_when_retries_exhausted(self) -> None:
        state = _make_state()
        legal_actions = get_legal_actions(state)

        def run_with_seed(seed_val: int) -> Action:
            provider = ScriptedProvider(
                [
                    LLMResponse(content="bad", input_tokens=10, output_tokens=5, latency_ms=10.0),
                    LLMResponse(content="bad", input_tokens=10, output_tokens=5, latency_ms=10.0),
                    LLMResponse(content="bad", input_tokens=10, output_tokens=5, latency_ms=10.0),
                ]
            )
            agent = LLMAgent(
                config=_make_config(max_retries=2),
                provider=provider,
                seed=seed_val,
                sleep_fn=lambda _: None,
            )
            action = agent.act_from_state(state)
            snap = agent.telemetry.snapshot()
            assert snap.calls == 3
            assert snap.retry_count == 2
            assert snap.fallback_count == 1
            assert snap.fallback_rate == 1.0
            assert len(agent.hand_reasoning) == 1
            assert agent.hand_reasoning[0].action == action.name
            return action

        first = run_with_seed(2026)
        second = run_with_seed(2026)
        assert first in legal_actions
        assert first == second

    def test_reseed_produces_same_fallback_sequence(self) -> None:
        state = _make_state()
        provider = ScriptedProvider(
            [
                FatalProviderError("401"),
                FatalProviderError("401"),
                FatalProviderError("401"),
                FatalProviderError("401"),
            ]
        )
        agent = LLMAgent(config=_make_config(max_retries=0), provider=provider, seed=77)
        seq1 = [agent.act_from_state(state), agent.act_from_state(state)]

        agent.seed(77)
        seq2 = [agent.act_from_state(state), agent.act_from_state(state)]
        assert seq1 == seq2
        assert agent.telemetry.snapshot().fallback_rate == 1.0


class TestLLMAgentBudgetGuardrail:
    def test_raises_budget_exceeded_when_max_calls_already_reached(self) -> None:
        state = _make_state()
        provider = ScriptedProvider([_ok_response("ENVIDO"), _ok_response("PLAY_CARD_0")])
        agent = LLMAgent(config=_make_config(max_calls=1), provider=provider, seed=1)

        assert agent.act_from_state(state) == Action.ENVIDO
        with pytest.raises(BudgetExceededError):
            agent.act_from_state(state)

        assert len(provider.requests) == 1

    def test_raises_budget_exceeded_mid_retry_without_exceeding_cap(self) -> None:
        state = _make_state()
        provider = ScriptedProvider(
            [
                LLMResponse(content="not json", input_tokens=50, output_tokens=10, latency_ms=15.0),
                _ok_response("ENVIDO"),
            ]
        )
        agent = LLMAgent(
            config=_make_config(max_retries=2, max_calls=1),
            provider=provider,
            seed=1,
            sleep_fn=lambda _: None,
        )

        with pytest.raises(BudgetExceededError):
            agent.act_from_state(state)

        assert len(provider.requests) == 1
        snap = agent.telemetry.snapshot()
        assert snap.calls == 1
        assert snap.retry_count == 0

    def test_raises_budget_exceeded_mid_transient_retry(self) -> None:
        state = _make_state()
        provider = ScriptedProvider(
            [
                TransientProviderError("HTTP 429"),
                _ok_response("ENVIDO"),
            ]
        )
        sleeps: list[float] = []
        agent = LLMAgent(
            config=_make_config(max_retries=2, max_calls=1),
            provider=provider,
            seed=1,
            sleep_fn=sleeps.append,
        )

        with pytest.raises(BudgetExceededError):
            agent.act_from_state(state)

        assert len(provider.requests) == 1
        assert sleeps == []
        snap = agent.telemetry.snapshot()
        assert snap.calls == 1
        assert snap.retry_count == 0


class TestLLMAgentReasoningAndTurnTrace:
    def test_forwards_reasoning_effort_and_emits_full_turn_trace(self) -> None:
        state = _make_state()
        provider = ScriptedProvider(
            [
                _ok_response(
                    "ENVIDO",
                    "33 envido is very strong",
                    input_tokens=400,
                    output_tokens=90,
                    latency_ms=125.0,
                    cached_tokens=250,
                    reasoning_tokens=60,
                    reasoning_content="Checking 7+6 Espadas = 33.",
                    finish_reason="stop",
                    served_model="gpt-4o-mini-served",
                )
            ]
        )
        traces: list[dict[str, object]] = []
        agent = LLMAgent(
            config=_make_config(reasoning_effort="low"),
            provider=provider,
            seed=42,
            on_turn=traces.append,
        )

        assert agent.last_turn_trace is None
        action = agent.act_from_state(state)

        assert action == Action.ENVIDO
        assert provider.requests[0].reasoning_effort == "low"

        expected_trace = {
            "agent_name": "test-llm",
            "model": "gpt-4o-mini",
            "served_model": "gpt-4o-mini-served",
            "reasoning_effort": "low",
            "action": "ENVIDO",
            "parsed_reasoning": "33 envido is very strong",
            "reasoning_content_chars": len("Checking 7+6 Espadas = 33."),
            "input_tokens": 400,
            "cached_tokens": 250,
            "output_tokens": 90,
            "reasoning_tokens": 60,
            "latency_ms": 125.0,
            "attempts": 1,
            "retries": 0,
            "fallback_used": False,
            "fallback_reason": None,
            "finish_reason": "stop",
            "parse_errors": 0,
            "provider_errors": 0,
        }
        assert agent.last_turn_trace == expected_trace
        assert traces == [expected_trace]

        snap = agent.telemetry.snapshot()
        assert snap.cached_tokens == 250
        assert snap.reasoning_tokens == 60
        assert snap.parse_error_count == 0
        assert snap.provider_error_count == 0
        assert snap.truncation_count == 0

    def test_turn_trace_accumulates_tokens_latency_and_errors_across_retries(self) -> None:
        state = _make_state()
        provider = ScriptedProvider(
            [
                TransientProviderError("HTTP 429"),
                LLMResponse(
                    content="not json",
                    input_tokens=100,
                    output_tokens=20,
                    latency_ms=30.0,
                    raw_model="m-v1",
                    cached_tokens=40,
                    reasoning_tokens=15,
                    reasoning_content="first thought",
                    finish_reason="length",
                    served_model="served-v1",
                ),
                _ok_response(
                    "PLAY_CARD_0",
                    "Fixed response",
                    input_tokens=150,
                    output_tokens=35,
                    latency_ms=50.0,
                    cached_tokens=80,
                    reasoning_tokens=25,
                    reasoning_content="second thought!",
                    finish_reason="stop",
                    served_model="served-v2",
                ),
            ]
        )
        traces: list[dict[str, object]] = []
        agent = LLMAgent(
            config=_make_config(max_retries=2, reasoning_effort="medium"),
            provider=provider,
            seed=7,
            sleep_fn=lambda _: None,
            on_turn=traces.append,
        )

        action = agent.act_from_state(state)

        assert action == Action.PLAY_CARD_0
        assert len(traces) == 1
        trace = agent.last_turn_trace
        assert trace is not None
        assert trace == traces[0]
        assert trace["served_model"] == "served-v2"
        assert trace["reasoning_effort"] == "medium"
        assert trace["action"] == "PLAY_CARD_0"
        assert trace["parsed_reasoning"] == "Fixed response"
        assert trace["reasoning_content_chars"] == len("first thought") + len("second thought!")
        assert trace["input_tokens"] == 250
        assert trace["cached_tokens"] == 120
        assert trace["output_tokens"] == 55
        assert trace["reasoning_tokens"] == 40
        assert trace["latency_ms"] >= 80.0
        assert trace["attempts"] == 3
        assert trace["retries"] == 2
        assert trace["fallback_used"] is False
        assert trace["fallback_reason"] is None
        assert trace["finish_reason"] == "stop"
        assert trace["parse_errors"] == 1
        assert trace["provider_errors"] == 1

        snap = agent.telemetry.snapshot()
        assert snap.calls == 3
        assert snap.input_tokens == 250
        assert snap.cached_tokens == 120
        assert snap.output_tokens == 55
        assert snap.reasoning_tokens == 40
        assert snap.parse_error_count == 1
        assert snap.provider_error_count == 1
        assert snap.truncation_count == 1

    def test_truncation_provider_error_increments_truncation_count_and_traces_fallback(
        self,
    ) -> None:
        state = _make_state()
        provider = ScriptedProvider(
            [
                LLMProviderError(
                    "OpenAI-compatible response truncated with empty content "
                    "(finish_reason='length', max_tokens=128; likely exhausted budget)"
                )
            ]
        )
        traces: list[dict[str, object]] = []
        agent = LLMAgent(
            config=_make_config(max_retries=2),
            provider=provider,
            seed=5,
            on_turn=traces.append,
        )

        action = agent.act_from_state(state)

        assert action in get_legal_actions(state)
        snap = agent.telemetry.snapshot()
        assert snap.provider_error_count == 1
        assert snap.truncation_count == 1
        assert snap.parse_error_count == 0
        assert snap.fallback_count == 1

        trace = agent.last_turn_trace
        assert trace is not None
        assert trace == traces[0]
        assert trace["action"] == action.name
        assert trace["parsed_reasoning"] == ""
        assert trace["fallback_used"] is True
        assert trace["fallback_reason"] is not None
        assert "finish_reason='length'" in trace["fallback_reason"]
        assert trace["finish_reason"] == "length"
        assert trace["attempts"] == 1
        assert trace["retries"] == 0
        assert trace["provider_errors"] == 1
        assert trace["parse_errors"] == 0

    def test_truncated_empty_content_preserves_billed_usage_and_cost_on_fallback(self) -> None:
        state = _make_state()
        reasoning_text = "Thinking through all Truco lines until max_tokens ran out."

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "length",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": reasoning_text,
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1000,
                        "completion_tokens": 256,
                        "prompt_tokens_details": {"cached_tokens": 400},
                        "completion_tokens_details": {"reasoning_tokens": 256},
                    },
                },
            )

        adapter = OpenAICompatAdapter(transport=httpx.MockTransport(handler))
        traces: list[dict[str, object]] = []
        cfg = LLMAgentConfig(
            name="deepseek-test",
            provider="openai",
            model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
            api_key_env="OPENAI_API_KEY",
            temperature=0.2,
            max_tokens=256,
            timeout_s=10.0,
            max_retries=1,
            reasoning_effort="medium",
            downgrade_reasoning_on_truncation=False,
        )
        agent = LLMAgent(config=cfg, provider=adapter, seed=5, on_turn=traces.append)
        try:
            prev_snap = agent.telemetry.snapshot()
            action = agent.act_from_state(state)
        finally:
            adapter.close()

        assert action in get_legal_actions(state)

        snap = agent.telemetry.snapshot()
        assert snap.calls == 1
        assert snap.input_tokens == 1000
        assert snap.cached_tokens == 400
        assert snap.output_tokens == 256
        assert snap.reasoning_tokens == 256
        assert snap.provider_error_count == 1
        assert snap.truncation_count == 1
        assert snap.fallback_count == 1
        assert snap.total_latency_ms > 0.0

        trace = agent.last_turn_trace
        assert trace is not None
        assert trace == traces[0]
        assert trace["served_model"] == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
        assert trace["input_tokens"] == 1000
        assert trace["cached_tokens"] == 400
        assert trace["output_tokens"] == 256
        assert trace["reasoning_tokens"] == 256
        assert trace["reasoning_content_chars"] == len(reasoning_text)
        assert trace["finish_reason"] == "length"
        assert trace["fallback_used"] is True
        assert trace["latency_ms"] == pytest.approx(snap.total_latency_ms)

        expected_cost = estimate_cost_usd(
            "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            1000,
            400,
            256,
        )
        assert expected_cost > 0.0

        turn_meta, _ = _extract_turn_telemetry(
            agent,
            prev_telemetry_snap=prev_snap,
            prev_reasoning_len=0,
            wall_latency_ms=float(trace["latency_ms"]),
            pricing_table=PRICING_TABLE,
        )
        assert turn_meta["estimated_cost_usd"] == pytest.approx(expected_cost, rel=1e-6)

    def test_transient_error_with_partial_response_accumulates_usage_and_falls_back_latency(
        self,
    ) -> None:
        state = _make_state()
        partial = LLMResponse(
            content="",
            input_tokens=300,
            output_tokens=64,
            latency_ms=0.0,
            raw_model="served-partial",
            cached_tokens=100,
            reasoning_tokens=64,
            reasoning_content="aborted reasoning",
            finish_reason="length",
            served_model="served-partial",
        )
        provider = ScriptedProvider(
            [
                TransientProviderError(
                    "provider signaled retryable truncation",
                    retry_after_s=0.25,
                    partial_response=partial,
                ),
                _ok_response(
                    "ENVIDO",
                    "Recovered on retry",
                    input_tokens=350,
                    output_tokens=30,
                    latency_ms=45.0,
                    cached_tokens=150,
                    reasoning_tokens=10,
                    reasoning_content="ok",
                    finish_reason="stop",
                    served_model="served-final",
                ),
            ]
        )
        sleeps: list[float] = []
        traces: list[dict[str, object]] = []
        agent = LLMAgent(
            config=_make_config(max_retries=1),
            provider=provider,
            seed=1,
            sleep_fn=sleeps.append,
            on_turn=traces.append,
        )

        action = agent.act_from_state(state)

        assert action == Action.ENVIDO
        assert len(sleeps) == 1
        assert sleeps[0] >= 0.25

        snap = agent.telemetry.snapshot()
        assert snap.calls == 2
        assert snap.retry_count == 1
        assert snap.provider_error_count == 1
        assert snap.truncation_count == 1
        assert snap.input_tokens == 650
        assert snap.cached_tokens == 250
        assert snap.output_tokens == 94
        assert snap.reasoning_tokens == 74
        assert snap.total_latency_ms > 45.0

        trace = agent.last_turn_trace
        assert trace is not None
        assert trace == traces[0]
        assert trace["input_tokens"] == 650
        assert trace["cached_tokens"] == 250
        assert trace["output_tokens"] == 94
        assert trace["reasoning_tokens"] == 74
        assert trace["reasoning_content_chars"] == len("aborted reasoning") + len("ok")
        assert trace["finish_reason"] == "stop"
        assert trace["served_model"] == "served-final"
        assert trace["latency_ms"] == pytest.approx(snap.total_latency_ms)

    def test_error_classes_preserve_backwards_compatibility(self) -> None:
        base = LLMProviderError("base")
        assert base.partial_response is None

        transient = TransientProviderError("retry", retry_after_s=1.5)
        assert transient.retry_after_s == 1.5
        assert transient.partial_response is None

        fatal = FatalProviderError("fatal")
        assert fatal.partial_response is None

        budget = BudgetExceededError("budget")
        assert budget.partial_response is None

        trunc = ReasoningTruncationError("truncated")
        assert isinstance(trunc, LLMProviderError)
        assert trunc.partial_response is None


class TestLLMAgentReasoningTruncationDowngrade:
    @pytest.mark.parametrize(
        ("current", "expected"),
        [
            (None, "low"),
            ("xhigh", "high"),
            ("high", "medium"),
            ("medium", "low"),
            ("low", "none"),
            ("none", None),
            ("  XHIGH ", "high"),
            ("High", "medium"),
            ("  MeDiUm", "low"),
            ("LOW  ", "none"),
            (" None ", None),
            ("minimal", None),
            ("", None),
            ("   ", None),
        ],
    )
    def test_downgrade_reasoning_effort_helper(
        self, current: str | None, expected: str | None
    ) -> None:
        assert _downgrade_reasoning_effort(current) == expected

    @pytest.mark.parametrize(
        ("initial_effort", "truncations_before_win", "expected_efforts"),
        [
            ("medium", 1, ["medium", "low"]),
            ("medium", 2, ["medium", "low", "none"]),
            ("xhigh", 2, ["xhigh", "high", "medium"]),
            (None, 2, [None, "low", "none"]),
        ],
    )
    def test_downgrades_reasoning_effort_across_truncations_without_mutating_config(
        self,
        initial_effort: str | None,
        truncations_before_win: int,
        expected_efforts: list[str | None],
    ) -> None:
        state = _make_state()
        outcomes: list[LLMResponse | Exception] = [
            ReasoningTruncationError(
                f"truncated #{idx + 1}",
                partial_response=LLMResponse(
                    content="",
                    input_tokens=100,
                    output_tokens=50,
                    latency_ms=20.0,
                    cached_tokens=30,
                    reasoning_tokens=50,
                    reasoning_content="cut off",
                    finish_reason="length",
                    served_model="served-model",
                ),
            )
            for idx in range(truncations_before_win)
        ]
        outcomes.append(
            _ok_response(
                "ENVIDO",
                "Won after downgrade",
                input_tokens=120,
                output_tokens=25,
                latency_ms=35.0,
                cached_tokens=40,
                reasoning_tokens=10,
                reasoning_content="short ok",
                finish_reason="stop",
                served_model="served-model",
            )
        )
        outcomes.append(_ok_response("TRUCO", "Next turn fresh effort"))

        provider = ScriptedProvider(outcomes)
        sleeps: list[float] = []
        traces: list[dict[str, object]] = []
        agent = LLMAgent(
            config=_make_config(max_retries=2, reasoning_effort=initial_effort),
            provider=provider,
            seed=42,
            sleep_fn=sleeps.append,
            on_turn=traces.append,
        )

        action1 = agent.act_from_state(state)

        assert action1 == Action.ENVIDO
        assert sleeps == []
        assert [req.reasoning_effort for req in provider.requests] == expected_efforts
        assert agent.config.reasoning_effort == initial_effort

        winning_effort = expected_efforts[-1]
        trace1 = agent.last_turn_trace
        assert trace1 is not None
        assert trace1["reasoning_effort"] == winning_effort
        assert trace1["attempts"] == truncations_before_win + 1
        assert trace1["retries"] == truncations_before_win
        assert trace1["provider_errors"] == truncations_before_win
        assert trace1["fallback_used"] is False
        assert trace1["finish_reason"] == "stop"
        assert trace1["input_tokens"] == truncations_before_win * 100 + 120
        assert trace1["cached_tokens"] == truncations_before_win * 30 + 40
        assert trace1["output_tokens"] == truncations_before_win * 50 + 25
        assert trace1["reasoning_tokens"] == truncations_before_win * 50 + 10
        assert trace1["reasoning_content_chars"] == (
            truncations_before_win * len("cut off") + len("short ok")
        )

        snap = agent.telemetry.snapshot()
        assert snap.calls == truncations_before_win + 1
        assert snap.retry_count == truncations_before_win
        assert snap.provider_error_count == truncations_before_win
        assert snap.truncation_count == truncations_before_win
        assert snap.fallback_count == 0
        assert snap.input_tokens == truncations_before_win * 100 + 120
        assert snap.cached_tokens == truncations_before_win * 30 + 40
        assert snap.output_tokens == truncations_before_win * 50 + 25
        assert snap.reasoning_tokens == truncations_before_win * 50 + 10

        # Next turn starts fresh at the configured reasoning_effort
        action2 = agent.act_from_state(state)
        assert action2 == Action.TRUCO
        assert provider.requests[-1].reasoning_effort == initial_effort
        assert agent.last_turn_trace is not None
        assert agent.last_turn_trace["reasoning_effort"] == initial_effort

    def test_stops_without_retry_when_already_none(self) -> None:
        state = _make_state()
        provider = ScriptedProvider(
            [
                ReasoningTruncationError(
                    "still truncated at none",
                    partial_response=LLMResponse(
                        content="",
                        input_tokens=80,
                        output_tokens=64,
                        latency_ms=15.0,
                        finish_reason="length",
                    ),
                ),
                _ok_response("ENVIDO", "Should not be called"),
            ]
        )
        agent = LLMAgent(
            config=_make_config(max_retries=2, reasoning_effort="none"),
            provider=provider,
            seed=7,
        )

        action = agent.act_from_state(state)

        assert action in get_legal_actions(state)
        assert [req.reasoning_effort for req in provider.requests] == ["none"]
        snap = agent.telemetry.snapshot()
        assert snap.calls == 1
        assert snap.retry_count == 0
        assert snap.truncation_count == 1
        assert snap.provider_error_count == 1
        assert snap.fallback_count == 1
        assert agent.last_turn_trace is not None
        assert agent.last_turn_trace["reasoning_effort"] == "none"
        assert agent.last_turn_trace["fallback_used"] is True
        assert agent.last_turn_trace["finish_reason"] == "length"

    def test_stops_after_reaching_none_even_with_remaining_retries(self) -> None:
        state = _make_state()
        provider = ScriptedProvider(
            [
                ReasoningTruncationError("truncated at medium"),
                ReasoningTruncationError("truncated at low"),
                ReasoningTruncationError("truncated at none"),
                _ok_response("ENVIDO", "Should not be reached"),
            ]
        )
        agent = LLMAgent(
            config=_make_config(max_retries=5, reasoning_effort="medium"),
            provider=provider,
            seed=7,
        )

        action = agent.act_from_state(state)

        assert action in get_legal_actions(state)
        assert [req.reasoning_effort for req in provider.requests] == ["medium", "low", "none"]
        snap = agent.telemetry.snapshot()
        assert snap.calls == 3
        assert snap.retry_count == 2
        assert snap.truncation_count == 3
        assert snap.fallback_count == 1
        assert agent.last_turn_trace is not None
        assert agent.last_turn_trace["reasoning_effort"] == "none"
        assert agent.last_turn_trace["fallback_used"] is True

    def test_respects_downgrade_reasoning_on_truncation_false(self) -> None:
        state = _make_state()
        provider = ScriptedProvider(
            [
                ReasoningTruncationError(
                    "truncated",
                    partial_response=LLMResponse(
                        content="",
                        input_tokens=200,
                        output_tokens=128,
                        latency_ms=25.0,
                        reasoning_tokens=128,
                        finish_reason="length",
                    ),
                ),
                _ok_response("ENVIDO", "Should not retry"),
            ]
        )
        agent = LLMAgent(
            config=_make_config(
                max_retries=2,
                reasoning_effort="medium",
                downgrade_reasoning_on_truncation=False,
            ),
            provider=provider,
            seed=9,
        )

        action = agent.act_from_state(state)

        assert action in get_legal_actions(state)
        assert len(provider.requests) == 1
        snap = agent.telemetry.snapshot()
        assert snap.calls == 1
        assert snap.retry_count == 0
        assert snap.truncation_count == 1
        assert snap.provider_error_count == 1
        assert snap.fallback_count == 1
        assert snap.input_tokens == 200
        assert snap.output_tokens == 128
        assert snap.reasoning_tokens == 128
        assert agent.last_turn_trace is not None
        assert agent.last_turn_trace["reasoning_effort"] == "medium"
        assert agent.last_turn_trace["fallback_used"] is True

    def test_respects_max_retries_zero_on_truncation(self) -> None:
        state = _make_state()
        provider = ScriptedProvider(
            [
                ReasoningTruncationError("truncated"),
                _ok_response("ENVIDO", "Should not retry"),
            ]
        )
        agent = LLMAgent(
            config=_make_config(max_retries=0, reasoning_effort="medium"),
            provider=provider,
            seed=9,
        )

        action = agent.act_from_state(state)

        assert action in get_legal_actions(state)
        assert len(provider.requests) == 1
        snap = agent.telemetry.snapshot()
        assert snap.calls == 1
        assert snap.retry_count == 0
        assert snap.truncation_count == 1
        assert snap.fallback_count == 1

    def test_respects_max_calls_budget_before_downgrade_retry(self) -> None:
        state = _make_state()
        provider = ScriptedProvider(
            [
                ReasoningTruncationError(
                    "truncated",
                    partial_response=LLMResponse(
                        content="",
                        input_tokens=150,
                        output_tokens=64,
                        latency_ms=18.0,
                        finish_reason="length",
                    ),
                ),
                _ok_response("ENVIDO", "Should not exceed budget"),
            ]
        )
        agent = LLMAgent(
            config=_make_config(max_retries=2, max_calls=1, reasoning_effort="medium"),
            provider=provider,
            seed=9,
        )

        with pytest.raises(BudgetExceededError):
            agent.act_from_state(state)

        assert len(provider.requests) == 1
        snap = agent.telemetry.snapshot()
        assert snap.calls == 1
        assert snap.retry_count == 0
        assert snap.truncation_count == 1
        assert snap.provider_error_count == 1
        assert snap.input_tokens == 150
        assert snap.output_tokens == 64

    def test_end_to_end_openai_compat_truncation_downgrades_and_recovers(self) -> None:
        state = _make_state()
        seen_bodies: list[dict[str, object]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_bodies.append(body)
            if len(seen_bodies) == 1:
                return httpx.Response(
                    200,
                    json={
                        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "length",
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "reasoning_content": "Overthinking...",
                                },
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 400,
                            "completion_tokens": 128,
                            "prompt_tokens_details": {"cached_tokens": 100},
                            "completion_tokens_details": {"reasoning_tokens": 128},
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": '{"action": "ENVIDO", "reasoning": "33 envido"}',
                                "reasoning_content": "33 envido.",
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 410,
                        "completion_tokens": 40,
                        "prompt_tokens_details": {"cached_tokens": 200},
                        "completion_tokens_details": {"reasoning_tokens": 20},
                    },
                },
            )

        adapter = OpenAICompatAdapter(transport=httpx.MockTransport(handler))
        cfg = LLMAgentConfig(
            name="deepseek-test",
            provider="openai",
            model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
            api_key_env="OPENAI_API_KEY",
            temperature=0.2,
            max_tokens=128,
            timeout_s=10.0,
            max_retries=2,
            reasoning_effort="medium",
        )
        agent = LLMAgent(config=cfg, provider=adapter, seed=5)
        try:
            action = agent.act_from_state(state)
        finally:
            adapter.close()

        assert action == Action.ENVIDO
        assert [b["reasoning_effort"] for b in seen_bodies] == ["medium", "low"]
        assert agent.config.reasoning_effort == "medium"

        snap = agent.telemetry.snapshot()
        assert snap.calls == 2
        assert snap.retry_count == 1
        assert snap.provider_error_count == 1
        assert snap.truncation_count == 1
        assert snap.fallback_count == 0
        assert snap.input_tokens == 810
        assert snap.cached_tokens == 300
        assert snap.output_tokens == 168
        assert snap.reasoning_tokens == 148

        trace = agent.last_turn_trace
        assert trace is not None
        assert trace["reasoning_effort"] == "low"
        assert trace["fallback_used"] is False
        assert trace["finish_reason"] == "stop"
        assert trace["input_tokens"] == 810
        assert trace["cached_tokens"] == 300
        assert trace["output_tokens"] == 168
        assert trace["reasoning_tokens"] == 148
        assert trace["reasoning_content_chars"] == len("Overthinking...") + len("33 envido.")
