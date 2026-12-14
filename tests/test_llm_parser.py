from dataclasses import FrozenInstanceError

import pytest

from truco_bot.agents.llm import (
    BudgetExceededError,
    FatalProviderError,
    HandSummary,
    LLMAgentConfig,
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMRequest,
    LLMResponse,
    LLMTelemetrySnapshot,
    MatchContext,
    ParsedDecision,
    ParseValidationError,
    TelemetryTracker,
    TransientProviderError,
    parse_and_validate,
)
from truco_bot.core.actions import Action


class TestConfigContracts:
    def test_llm_agent_config_defaults_and_immutability(self) -> None:
        cfg = LLMAgentConfig(name="gpt-mini", provider="openai", model="gpt-4o-mini")
        assert cfg.api_key_env is None
        assert cfg.base_url is None
        assert cfg.temperature == 0.2
        assert cfg.max_tokens == 16384
        assert cfg.timeout_s == 30.0
        assert cfg.max_retries == 2
        assert cfg.max_calls is None
        assert cfg.reasoning_effort is None

        with pytest.raises(FrozenInstanceError):
            cfg.temperature = 0.9  # type: ignore[misc]

    def test_hand_summary_and_match_context(self) -> None:
        summary = HandSummary(
            hand_number=1,
            mano=0,
            envido_summary="Not called",
            truco_summary="You TRUCO -> Opp NO_QUIERO -> You won (+1)",
            winner=0,
            points_delta_p0=1,
            points_delta_p1=0,
            score_after_p0=1,
            score_after_p1=0,
        )
        ctx_empty = MatchContext(
            target_score=30,
            match_score_p0=0,
            match_score_p1=0,
            hand_number=1,
        )
        assert ctx_empty.history == ()

        ctx = MatchContext(
            target_score=30,
            match_score_p0=1,
            match_score_p1=0,
            hand_number=2,
            history=(summary,),
        )
        assert len(ctx.history) == 1
        assert ctx.history[0].winner == 0


class TestPortContracts:
    def test_request_and_response_defaults(self) -> None:
        msg = LLMMessage(role="user", content="Play your turn")
        req = LLMRequest(
            model="gpt-4o-mini",
            messages=(msg,),
            temperature=0.2,
            max_tokens=256,
            timeout_s=30.0,
        )
        assert req.json_mode is True
        assert req.reasoning_effort is None

        resp = LLMResponse(
            content='{"action": "PLAY_CARD_0", "reasoning": "strongest"}',
            input_tokens=100,
            output_tokens=20,
            latency_ms=150.5,
        )
        assert resp.raw_model is None
        assert resp.cached_tokens is None
        assert resp.reasoning_tokens is None
        assert resp.reasoning_content is None
        assert resp.finish_reason is None
        assert resp.served_model is None

    def test_provider_protocol_structural_conformance(self) -> None:
        class FakeProvider:
            def complete(self, request: LLMRequest) -> LLMResponse:
                return LLMResponse(
                    content="{}",
                    input_tokens=1,
                    output_tokens=1,
                    latency_ms=1.0,
                    raw_model=request.model,
                )

        provider: LLMProvider = FakeProvider()
        req = LLMRequest(
            model="fake-model",
            messages=(LLMMessage(role="user", content="hi"),),
            temperature=0.0,
            max_tokens=32,
            timeout_s=5.0,
        )
        resp = provider.complete(req)
        assert resp.raw_model == "fake-model"

    def test_error_hierarchy(self) -> None:
        assert issubclass(LLMProviderError, Exception)
        assert issubclass(TransientProviderError, LLMProviderError)
        assert issubclass(FatalProviderError, LLMProviderError)
        assert issubclass(BudgetExceededError, LLMProviderError)
        assert not issubclass(TransientProviderError, FatalProviderError)
        assert not issubclass(FatalProviderError, TransientProviderError)
        assert not issubclass(BudgetExceededError, TransientProviderError)


class TestParseAndValidate:
    def test_parses_strict_json(self) -> None:
        text = '{"action": "PLAY_CARD_0", "reasoning": "Lead with the highest card."}'
        result = parse_and_validate(text, [Action.PLAY_CARD_0, Action.PLAY_CARD_1, Action.ENVIDO])
        assert result == ParsedDecision(
            action=Action.PLAY_CARD_0,
            reasoning="Lead with the highest card.",
        )

    def test_recovers_json_in_markdown_fences(self) -> None:
        text = '```json\n{"action": "ENVIDO", "reasoning": "31 points in hand"}\n```'
        result = parse_and_validate(text, [Action.PLAY_CARD_0, Action.ENVIDO])
        assert result.action is Action.ENVIDO
        assert result.reasoning == "31 points in hand"

    def test_recovers_json_in_plain_code_fences_with_whitespace(self) -> None:
        text = '  \n```\n  {"action": "QUIERO_TRUCO", "reasoning": "Have Ancho de Espadas"} \n```\n '
        result = parse_and_validate(text, [Action.QUIERO_TRUCO, Action.NO_QUIERO_TRUCO])
        assert result.action is Action.QUIERO_TRUCO

    def test_normalizes_action_case_and_whitespace(self) -> None:
        text = '{"action": "  play_card_1 ", "reasoning": "Save the ancho"}'
        result = parse_and_validate(text, [Action.PLAY_CARD_0, Action.PLAY_CARD_1])
        assert result.action is Action.PLAY_CARD_1

    def test_defaults_missing_reasoning_to_empty_string(self) -> None:
        text = '{"action": "IR_AL_MAZO"}'
        result = parse_and_validate(text, [Action.PLAY_CARD_0, Action.IR_AL_MAZO])
        assert result == ParsedDecision(action=Action.IR_AL_MAZO, reasoning="")

    @pytest.mark.parametrize(
        "bad_text",
        [
            "",
            "   ",
            "I choose PLAY_CARD_0",
            '{"action": "PLAY_CARD_0"',
            '["PLAY_CARD_0"]',
            '"PLAY_CARD_0"',
            "42",
        ],
    )
    def test_rejects_malformed_json_or_non_object(self, bad_text: str) -> None:
        with pytest.raises(ParseValidationError) as exc_info:
            parse_and_validate(bad_text, [Action.PLAY_CARD_0])
        assert isinstance(exc_info.value, ValueError)
        assert exc_info.value.reason

    @pytest.mark.parametrize(
        "payload",
        [
            '{"reasoning": "forgot action"}',
            '{"action": "", "reasoning": "empty"}',
            '{"action": "   ", "reasoning": "blank"}',
            '{"action": 0, "reasoning": "int instead of str"}',
            '{"action": null, "reasoning": "null"}',
        ],
    )
    def test_rejects_missing_or_invalid_action_field(self, payload: str) -> None:
        with pytest.raises(ParseValidationError) as exc_info:
            parse_and_validate(payload, [Action.PLAY_CARD_0])
        assert exc_info.value.reason

    def test_rejects_unknown_action_name(self) -> None:
        text = '{"action": "FLOR", "reasoning": "I have flor"}'
        with pytest.raises(ParseValidationError) as exc_info:
            parse_and_validate(text, [Action.PLAY_CARD_0, Action.ENVIDO])
        assert "FLOR" in exc_info.value.reason

    def test_rejects_illegal_action(self) -> None:
        text = '{"action": "TRUCO", "reasoning": "Bluffing"}'
        with pytest.raises(ParseValidationError) as exc_info:
            parse_and_validate(text, [Action.PLAY_CARD_0, Action.ENVIDO])
        assert "TRUCO" in exc_info.value.reason

    def test_rejects_non_string_reasoning(self) -> None:
        text = '{"action": "PLAY_CARD_0", "reasoning": ["step 1", "step 2"]}'
        with pytest.raises(ParseValidationError) as exc_info:
            parse_and_validate(text, [Action.PLAY_CARD_0])
        assert "reasoning" in exc_info.value.reason.lower()

    def test_rejects_when_legal_actions_empty(self) -> None:
        text = '{"action": "PLAY_CARD_0", "reasoning": "only option"}'
        with pytest.raises(ParseValidationError):
            parse_and_validate(text, [])


class TestTelemetryTracker:
    def test_empty_snapshot_handles_zero_calls(self) -> None:
        tracker = TelemetryTracker()
        snap = tracker.snapshot()
        assert snap == LLMTelemetrySnapshot(
            calls=0,
            input_tokens=0,
            output_tokens=0,
            total_latency_ms=0.0,
            mean_latency_ms=0.0,
            retry_count=0,
            fallback_count=0,
            fallback_rate=0.0,
        )
        assert snap.to_dict() == {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_latency_ms": 0.0,
            "mean_latency_ms": 0.0,
            "retry_count": 0,
            "fallback_count": 0,
            "fallback_rate": 0.0,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "parse_error_count": 0,
            "provider_error_count": 0,
            "truncation_count": 0,
        }

    def test_aggregates_calls_tokens_latency_retries_and_decisions(self) -> None:
        tracker = TelemetryTracker()
        # Decision 1: succeeds on first call
        tracker.record_call(input_tokens=100, output_tokens=25, latency_ms=200.0)
        tracker.record_decision(used_fallback=False)

        # Decision 2: 2 retries (3 calls total), then fallback
        tracker.record_call(input_tokens=120, output_tokens=None, latency_ms=100.0)
        tracker.record_retry()
        tracker.record_call(input_tokens=None, output_tokens=30, latency_ms=300.0)
        tracker.record_retry()
        tracker.record_call(input_tokens=80, output_tokens=15, latency_ms=200.0)
        tracker.record_decision(used_fallback=True)

        snap = tracker.snapshot()
        assert snap.calls == 4
        assert snap.input_tokens == 300
        assert snap.output_tokens == 70
        assert snap.total_latency_ms == pytest.approx(800.0)
        assert snap.mean_latency_ms == pytest.approx(200.0)
        assert snap.retry_count == 2
        assert snap.fallback_count == 1
        assert snap.fallback_rate == pytest.approx(0.5)

    def test_record_fallback_without_record_decision_stays_in_unit_interval(self) -> None:
        tracker = TelemetryTracker()
        tracker.record_call(input_tokens=50, output_tokens=10, latency_ms=50.0)
        tracker.record_call(input_tokens=50, output_tokens=10, latency_ms=50.0)
        tracker.record_fallback()

        snap = tracker.snapshot()
        assert snap.fallback_count == 1
        assert snap.fallback_rate == pytest.approx(0.5)

        # Fallback with zero completed calls (e.g. immediate network timeout)
        tracker2 = TelemetryTracker()
        tracker2.record_fallback()
        snap2 = tracker2.snapshot()
        assert snap2.fallback_count == 1
        assert snap2.fallback_rate == pytest.approx(1.0)

    def test_reset_clears_all_counters(self) -> None:
        tracker = TelemetryTracker()
        tracker.record_call(
            input_tokens=10,
            output_tokens=5,
            latency_ms=12.5,
            cached_tokens=4,
            reasoning_tokens=3,
        )
        tracker.record_retry()
        tracker.record_parse_error()
        tracker.record_provider_error(truncated=True)
        tracker.record_decision(used_fallback=True)

        tracker.reset()
        snap = tracker.snapshot()
        assert snap.calls == 0
        assert snap.input_tokens == 0
        assert snap.output_tokens == 0
        assert snap.cached_tokens == 0
        assert snap.reasoning_tokens == 0
        assert snap.total_latency_ms == 0.0
        assert snap.mean_latency_ms == 0.0
        assert snap.retry_count == 0
        assert snap.fallback_count == 0
        assert snap.fallback_rate == 0.0
        assert snap.parse_error_count == 0
        assert snap.provider_error_count == 0
        assert snap.truncation_count == 0

    def test_tracks_cached_reasoning_tokens_and_error_counts(self) -> None:
        tracker = TelemetryTracker()
        tracker.record_call(
            input_tokens=200,
            output_tokens=60,
            latency_ms=100.0,
            cached_tokens=150,
            reasoning_tokens=40,
        )
        tracker.record_call(
            input_tokens=180,
            output_tokens=50,
            latency_ms=120.0,
            cached_tokens=None,
            reasoning_tokens=25,
        )
        tracker.record_parse_error()
        tracker.record_provider_error(truncated=False)
        tracker.record_provider_error(truncated=True)
        tracker.record_truncation()

        snap = tracker.snapshot()
        assert snap.cached_tokens == 150
        assert snap.reasoning_tokens == 65
        assert snap.parse_error_count == 1
        assert snap.provider_error_count == 2
        assert snap.truncation_count == 2
