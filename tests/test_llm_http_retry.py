"""Tests for Retry-After header parsing and non-retryable 429 classification."""

import json

import httpx
import pytest

from truco_bot.agents.llm.agent import LLMAgent
from truco_bot.agents.llm.config import LLMAgentConfig
from truco_bot.agents.llm.port import FatalProviderError, TransientProviderError
from truco_bot.agents.llm.providers import OpenAICompatAdapter
from truco_bot.agents.llm.providers._http import post_json
from truco_bot.core.actions import Action
from truco_bot.core.card import Suit, create_card
from truco_bot.core.state import GameState, create_initial_hand_state, get_legal_actions

FATAL_429_CODES = (
    "spend_limit_exceeded",
    "account_paused",
    "daily_free_tokens_used",
    "insufficient_quota",
)

RETRYABLE_429_CODES = (
    "rate_limit_exceeded",
    "concurrency_limit_exceeded",
    "uncached_prompt_budget",
)


def _make_state() -> GameState:
    hands = [
        [create_card(1, Suit.ESPADAS), create_card(7, Suit.ESPADAS), create_card(6, Suit.ESPADAS)],
        [create_card(4, Suit.COPAS), create_card(5, Suit.OROS), create_card(12, Suit.BASTOS)],
    ]
    return create_initial_hand_state(hands=hands, mano=0, score_p0=10, score_p1=8, max_score=30)


def _make_config(*, max_retries: int = 2) -> LLMAgentConfig:
    return LLMAgentConfig(
        name="test-llm",
        provider="openai",
        model="gpt-4o-mini",
        api_key_env="OPENAI_API_KEY",
        temperature=0.2,
        max_tokens=128,
        timeout_s=10.0,
        max_retries=max_retries,
    )


def _openai_ok_response(action: str = "ENVIDO") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps({"action": action, "reasoning": "solid play"}),
                    }
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 12},
        },
    )


class TestFatal429Classification:
    @pytest.mark.parametrize("code", FATAL_429_CODES)
    @pytest.mark.parametrize("shape", ["nested", "top_level"])
    def test_fatal_429_codes_raise_fatal_provider_error(self, code: str, shape: str) -> None:
        body = {"error": {"code": code, "message": "blocked"}} if shape == "nested" else {"code": code}

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, json=body)

        with (
            httpx.Client(transport=httpx.MockTransport(handler)) as client,
            pytest.raises(FatalProviderError, match=code),
        ):
                post_json(
                    client,
                    "https://example.test/v1/chat/completions",
                    headers={},
                    payload={"model": "test"},
                    timeout_s=5.0,
                )

    @pytest.mark.parametrize("code", FATAL_429_CODES)
    def test_llm_agent_does_not_retry_fatal_429_errors(self, code: str) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(429, json={"error": {"code": code}})

        adapter = OpenAICompatAdapter(
            api_key="sk-test",
            transport=httpx.MockTransport(handler),
        )
        sleeps: list[float] = []
        state = _make_state()
        legal_actions = get_legal_actions(state)
        agent = LLMAgent(
            config=_make_config(max_retries=3),
            provider=adapter,
            seed=42,
            sleep_fn=sleeps.append,
        )
        try:
            action = agent.act_from_state(state)
        finally:
            adapter.close()

        assert action in legal_actions
        assert calls == 1
        assert sleeps == []
        snap = agent.telemetry.snapshot()
        assert snap.calls == 1
        assert snap.retry_count == 0
        assert snap.fallback_count == 1


class TestRetryableErrorsAndRetryAfter:
    @pytest.mark.parametrize("code", RETRYABLE_429_CODES)
    def test_retryable_429_codes_parse_retry_after_header(self, code: str) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                429,
                headers={"Retry-After": "3"},
                json={"error": {"code": code, "message": "slow down"}},
            )

        with (
            httpx.Client(transport=httpx.MockTransport(handler)) as client,
            pytest.raises(TransientProviderError) as exc_info,
        ):
                post_json(
                    client,
                    "https://example.test/v1/chat/completions",
                    headers={},
                    payload={"model": "test"},
                    timeout_s=5.0,
                )

        assert exc_info.value.retry_after_s == 3.0

    def test_503_with_retry_after_passes_retry_after_s(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                503,
                headers={"retry-after": "3"},
                json={"error": {"message": "overloaded"}},
            )

        with (
            httpx.Client(transport=httpx.MockTransport(handler)) as client,
            pytest.raises(TransientProviderError) as exc_info,
        ):
                post_json(
                    client,
                    "https://example.test/v1/chat/completions",
                    headers={},
                    payload={"model": "test"},
                    timeout_s=5.0,
                )

        assert exc_info.value.retry_after_s == 3.0

    def test_503_ignores_fatal_429_code_list(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"error": {"code": "insufficient_quota"}})

        with (
            httpx.Client(transport=httpx.MockTransport(handler)) as client,
            pytest.raises(TransientProviderError) as exc_info,
        ):
                post_json(
                    client,
                    "https://example.test/v1/chat/completions",
                    headers={},
                    payload={"model": "test"},
                    timeout_s=5.0,
                )

        assert exc_info.value.retry_after_s is None

    @pytest.mark.parametrize(
        "headers",
        [
            {},
            {"Retry-After": ""},
            {"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"},
            {"Retry-After": "not-a-number"},
            {"Retry-After": "-2"},
            {"Retry-After": "nan"},
            {"Retry-After": "inf"},
        ],
    )
    def test_missing_or_invalid_retry_after_sets_none(self, headers: dict[str, str]) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, headers=headers, json={"error": {"code": "rate_limit_exceeded"}})

        with (
            httpx.Client(transport=httpx.MockTransport(handler)) as client,
            pytest.raises(TransientProviderError) as exc_info,
        ):
                post_json(
                    client,
                    "https://example.test/v1/chat/completions",
                    headers={},
                    payload={"model": "test"},
                    timeout_s=5.0,
                )

        assert exc_info.value.retry_after_s is None

    @pytest.mark.parametrize(
        ("status_code", "body"),
        [
            (429, b"not json at all"),
            (429, b'["list", "payload"]'),
            (429, b'{"error": "plain string"}'),
        ],
    )
    def test_malformed_or_unexpected_429_body_falls_back_to_transient_error(
        self, status_code: int, body: bytes
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status_code, content=body, headers={"Retry-After": "2.5"})

        with (
            httpx.Client(transport=httpx.MockTransport(handler)) as client,
            pytest.raises(TransientProviderError) as exc_info,
        ):
                post_json(
                    client,
                    "https://example.test/v1/chat/completions",
                    headers={},
                    payload={"model": "test"},
                    timeout_s=5.0,
                )

        assert exc_info.value.retry_after_s == 2.5

    def test_agent_honors_retry_after_and_succeeds_on_retry(self) -> None:
        attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "3"},
                    json={"error": {"code": "rate_limit_exceeded"}},
                )
            return _openai_ok_response("ENVIDO")

        adapter = OpenAICompatAdapter(
            api_key="sk-test",
            transport=httpx.MockTransport(handler),
        )
        sleeps: list[float] = []
        agent = LLMAgent(
            config=_make_config(max_retries=2),
            provider=adapter,
            seed=7,
            sleep_fn=sleeps.append,
            backoff_base_s=0.5,
            backoff_jitter_s=0.25,
        )
        try:
            action = agent.act_from_state(_make_state())
        finally:
            adapter.close()

        assert action == Action.ENVIDO
        assert attempts == 2
        assert sleeps == [3.0]

    def test_agent_caps_retry_after_sleep_at_60_seconds(self) -> None:
        attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return httpx.Response(
                    503,
                    headers={"Retry-After": "120"},
                    json={"error": "maintenance"},
                )
            return _openai_ok_response("TRUCO")

        adapter = OpenAICompatAdapter(
            api_key="sk-test",
            transport=httpx.MockTransport(handler),
        )
        sleeps: list[float] = []
        agent = LLMAgent(
            config=_make_config(max_retries=1),
            provider=adapter,
            seed=7,
            sleep_fn=sleeps.append,
            backoff_base_s=0.5,
            backoff_jitter_s=0.25,
        )
        try:
            action = agent.act_from_state(_make_state())
        finally:
            adapter.close()

        assert action == Action.TRUCO
        assert sleeps == [60.0]

    def test_agent_uses_exponential_backoff_when_retry_after_is_missing_or_smaller(self) -> None:
        attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "invalid-date"},
                    json={"error": {"code": "concurrency_limit_exceeded"}},
                )
            if attempts == 2:
                return httpx.Response(
                    503,
                    headers={"Retry-After": "0.1"},
                    json={"error": "busy"},
                )
            return _openai_ok_response("ENVIDO")

        adapter = OpenAICompatAdapter(
            api_key="sk-test",
            transport=httpx.MockTransport(handler),
        )
        sleeps: list[float] = []
        agent = LLMAgent(
            config=_make_config(max_retries=2),
            provider=adapter,
            seed=123,
            sleep_fn=sleeps.append,
            backoff_base_s=0.5,
            backoff_jitter_s=0.25,
        )
        try:
            action = agent.act_from_state(_make_state())
        finally:
            adapter.close()

        assert action == Action.ENVIDO
        assert len(sleeps) == 2
        assert 0.5 <= sleeps[0] <= 0.75
        assert 1.0 <= sleeps[1] <= 1.25
