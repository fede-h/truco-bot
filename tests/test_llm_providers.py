import json
from typing import Any

import httpx
import pytest

from truco_bot.agents.llm.port import (
    FatalProviderError,
    LLMMessage,
    LLMProviderError,
    LLMRequest,
    ReasoningTruncationError,
    TransientProviderError,
)
from truco_bot.agents.llm.providers import (
    AnthropicAdapter,
    GeminiAdapter,
    OpenAICompatAdapter,
)


def _sample_request(
    *,
    model: str = "gpt-4o-mini",
    temperature: float | None = 0.2,
    json_mode: bool = True,
    reasoning_effort: str | None = None,
) -> LLMRequest:
    return LLMRequest(
        model=model,
        messages=(
            LLMMessage(role="system", content="You play Truco."),
            LLMMessage(role="user", content="Your turn."),
        ),
        temperature=temperature,
        max_tokens=256,
        timeout_s=15.0,
        json_mode=json_mode,
        reasoning_effort=reasoning_effort,
    )


class TestOpenAICompatAdapter:
    def test_sends_expected_request_and_extracts_response(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["method"] = request.method
            captured["url"] = str(request.url)
            captured["headers"] = dict(request.headers)
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-123",
                    "model": "gpt-4o-mini-2024-07-18",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": '{"action": "TRUCO", "reasoning": "strong hand"}',
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 24},
                },
            )

        adapter = OpenAICompatAdapter(
            base_url="https://api.openai.com/v1/",
            api_key="sk-test-key",
            transport=httpx.MockTransport(handler),
        )
        try:
            response = adapter.complete(_sample_request(json_mode=True))
        finally:
            adapter.close()

        assert captured["method"] == "POST"
        assert captured["url"] == "https://api.openai.com/v1/chat/completions"
        assert captured["headers"]["authorization"] == "Bearer sk-test-key"
        assert captured["headers"]["user-agent"] == "truco-bot/1.0"
        assert "x-opencode-session" not in captured["headers"]
        assert captured["body"] == {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "You play Truco."},
                {"role": "user", "content": "Your turn."},
            ],
            "temperature": 0.2,
            "max_tokens": 256,
            "response_format": {"type": "json_object"},
        }
        assert response.content == '{"action": "TRUCO", "reasoning": "strong hand"}'
        assert response.input_tokens == 120
        assert response.output_tokens == 24
        assert response.raw_model == "gpt-4o-mini-2024-07-18"
        assert response.served_model == "gpt-4o-mini-2024-07-18"
        assert response.cached_tokens is None
        assert response.reasoning_tokens is None
        assert response.reasoning_content is None
        assert response.finish_reason is None
        assert "reasoning_effort" not in captured["body"]
        assert response.latency_ms >= 0.0

    def test_sends_reasoning_effort_and_extracts_reasoning_and_cache_telemetry(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-456",
                    "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": '{"action": "ENVIDO", "reasoning": "33 points"}',
                                "reasoning_content": "Let me calculate my envido score: 20+7+6=33.",
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 500,
                        "completion_tokens": 140,
                        "prompt_tokens_details": {"cached_tokens": 320},
                        "completion_tokens_details": {"reasoning_tokens": 95},
                    },
                },
            )

        adapter = OpenAICompatAdapter(
            base_url="https://api.example.com/v1",
            api_key="sk-test",
            transport=httpx.MockTransport(handler),
        )
        try:
            response = adapter.complete(
                _sample_request(
                    model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
                    reasoning_effort="low",
                )
            )
        finally:
            adapter.close()

        assert captured["body"]["reasoning_effort"] == "low"
        assert response.content == '{"action": "ENVIDO", "reasoning": "33 points"}'
        assert response.input_tokens == 500
        assert response.output_tokens == 140
        assert response.cached_tokens == 320
        assert response.reasoning_tokens == 95
        assert response.reasoning_content == "Let me calculate my envido score: 20+7+6=33."
        assert response.finish_reason == "stop"
        assert response.served_model == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
        assert response.raw_model == "deepseek-ai/DeepSeek-V4.1-Flash-1017"

    def test_empty_content_with_finish_reason_length_raises_truncation_error(self) -> None:
        resp = httpx.Response(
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
                            "reasoning_content": "Thinking forever...",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 512,
                    "completion_tokens": 128,
                    "prompt_tokens_details": {"cached_tokens": 256},
                    "completion_tokens_details": {"reasoning_tokens": 128},
                },
            },
        )
        adapter = OpenAICompatAdapter(transport=httpx.MockTransport(lambda _: resp))
        try:
            with pytest.raises(ReasoningTruncationError, match="finish_reason='length'") as exc_info:
                adapter.complete(_sample_request())
        finally:
            adapter.close()

        assert isinstance(exc_info.value, LLMProviderError)
        partial = exc_info.value.partial_response
        assert partial is not None
        assert partial.content == ""
        assert partial.input_tokens == 512
        assert partial.cached_tokens == 256
        assert partial.output_tokens == 128
        assert partial.reasoning_tokens == 128
        assert partial.reasoning_content == "Thinking forever..."
        assert partial.finish_reason == "length"
        assert partial.served_model == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
        assert partial.raw_model == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
        assert partial.latency_ms >= 0.0

    @pytest.mark.parametrize("raw_content", [None, "", "   ", 123])
    def test_empty_content_non_length_preserves_usage_in_partial_response(
        self, raw_content: Any
    ) -> None:
        resp = httpx.Response(
            200,
            json={
                "model": "qwen3.8-27b",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": raw_content,
                            "reasoning_content": "Short thought",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 300,
                    "completion_tokens": 45,
                    "prompt_tokens_details": {"cached_tokens": 120},
                    "completion_tokens_details": {"reasoning_tokens": 40},
                },
            },
        )
        adapter = OpenAICompatAdapter(transport=httpx.MockTransport(lambda _: resp))
        try:
            with pytest.raises(LLMProviderError, match="missing message content") as exc_info:
                adapter.complete(_sample_request())
        finally:
            adapter.close()

        assert not isinstance(exc_info.value, ReasoningTruncationError)
        partial = exc_info.value.partial_response
        assert partial is not None
        assert partial.content == ""
        assert partial.input_tokens == 300
        assert partial.cached_tokens == 120
        assert partial.output_tokens == 45
        assert partial.reasoning_tokens == 40
        assert partial.reasoning_content == "Short thought"
        assert partial.finish_reason == "stop"
        assert partial.served_model == "qwen3.8-27b"
        assert partial.raw_model == "qwen3.8-27b"
        assert partial.latency_ms >= 0.0

    def test_keyless_ollama_omits_auth_header_and_json_mode_false_omits_response_format(
        self,
    ) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["headers"] = dict(request.headers)
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5:14b",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                },
            )

        adapter = OpenAICompatAdapter(
            base_url="http://localhost:11434/v1",
            api_key=None,
            transport=httpx.MockTransport(handler),
        )
        try:
            response = adapter.complete(_sample_request(model="qwen2.5:14b", json_mode=False))
        finally:
            adapter.close()

        assert captured["url"] == "http://localhost:11434/v1/chat/completions"
        assert "authorization" not in captured["headers"]
        assert "response_format" not in captured["body"]
        assert response.content == "ok"
        assert response.input_tokens is None
        assert response.output_tokens is None

    @pytest.mark.parametrize("status_code", [429, 500, 502, 503, 504])
    def test_transient_http_errors_raise_transient_provider_error(self, status_code: int) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status_code, json={"error": "temporary"})

        adapter = OpenAICompatAdapter(
            api_key="sk-test",
            transport=httpx.MockTransport(handler),
        )
        try:
            with pytest.raises(TransientProviderError):
                adapter.complete(_sample_request())
        finally:
            adapter.close()

    @pytest.mark.parametrize("status_code", [400, 401, 403, 404])
    def test_fatal_http_errors_raise_fatal_provider_error(self, status_code: int) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status_code, json={"error": "fatal"})

        adapter = OpenAICompatAdapter(
            api_key="sk-test",
            transport=httpx.MockTransport(handler),
        )
        try:
            with pytest.raises(FatalProviderError):
                adapter.complete(_sample_request())
        finally:
            adapter.close()

    def test_timeout_and_transport_error_raise_transient_provider_error(self) -> None:
        def timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out")

        def network_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        adapter_timeout = OpenAICompatAdapter(transport=httpx.MockTransport(timeout_handler))
        adapter_net = OpenAICompatAdapter(transport=httpx.MockTransport(network_handler))
        try:
            with pytest.raises(TransientProviderError):
                adapter_timeout.complete(_sample_request())
            with pytest.raises(TransientProviderError):
                adapter_net.complete(_sample_request())
        finally:
            adapter_timeout.close()
            adapter_net.close()

    @pytest.mark.parametrize(
        "response",
        [
            httpx.Response(200, text="not-json"),
            httpx.Response(200, json={}),
            httpx.Response(200, json={"choices": []}),
            httpx.Response(200, json={"choices": [{"message": {"content": None}}]}),
        ],
    )
    def test_malformed_response_raises_provider_error(self, response: httpx.Response) -> None:
        adapter = OpenAICompatAdapter(transport=httpx.MockTransport(lambda _: response))
        try:
            with pytest.raises(LLMProviderError):
                adapter.complete(_sample_request())
        finally:
            adapter.close()

    def test_omits_temperature_when_none(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
            )

        adapter = OpenAICompatAdapter(transport=httpx.MockTransport(handler))
        try:
            adapter.complete(_sample_request(model="subq-savant-1.4-free", temperature=None))
        finally:
            adapter.close()

        assert "temperature" not in captured["body"]

    def test_extra_headers_override_user_agent_case_insensitively(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["headers"] = dict(request.headers)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
            )

        adapter = OpenAICompatAdapter(
            base_url="https://api.example.com/v1",
            extra_headers={"User-Agent": "custom-client/2.0", "X-Custom": "value"},
            transport=httpx.MockTransport(handler),
        )
        try:
            adapter.complete(_sample_request())
        finally:
            adapter.close()

        assert captured["headers"]["user-agent"] == "custom-client/2.0"
        assert captured["headers"]["x-custom"] == "value"
        assert "x-opencode-session" not in captured["headers"]

    @pytest.mark.parametrize(
        "base_url",
        [
            "https://opencode.ai/inference/go/openai/v1",
            "https://opencode.ai/zen/go/v1",
        ],
    )
    def test_opencode_go_sends_stable_session_header_across_calls(self, base_url: str) -> None:
        seen_headers: list[dict[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_headers.append(dict(request.headers))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
            )

        adapter = OpenAICompatAdapter(
            base_url=base_url,
            api_key="oc-key",
            transport=httpx.MockTransport(handler),
        )
        try:
            adapter.complete(_sample_request(model="beam-contributor"))
            adapter.complete(_sample_request(model="beam-contributor"))
        finally:
            adapter.close()

        assert len(seen_headers) == 2
        s1 = seen_headers[0]["x-opencode-session"]
        s2 = seen_headers[1]["x-opencode-session"]
        assert s1.startswith("truco-bot-")
        assert len(s1) == len("truco-bot-") + 32
        assert s1 == s2
        assert seen_headers[0]["user-agent"] == "truco-bot/1.0"

    def test_opencode_go_allows_explicit_session_override_case_insensitively(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["headers"] = dict(request.headers)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
            )

        adapter = OpenAICompatAdapter(
            base_url="https://opencode.ai/inference/go/openai/v1",
            extra_headers={"X-OpenCode-Session": "explicit-session-42"},
            transport=httpx.MockTransport(handler),
        )
        try:
            adapter.complete(_sample_request(model="beam-contributor"))
        finally:
            adapter.close()

        assert captured["headers"]["x-opencode-session"] == "explicit-session-42"

    @pytest.mark.parametrize(
        ("message_extra", "expected_reasoning"),
        [
            (
                {"reasoning_details": "Thinking via string reasoning_details."},
                "Thinking via string reasoning_details.",
            ),
            (
                {
                    "reasoning_details": [
                        {"type": "reasoning.summary", "summary": "Summary step"},
                        {"type": "reasoning.text", "text": "Detailed step"},
                        {"type": "reasoning.encrypted", "data": "abc"},
                    ]
                },
                "Summary step\nDetailed step",
            ),
            (
                {
                    "reasoning_content": "Primary reasoning",
                    "reasoning_details": [{"type": "reasoning.text", "text": "Fallback"}],
                },
                "Primary reasoning",
            ),
            (
                {"reasoning_details": [{"type": "reasoning.encrypted", "data": "abc"}]},
                None,
            ),
        ],
    )
    def test_extracts_reasoning_details_fallback(
        self, message_extra: dict[str, Any], expected_reasoning: str | None
    ) -> None:
        resp = httpx.Response(
            200,
            json={
                "model": "iceman-contributor-free",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"action": "PASO"}',
                            **message_extra,
                        },
                    }
                ],
            },
        )
        adapter = OpenAICompatAdapter(transport=httpx.MockTransport(lambda _: resp))
        try:
            response = adapter.complete(_sample_request(model="iceman-contributor-free"))
        finally:
            adapter.close()

        assert response.reasoning_content == expected_reasoning


class TestAnthropicAdapter:
    def test_sends_expected_request_and_extracts_response(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["method"] = request.method
            captured["url"] = str(request.url)
            captured["headers"] = dict(request.headers)
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "id": "msg_123",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-20250514",
                    "content": [
                        {"type": "text", "text": '{"action": "ENVIDO", '},
                        {"type": "text", "text": '"reasoning": "31 points"}'},
                    ],
                    "usage": {"input_tokens": 210, "output_tokens": 35},
                },
            )

        request = LLMRequest(
            model="claude-sonnet-4-20250514",
            messages=(
                LLMMessage(role="system", content="Rules of Truco."),
                LLMMessage(role="user", content="Hand state"),
                LLMMessage(role="assistant", content="Previous reply"),
                LLMMessage(role="user", content="Retry"),
            ),
            temperature=0.2,
            max_tokens=256,
            timeout_s=20.0,
            json_mode=True,
        )

        adapter = AnthropicAdapter(
            api_key="ant-secret",
            base_url="https://api.anthropic.com/",
            anthropic_version="2023-06-01",
            transport=httpx.MockTransport(handler),
        )
        try:
            response = adapter.complete(request)
        finally:
            adapter.close()

        assert captured["method"] == "POST"
        assert captured["url"] == "https://api.anthropic.com/v1/messages"
        assert captured["headers"]["x-api-key"] == "ant-secret"
        assert captured["headers"]["anthropic-version"] == "2023-06-01"
        assert captured["headers"]["content-type"] == "application/json"
        assert captured["body"] == {
            "model": "claude-sonnet-4-20250514",
            "system": "Rules of Truco.",
            "messages": [
                {"role": "user", "content": "Hand state"},
                {"role": "assistant", "content": "Previous reply"},
                {"role": "user", "content": "Retry"},
            ],
            "temperature": 0.2,
            "max_tokens": 256,
        }
        assert response.content == '{"action": "ENVIDO", "reasoning": "31 points"}'
        assert response.input_tokens == 210
        assert response.output_tokens == 35
        assert response.raw_model == "claude-sonnet-4-20250514"
        assert response.latency_ms >= 0.0

    def test_omits_system_field_when_no_system_messages(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "model": "claude-sonnet-4-20250514",
                    "content": [{"type": "text", "text": '{"action": "MAZO"}'}],
                },
            )

        request = LLMRequest(
            model="claude-sonnet-4-20250514",
            messages=(LLMMessage(role="user", content="Play"),),
            temperature=0.1,
            max_tokens=128,
            timeout_s=10.0,
        )

        adapter = AnthropicAdapter(api_key="ant-secret", transport=httpx.MockTransport(handler))
        try:
            response = adapter.complete(request)
        finally:
            adapter.close()

        assert "system" not in captured["body"]
        assert response.content == '{"action": "MAZO"}'
        assert response.input_tokens is None
        assert response.output_tokens is None

    def test_omits_temperature_when_none(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "model": "claude-sonnet-4-20250514",
                    "content": [{"type": "text", "text": '{"action": "MAZO"}'}],
                },
            )

        adapter = AnthropicAdapter(api_key="ant-secret", transport=httpx.MockTransport(handler))
        try:
            adapter.complete(
                _sample_request(model="claude-sonnet-4-20250514", temperature=None)
            )
        finally:
            adapter.close()

        assert "temperature" not in captured["body"]

    @pytest.mark.parametrize("status_code", [429, 500, 503])
    def test_transient_http_errors_raise_transient_provider_error(self, status_code: int) -> None:
        adapter = AnthropicAdapter(
            api_key="ant-secret",
            transport=httpx.MockTransport(lambda _: httpx.Response(status_code, text="overload")),
        )
        try:
            with pytest.raises(TransientProviderError):
                adapter.complete(_sample_request(model="claude-sonnet-4-20250514"))
        finally:
            adapter.close()

    @pytest.mark.parametrize("status_code", [400, 401, 403, 404])
    def test_fatal_http_errors_raise_fatal_provider_error(self, status_code: int) -> None:
        adapter = AnthropicAdapter(
            api_key="ant-secret",
            transport=httpx.MockTransport(lambda _: httpx.Response(status_code, text="bad key")),
        )
        try:
            with pytest.raises(FatalProviderError):
                adapter.complete(_sample_request(model="claude-sonnet-4-20250514"))
        finally:
            adapter.close()

    def test_timeout_raises_transient_provider_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timeout")

        adapter = AnthropicAdapter(api_key="ant-secret", transport=httpx.MockTransport(handler))
        try:
            with pytest.raises(TransientProviderError):
                adapter.complete(_sample_request(model="claude-sonnet-4-20250514"))
        finally:
            adapter.close()

    @pytest.mark.parametrize(
        "response",
        [
            httpx.Response(200, json={}),
            httpx.Response(200, json={"content": []}),
            httpx.Response(200, json={"content": [{"type": "tool_use", "id": "1"}]}),
        ],
    )
    def test_malformed_response_raises_provider_error(self, response: httpx.Response) -> None:
        adapter = AnthropicAdapter(
            api_key="ant-secret",
            transport=httpx.MockTransport(lambda _: response),
        )
        try:
            with pytest.raises(LLMProviderError):
                adapter.complete(_sample_request(model="claude-sonnet-4-20250514"))
        finally:
            adapter.close()


class TestGeminiAdapter:
    def test_sends_expected_request_and_extracts_response(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["method"] = request.method
            captured["url"] = str(request.url)
            captured["headers"] = dict(request.headers)
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {"text": '{"action": "PLAY_CARD_0", '},
                                    {"text": '"reasoning": "win trick 1"}'},
                                ],
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 180,
                        "candidatesTokenCount": 28,
                    },
                    "modelVersion": "gemini-2.5-flash-001",
                },
            )

        request = LLMRequest(
            model="gemini-2.5-flash",
            messages=(
                LLMMessage(role="system", content="Truco rules."),
                LLMMessage(role="user", content="State turn 1"),
                LLMMessage(role="assistant", content="Bad JSON"),
                LLMMessage(role="user", content="Fix JSON"),
            ),
            temperature=0.2,
            max_tokens=256,
            timeout_s=25.0,
            json_mode=True,
        )

        adapter = GeminiAdapter(
            api_key="gem-secret",
            base_url="https://generativelanguage.googleapis.com/",
            transport=httpx.MockTransport(handler),
        )
        try:
            response = adapter.complete(request)
        finally:
            adapter.close()

        assert captured["method"] == "POST"
        assert (
            captured["url"]
            == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        )
        assert captured["headers"]["x-goog-api-key"] == "gem-secret"
        assert captured["body"] == {
            "systemInstruction": {"parts": [{"text": "Truco rules."}]},
            "contents": [
                {"role": "user", "parts": [{"text": "State turn 1"}]},
                {"role": "model", "parts": [{"text": "Bad JSON"}]},
                {"role": "user", "parts": [{"text": "Fix JSON"}]},
            ],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 256,
                "responseMimeType": "application/json",
            },
        }
        assert response.content == '{"action": "PLAY_CARD_0", "reasoning": "win trick 1"}'
        assert response.input_tokens == 180
        assert response.output_tokens == 28
        assert response.raw_model == "gemini-2.5-flash-001"
        assert response.latency_ms >= 0.0

    def test_omits_system_instruction_and_response_mime_type_when_not_applicable(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": "plain text"}]}}],
                },
            )

        request = LLMRequest(
            model="gemini-2.5-flash",
            messages=(LLMMessage(role="user", content="Hello"),),
            temperature=0.5,
            max_tokens=64,
            timeout_s=10.0,
            json_mode=False,
        )

        adapter = GeminiAdapter(api_key="gem-secret", transport=httpx.MockTransport(handler))
        try:
            response = adapter.complete(request)
        finally:
            adapter.close()

        assert "systemInstruction" not in captured["body"]
        assert "responseMimeType" not in captured["body"]["generationConfig"]
        assert response.content == "plain text"
        assert response.input_tokens is None
        assert response.output_tokens is None
        assert response.raw_model is None

    def test_omits_temperature_when_none(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]},
            )

        adapter = GeminiAdapter(api_key="gem-secret", transport=httpx.MockTransport(handler))
        try:
            adapter.complete(_sample_request(model="gemini-2.5-flash", temperature=None))
        finally:
            adapter.close()

        assert "temperature" not in captured["body"]["generationConfig"]

    @pytest.mark.parametrize("status_code", [429, 500, 503])
    def test_transient_http_errors_raise_transient_provider_error(self, status_code: int) -> None:
        adapter = GeminiAdapter(
            api_key="gem-secret",
            transport=httpx.MockTransport(lambda _: httpx.Response(status_code, text="busy")),
        )
        try:
            with pytest.raises(TransientProviderError):
                adapter.complete(_sample_request(model="gemini-2.5-flash"))
        finally:
            adapter.close()

    @pytest.mark.parametrize("status_code", [400, 401, 403, 404])
    def test_fatal_http_errors_raise_fatal_provider_error(self, status_code: int) -> None:
        adapter = GeminiAdapter(
            api_key="gem-secret",
            transport=httpx.MockTransport(lambda _: httpx.Response(status_code, text="invalid")),
        )
        try:
            with pytest.raises(FatalProviderError):
                adapter.complete(_sample_request(model="gemini-2.5-flash"))
        finally:
            adapter.close()

    def test_timeout_raises_transient_provider_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timeout")

        adapter = GeminiAdapter(api_key="gem-secret", transport=httpx.MockTransport(handler))
        try:
            with pytest.raises(TransientProviderError):
                adapter.complete(_sample_request(model="gemini-2.5-flash"))
        finally:
            adapter.close()

    @pytest.mark.parametrize(
        "response",
        [
            httpx.Response(200, json={}),
            httpx.Response(200, json={"candidates": []}),
            httpx.Response(200, json={"candidates": [{"content": {"parts": []}}]}),
        ],
    )
    def test_malformed_response_raises_provider_error(self, response: httpx.Response) -> None:
        adapter = GeminiAdapter(
            api_key="gem-secret",
            transport=httpx.MockTransport(lambda _: response),
        )
        try:
            with pytest.raises(LLMProviderError):
                adapter.complete(_sample_request(model="gemini-2.5-flash"))
        finally:
            adapter.close()

    def test_reuses_injected_client_and_does_not_close_it(self) -> None:
        call_count = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": f"reply-{call_count}"}]}}]},
            )

        client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            adapter = GeminiAdapter(api_key="gem-secret", client=client)
            r1 = adapter.complete(_sample_request(model="gemini-2.5-flash"))
            r2 = adapter.complete(_sample_request(model="gemini-2.5-flash"))
            adapter.close()
            assert not client.is_closed
            assert (r1.content, r2.content) == ("reply-1", "reply-2")
        finally:
            client.close()
