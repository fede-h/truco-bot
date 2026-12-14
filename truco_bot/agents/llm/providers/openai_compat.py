from typing import Any

import httpx

from truco_bot.agents.llm.port import (
    LLMProviderError,
    LLMRequest,
    LLMResponse,
    ReasoningTruncationError,
)
from truco_bot.agents.llm.providers._http import (
    build_client,
    optional_int,
    optional_str,
    post_json,
)


class OpenAICompatAdapter:
    """HTTP adapter for OpenAI-compatible Chat Completions endpoints (OpenAI, OpenRouter, Ollama)."""

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._client, self._owns_client = build_client(transport=transport, client=client)

    def complete(self, request: LLMRequest) -> LLMResponse:
        url = f"{self._base_url}/chat/completions"
        headers: dict[str, str] = {"content-type": "application/json"}
        if self._api_key:
            headers["authorization"] = f"Bearer {self._api_key}"

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}
        if request.reasoning_effort is not None:
            payload["reasoning_effort"] = request.reasoning_effort

        data, latency_ms = post_json(
            self._client,
            url,
            headers=headers,
            payload=payload,
            timeout_s=request.timeout_s,
        )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMProviderError("OpenAI-compatible response missing choices")
        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        raw_content = message.get("content") if isinstance(message, dict) else None
        content = raw_content if isinstance(raw_content, str) and raw_content.strip() else ""
        reasoning_content = (
            optional_str(message.get("reasoning_content")) if isinstance(message, dict) else None
        )
        finish_reason = (
            optional_str(first.get("finish_reason")) if isinstance(first, dict) else None
        )

        usage = data.get("usage")
        usage_dict = usage if isinstance(usage, dict) else {}
        prompt_details = usage_dict.get("prompt_tokens_details")
        prompt_details_dict = prompt_details if isinstance(prompt_details, dict) else {}
        completion_details = usage_dict.get("completion_tokens_details")
        completion_details_dict = (
            completion_details if isinstance(completion_details, dict) else {}
        )
        served_model = optional_str(data.get("model"))
        llm_response = LLMResponse(
            content=content,
            input_tokens=optional_int(usage_dict.get("prompt_tokens")),
            output_tokens=optional_int(usage_dict.get("completion_tokens")),
            latency_ms=latency_ms,
            raw_model=served_model,
            cached_tokens=optional_int(prompt_details_dict.get("cached_tokens")),
            reasoning_tokens=optional_int(completion_details_dict.get("reasoning_tokens")),
            reasoning_content=reasoning_content,
            finish_reason=finish_reason,
            served_model=served_model,
        )

        if not content:
            if finish_reason == "length":
                raise ReasoningTruncationError(
                    "OpenAI-compatible response truncated with empty content "
                    f"(finish_reason='length', max_tokens={request.max_tokens}; "
                    "likely exhausted budget during reasoning)",
                    partial_response=llm_response,
                )
            raise LLMProviderError(
                "OpenAI-compatible response missing message content",
                partial_response=llm_response,
            )

        return llm_response

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
