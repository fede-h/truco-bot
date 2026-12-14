import uuid
from collections.abc import Mapping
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

_DEFAULT_USER_AGENT = "truco-bot/1.0"
_OPENCODE_GO_MARKERS: tuple[str, ...] = ("opencode.ai/inference/go", "opencode.ai/zen/go")


def _is_opencode_go_url(base_url: str) -> bool:
    lower = base_url.lower()
    return any(marker in lower for marker in _OPENCODE_GO_MARKERS)


def _merge_headers(base: dict[str, str], extra: Mapping[str, str]) -> dict[str, str]:
    merged = dict(base)
    lower_to_key = {k.lower(): k for k in merged}
    for key, value in extra.items():
        existing = lower_to_key.get(key.lower())
        if existing is not None and existing != key:
            del merged[existing]
        merged[key] = value
        lower_to_key[key.lower()] = key
    return merged


def _extract_reasoning_details(raw: Any) -> str | None:
    if isinstance(raw, str):
        return raw if raw.strip() else None
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            for field in ("text", "summary"):
                val = item.get(field)
                if isinstance(val, str) and val.strip():
                    parts.append(val)
                    break
        if parts:
            return "\n".join(parts)
    return None


class OpenAICompatAdapter:
    """HTTP adapter for OpenAI-compatible Chat Completions endpoints (OpenAI, OpenRouter, Ollama)."""

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._extra_headers: dict[str, str] = dict(extra_headers) if extra_headers else {}
        self._opencode_session_id: str | None = (
            f"truco-bot-{uuid.uuid4().hex}"
            if _is_opencode_go_url(self._base_url)
            else None
        )
        self._client, self._owns_client = build_client(transport=transport, client=client)

    def complete(self, request: LLMRequest) -> LLMResponse:
        url = f"{self._base_url}/chat/completions"
        headers: dict[str, str] = {
            "content-type": "application/json",
            "user-agent": _DEFAULT_USER_AGENT,
        }
        if self._api_key:
            headers["authorization"] = f"Bearer {self._api_key}"
        if self._opencode_session_id is not None:
            headers["x-opencode-session"] = self._opencode_session_id
        if self._extra_headers:
            headers = _merge_headers(headers, self._extra_headers)

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "max_tokens": request.max_tokens,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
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
        if not reasoning_content and isinstance(message, dict):
            fallback_reasoning = _extract_reasoning_details(message.get("reasoning_details"))
            if fallback_reasoning is not None:
                reasoning_content = fallback_reasoning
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
