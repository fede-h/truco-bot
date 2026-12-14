from typing import Any

import httpx

from truco_bot.agents.llm.port import LLMProviderError, LLMRequest, LLMResponse
from truco_bot.agents.llm.providers._http import (
    build_client,
    optional_int,
    optional_str,
    post_json,
)


class AnthropicAdapter:
    """HTTP adapter for Anthropic's Messages API (/v1/messages)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.anthropic.com",
        anthropic_version: str = "2023-06-01",
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._anthropic_version = anthropic_version
        self._client, self._owns_client = build_client(transport=transport, client=client)

    def complete(self, request: LLMRequest) -> LLMResponse:
        url = f"{self._base_url}/v1/messages"
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": self._anthropic_version,
            "content-type": "application/json",
        }

        system_parts = [m.content for m in request.messages if m.role == "system"]
        non_system_messages = [
            {"role": m.role, "content": m.content}
            for m in request.messages
            if m.role != "system"
        ]

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": non_system_messages,
            "max_tokens": request.max_tokens,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        data, latency_ms = post_json(
            self._client,
            url,
            headers=headers,
            payload=payload,
            timeout_s=request.timeout_s,
        )

        content_blocks = data.get("content")
        if not isinstance(content_blocks, list) or not content_blocks:
            raise LLMProviderError("Anthropic response missing content blocks")

        text_chunks = [
            block["text"]
            for block in content_blocks
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]
        if not text_chunks:
            raise LLMProviderError("Anthropic response contained no text blocks")

        usage = data.get("usage")
        usage_dict = usage if isinstance(usage, dict) else {}
        return LLMResponse(
            content="".join(text_chunks),
            input_tokens=optional_int(usage_dict.get("input_tokens")),
            output_tokens=optional_int(usage_dict.get("output_tokens")),
            latency_ms=latency_ms,
            raw_model=optional_str(data.get("model")),
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
